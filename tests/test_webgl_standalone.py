"""Static frontend, dependency guards and local file serving contracts."""
from __future__ import annotations

import functools
import builtins
import hashlib
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import urlopen

from celluniverse_napari_app.replay import webgl_tracks as webgl


class WebGLStandaloneTests(unittest.TestCase):
    def test_archived_panel_never_imports_chromium_even_with_shared_gl_enabled(self):
        # This is a real QWidget construction, not a fake browser. A native
        # QWebEngine failure cannot be recovered with a Python try/except.
        app = webgl.QtWidgets.QApplication.instance() or webgl.QtWidgets.QApplication([])
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            fromlist = kwargs.get("fromlist", args[2] if len(args) > 2 else ()) or ()
            if "QtWebEngine" in name or any("QtWebEngine" in str(item) for item in fromlist):
                raise AssertionError("Archived panel must not initialize Chromium")
            return original_import(name, *args, **kwargs)
        with patch.object(builtins, "__import__", side_effect=guarded):
            panel = webgl.WebGLTracksPanel()
            try:
                self.assertIsNone(panel.web_view)
                self.assertTrue(any("archived" in item.toPlainText().lower()
                                    for item in panel.findChildren(webgl.QtWidgets.QPlainTextEdit)))
                self.assertFalse(panel._web_loading_timer.isActive())
                self.assertIsNone(panel.viewer_server)
                self.assertIsNone(panel.data_server)
                panel.load_viewer()
                self.assertFalse(panel._web_loading_timer.isActive())
            finally:
                panel.close()
                panel.deleteLater()
                app.processEvents()

    def test_bundled_frontend_and_notice_hashes_match(self):
        root = webgl.bundled_frontend_root()
        self.assertIsNotNone(root)
        manifest = json.loads((root / "ASSET_MANIFEST.json").read_text())
        self.assertEqual(manifest["license"], "MIT")
        self.assertIn("Chan Zuckerberg Initiative", (root / "LICENSE").read_text())
        self.assertTrue((root / "THIRD_PARTY_NOTICES.txt").is_file())
        for relative, record in manifest["files"].items():
            self.assertEqual(hashlib.sha256((root / relative).read_bytes()).hexdigest(), record["sha256"], relative)
        self.assertNotIn("fonts.googleapis.com", (root / "index.html").read_text())

    def test_frozen_root_does_not_require_source_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "resources/intracktive"
            root.mkdir(parents=True)
            (root / "index.html").write_text("<!doctype html>")
            with patch.object(webgl.sys, "_MEIPASS", tmp, create=True):
                self.assertEqual(webgl.bundled_frontend_root(), root)

    def test_frozen_install_handlers_never_start_pip_or_npm(self):
        panel = SimpleNamespace(_log=Mock())
        with patch.object(webgl.sys, "frozen", True, create=True), patch.object(webgl.QtCore, "QProcess") as process:
            webgl.WebGLTracksPanel.install_dependencies(panel)
            webgl.WebGLTracksPanel.install_pyqt_webengine(panel)
        process.assert_not_called()
        self.assertEqual(panel._log.call_count, 2)

    def test_frozen_missing_assets_do_not_fall_back_to_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel = SimpleNamespace(viewer_server=None, viewer_process=None,
                                    _viewer_root=lambda: Path(tmp), _log=Mock())
            with patch.object(webgl.sys, "frozen", True, create=True), patch.object(webgl.QtCore, "QProcess") as process:
                webgl.WebGLTracksPanel.start_viewer(panel)
            process.assert_not_called()
            self.assertIn("no static viewer assets", panel._log.call_args.args[0])

    def test_static_viewer_dispatch_never_starts_node(self):
        root = webgl.bundled_frontend_root()
        panel = SimpleNamespace(viewer_server=None, viewer_server_thread=None, viewer_process=None,
                                _viewer_root=lambda: root, _viewer_base_url=lambda: "test loopback",
                                viewer_port=Mock(value=Mock(return_value=5177)),
                                start_btn=Mock(), stop_btn=Mock(), _log=Mock(), load_viewer=Mock())
        server = Mock()
        with patch.object(webgl, "ThreadingHTTPServer", return_value=server), patch.object(webgl.threading, "Thread") as thread, patch.object(webgl.QtCore, "QProcess") as process:
            webgl.WebGLTracksPanel.start_viewer(panel)
            thread.return_value.start.assert_called_once()
            process.assert_not_called()
            panel.load_viewer.assert_called_once()
            self.assertIs(panel.viewer_server, server)
            webgl.WebGLTracksPanel.stop_viewer(panel)
        server.shutdown.assert_called_once()
        server.server_close.assert_called_once()
        self.assertIsNone(panel.viewer_server)

    def test_scoped_path_resolution_blocks_symlink_escape_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "selected.zarr"
            root.mkdir()
            (root / ".zgroup").write_text('{}')
            handler = object.__new__(webgl.ScopedRequestHandler)
            handler.directory = str(root)
            self.assertEqual(Path(handler.translate_path("/.zgroup")), (root / ".zgroup").resolve())
            self.assertTrue(Path(handler.translate_path("/../unselected.txt")).is_relative_to(root.resolve()))
            outside = Path(tmp) / "private.txt"
            outside.write_text("private")
            try:
                (root / "escape").symlink_to(outside)
            except OSError:
                return  # Windows may require extra symlink privilege.
            self.assertNotEqual(Path(handler.translate_path("/escape")), outside.resolve())
            self.assertTrue(Path(handler.translate_path("/escape")).is_relative_to(root.resolve()))

    def test_static_viewer_serves_and_stops_without_node(self):
        try:
            probe = webgl.ThreadingHTTPServer(("127.0.0.1", 0), webgl.ScopedRequestHandler)
        except PermissionError:
            self.skipTest("Environment prohibits loopback socket binding")
        probe.server_close()
        root = webgl.bundled_frontend_root()
        # Value 0 lets the OS allocate a race-free test port.
        panel = SimpleNamespace(viewer_server=None, viewer_server_thread=None, viewer_process=None,
                                _viewer_root=lambda: root, _viewer_base_url=lambda: "test loopback",
                                viewer_port=Mock(value=Mock(return_value=0)),
                                start_btn=Mock(), stop_btn=Mock(), _log=Mock(), load_viewer=Mock())
        with patch.object(webgl.QtCore, "QProcess") as process:
            webgl.WebGLTracksPanel.start_viewer(panel)
            try:
                address = panel.viewer_server.server_address
                with urlopen(f"http://127.0.0.1:{address[1]}/", timeout=3) as response:
                    self.assertIn(b"inTRACKtive", response.read())
                process.assert_not_called()
                panel.load_viewer.assert_called_once()
            finally:
                webgl.WebGLTracksPanel.stop_viewer(panel)
        self.assertIsNone(panel.viewer_server)
        panel.viewer_port.setEnabled.assert_called_with(True)

    def test_zarr_handler_cannot_read_sibling_or_symlink_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "selected.zarr"
            root.mkdir()
            (root / ".zgroup").write_text('{"zarr_format":2}')
            secret = Path(tmp) / "unselected.txt"
            secret.write_text("private sibling")
            link = root / "escape"
            try:
                link.symlink_to(secret)
            except OSError:
                link = None  # Windows accounts may not have symlink privileges.
            try:
                server = webgl.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(webgl.CORSRequestHandler, directory=str(root)))
            except PermissionError:
                self.skipTest("Environment prohibits loopback socket binding")
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            worker.start()
            url = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                with urlopen(url + "/.zgroup", timeout=3) as response:
                    self.assertEqual(json.load(response), {"zarr_format": 2})
                    self.assertEqual(response.headers["Access-Control-Allow-Origin"], "*")
                denied = ["/", "/../unselected.txt", "/%2e%2e/unselected.txt"]
                if link is not None:
                    denied.append("/escape")
                for path in denied:
                    with self.assertRaises(HTTPError):
                        urlopen(url + path, timeout=3)
            finally:
                server.shutdown()
                server.server_close()
                worker.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
