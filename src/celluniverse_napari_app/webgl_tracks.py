from __future__ import annotations

import functools
import json
import shutil
import socket
import socketserver
import sys
import threading
import tempfile
import urllib.parse
import weakref
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets, sip

from . import paths

from .file_dialog_history import choose_directory, choose_open_file
from .loading_indicators import LoadingIndicator

PROJECT_ROOT = paths.project_root()
def bundled_frontend_root() -> Path | None:
    """Find only packaged static assets; no sibling checkout is required."""
    bases = [Path(getattr(sys, "_MEIPASS", paths.STUDIO_ROOT)), paths.STUDIO_ROOT]
    for base in bases:
        candidate = base / "resources" / "intracktive"
        if (candidate / "index.html").is_file():
            return candidate
    return None


def static_frontend_root(folder: Path) -> Path | None:
    for candidate in (folder, folder / "dist"):
        if (candidate / "index.html").is_file() and (candidate / "assets").is_dir():
            return candidate
    return None


DEFAULT_INTRACKTIVE_ROOT = bundled_frontend_root() or paths.intracktive_root()
DEFAULT_VIEWER_PORT = 5177
DEFAULT_DATA_PORT = 8027
DEFAULT_REMOTE_ZARR = "https://public.czbiohub.org/royerlab/zoo/Zebrafish/tracks_zebrafish_bundle.zarr/"


def import_qt_webengine_widgets():
    """Load QtWebEngine only when the WebGL page is actually opened.

    QtWebEngine embeds Chromium and initializes separate OpenGL resources. If
    this import happens during normal app startup, it can corrupt napari/VisPy
    rendering in the Cell Initializer page on some macOS setups. Keeping the
    import lazy lets the scientific napari workflow start with a clean GL stack.
    """
    try:
        from PyQt5 import QtWebEngineWidgets
    except Exception as exc:  # pragma: no cover - depends on the local Qt install.
        return None, exc
    return QtWebEngineWidgets, None


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True


class ScopedRequestHandler(SimpleHTTPRequestHandler):
    """Serve only files beneath the chosen root, including through symlinks."""

    def translate_path(self, path: str) -> str:
        translated = Path(super().translate_path(path)).resolve()
        root = Path(self.directory).resolve()
        if not translated.is_relative_to(root):
            # An impossible child makes the normal handler return 404.
            return str(root / ".studio-denied" / "outside-root")
        return str(translated)

    def list_directory(self, path):
        self.send_error(403, "Directory listing is disabled")
        return None

    def log_message(self, format: str, *args) -> None:
        pass


class CORSRequestHandler(ScopedRequestHandler):
    """Serve local Zarr files in a way the embedded browser can read."""

    def __init__(self, *args, enable_logging: bool = False, **kwargs) -> None:
        self.enable_logging = enable_logging
        super().__init__(*args, **kwargs)

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args) -> None:
        if self.enable_logging:
            super().log_message(format, *args)


def find_available_port(starting_port: int) -> int:
    port = starting_port
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
        port += 1


class WebGLTracksPanel(QtWidgets.QWidget):
    """Embed the local inTRACKtive WebGL viewer inside Cell Genesis Studio.

    This page deliberately targets track point clouds and lineage paths first.
    Raw TIFF volume rendering needs a separate WebGL volume renderer and should
    not be mixed into this initial integration.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.viewer_process: QtCore.QProcess | None = None
        self.viewer_server: ThreadingHTTPServer | None = None
        self.viewer_server_thread: threading.Thread | None = None
        self.install_process: QtCore.QProcess | None = None
        self.data_server: ThreadingHTTPServer | None = None
        self.data_server_thread: threading.Thread | None = None
        self.data_server_root: Path | None = None
        self._viewer_document_requested = False
        self._viewer_loading_generation = 0
        self._page_loading = False
        self._page_progress = 0
        self._dataset_loading = False
        self._viewer_start_pending = False
        self._install_pending = False
        self._loading_message = ""
        self._web_loading_query_pending = False
        self._closing_webgl = False
        self._web_loading_timer = QtCore.QTimer(self)
        self._web_loading_timer.setInterval(300)
        self._web_loading_timer.timeout.connect(self._poll_web_loading)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        layout.addWidget(splitter, 1)

        controls_scroll = QtWidgets.QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setObjectName("WebGLControlsSurface")
        controls_scroll.setProperty("glassControlsScroll", True)
        controls_scroll.setMinimumWidth(430)
        controls_scroll.setMaximumWidth(560)

        controls = QtWidgets.QWidget()
        controls.setObjectName("ControlPanel")
        controls_layout = QtWidgets.QVBoxLayout(controls)
        controls_layout.setContentsMargins(12, 12, 12, 12)
        controls_layout.setSpacing(14)

        summary = QtWidgets.QLabel(
            "WebGL Track Viewer includes the inTRACKtive frontend. It uses the local browser GPU for "
            "fast point cloud and lineage track visualization. It is not a raw TIFF volume renderer yet."
        )
        summary.setObjectName("WorkflowLabel")
        summary.setWordWrap(True)
        controls_layout.addWidget(summary)

        viewer_box = QtWidgets.QGroupBox("Step 1: inTRACKtive viewer")
        viewer_form = QtWidgets.QFormLayout(viewer_box)
        self.repo_line = QtWidgets.QLineEdit(str(DEFAULT_INTRACKTIVE_ROOT))
        viewer_form.addRow("viewer folder", self._path_picker(self.repo_line, folder=True))

        self.viewer_port = QtWidgets.QSpinBox()
        self.viewer_port.setRange(1024, 65535)
        self.viewer_port.setValue(DEFAULT_VIEWER_PORT)
        viewer_form.addRow("viewer port", self.viewer_port)

        viewer_buttons = QtWidgets.QGridLayout()
        self.install_btn = QtWidgets.QPushButton("Install npm deps")
        self.install_webengine_btn = QtWidgets.QPushButton("Install PyQtWebEngine")
        self.start_btn = QtWidgets.QPushButton("Start embedded viewer")
        self.reload_btn = QtWidgets.QPushButton("Reload viewer")
        self.external_btn = QtWidgets.QPushButton("Open in browser")
        self.stop_btn = QtWidgets.QPushButton("Stop viewer")
        self.stop_btn.setEnabled(False)
        self.install_btn.clicked.connect(self.install_dependencies)
        self.install_webengine_btn.clicked.connect(self.install_pyqt_webengine)
        self.start_btn.clicked.connect(self.start_viewer)
        self.reload_btn.clicked.connect(self.load_viewer)
        self.external_btn.clicked.connect(self.open_external_browser)
        self.stop_btn.clicked.connect(self.stop_viewer)
        viewer_buttons.addWidget(self.install_btn, 0, 0)
        viewer_buttons.addWidget(self.install_webengine_btn, 0, 1)
        viewer_buttons.addWidget(self.start_btn, 1, 0)
        viewer_buttons.addWidget(self.reload_btn, 1, 1)
        viewer_buttons.addWidget(self.external_btn, 2, 0)
        viewer_buttons.addWidget(self.stop_btn, 2, 1)
        viewer_form.addRow(viewer_buttons)
        self.install_btn.setVisible(not getattr(sys, "frozen", False))
        self.install_webengine_btn.setVisible(not getattr(sys, "frozen", False))
        if bundled_frontend_root() is not None:
            self.install_btn.setToolTip("Bundled viewer needs no npm installation. This is only for a custom source checkout.")
        controls_layout.addWidget(viewer_box)

        data_box = QtWidgets.QGroupBox("Step 2: Track Zarr data")
        data_form = QtWidgets.QFormLayout(data_box)
        self.zarr_line = QtWidgets.QLineEdit()
        data_form.addRow("local zarr", self._path_picker(self.zarr_line, folder=True))
        self.data_url_line = QtWidgets.QLineEdit()
        self.data_url_line.setPlaceholderText("Empty uses the online inTRACKtive demo (internet required).")
        data_form.addRow("data url", self.data_url_line)

        data_buttons = QtWidgets.QGridLayout()
        self.serve_zarr_btn = QtWidgets.QPushButton("Serve selected Zarr")
        self.use_demo_btn = QtWidgets.QPushButton("Use official demo")
        self.clear_data_btn = QtWidgets.QPushButton("Use online default")
        self.stop_data_btn = QtWidgets.QPushButton("Stop data server")
        self.stop_data_btn.setEnabled(False)
        self.serve_zarr_btn.clicked.connect(self.serve_selected_zarr)
        self.use_demo_btn.clicked.connect(lambda: self.data_url_line.setText(DEFAULT_REMOTE_ZARR))
        self.clear_data_btn.clicked.connect(self.data_url_line.clear)
        self.stop_data_btn.clicked.connect(self.stop_data_server)
        data_buttons.addWidget(self.serve_zarr_btn, 0, 0)
        data_buttons.addWidget(self.use_demo_btn, 0, 1)
        data_buttons.addWidget(self.clear_data_btn, 1, 0)
        data_buttons.addWidget(self.stop_data_btn, 1, 1)
        data_form.addRow(data_buttons)
        controls_layout.addWidget(data_box)

        note_box = QtWidgets.QGroupBox("Scope note")
        note_layout = QtWidgets.QVBoxLayout(note_box)
        note = QtWidgets.QLabel(
            "This page is the safe first step for inTRACKtive integration. TIFF volume rendering in WebGL is "
            "possible, but it needs a new volume texture pipeline, chunk loading, transfer functions, and GPU "
            "ray marching. It should be built as a separate viewer mode after the track workflow is stable."
        )
        note.setWordWrap(True)
        note_layout.addWidget(note)
        controls_layout.addWidget(note_box)

        log_box = QtWidgets.QGroupBox("Runtime log")
        log_layout = QtWidgets.QVBoxLayout(log_box)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(3000)
        log_layout.addWidget(self.log)
        controls_layout.addWidget(log_box, 1)

        controls_scroll.setWidget(controls)
        splitter.addWidget(controls_scroll)

        viewer_panel = QtWidgets.QFrame()
        viewer_panel.setObjectName("WebGLWorkspaceSurface")
        viewer_layout = QtWidgets.QVBoxLayout(viewer_panel)
        viewer_layout.setContentsMargins(12, 12, 12, 12)
        viewer_layout.setSpacing(8)
        title = QtWidgets.QLabel("Embedded WebGL Track Workspace")
        title.setObjectName("WorkflowLabel")
        viewer_layout.addWidget(title)
        self.loading_indicator = LoadingIndicator(self, compact=True)
        self.loading_indicator.hide()
        viewer_layout.addWidget(self.loading_indicator)
        self.loading_status = QtWidgets.QLabel()
        self.loading_status.setTextFormat(QtCore.Qt.PlainText)
        self.loading_status.setWordWrap(True)
        self.loading_status.hide()
        viewer_layout.addWidget(self.loading_status)

        qt_webengine_widgets, webengine_error = import_qt_webengine_widgets()
        if qt_webengine_widgets is None:
            self.web_view = None
            fallback = QtWidgets.QPlainTextEdit()
            fallback.setReadOnly(True)
            instruction = (
                "This app was built without a working embedded browser. Reinstall a complete Studio package."
                if getattr(sys, "frozen", False) else
                "Install PyQtWebEngine in the Studio Python environment, then restart Studio."
            )
            fallback.setPlainText(
                f"Embedded browser unavailable.\n\n{instruction}\n\n"
                f"Import error:\n{webengine_error}\n\n"
                "Open in browser still works with the bundled viewer."
            )
            viewer_layout.addWidget(fallback, 1)
        else:
            self.web_view = qt_webengine_widgets.QWebEngineView()
            settings = self.web_view.settings()
            for attribute_name in ("WebGLEnabled", "Accelerated2dCanvasEnabled"):
                attribute = getattr(qt_webengine_widgets.QWebEngineSettings, attribute_name, None)
                if attribute is not None:
                    settings.setAttribute(attribute, True)
            self.web_view.loadStarted.connect(self._web_view_load_started)
            self.web_view.loadProgress.connect(self._web_view_load_progress)
            self.web_view.loadFinished.connect(self._web_view_load_finished)
            self.web_view.setHtml(self._placeholder_html("Select local Zarr data or an online demo, then click Start embedded viewer."))
            viewer_layout.addWidget(self.web_view, 1)

        splitter.addWidget(viewer_panel)
        splitter.setSizes([470, 1180])
        self._log("WebGL Tracks page ready.")
        if static_frontend_root(self._viewer_root()) is not None:
            self._log("Bundled static viewer ready. No Node.js or npm installation is needed.")
        else:
            self._log("Static viewer assets are missing. Choose a built inTRACKtive folder or reinstall the complete Studio package.")

    def _path_picker(
        self,
        line: QtWidgets.QLineEdit,
        *,
        folder: bool = False,
    ) -> QtWidgets.QWidget:
        box = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        button = QtWidgets.QPushButton("Browse")

        def choose() -> None:
            current = line.text() or str(PROJECT_ROOT)
            if folder:
                path = choose_directory(self, "Choose folder", "webgl_folder", current)
            else:
                path = choose_open_file(
                    self,
                    "Choose file",
                    "webgl_file",
                    current,
                    "All files (*)",
                )
            if path:
                line.setText(path)

        button.clicked.connect(choose)
        layout.addWidget(line, 1)
        layout.addWidget(button)
        return box

    def _placeholder_html(self, message: str) -> str:
        safe_message = message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return f"""
        <!doctype html>
        <html>
        <body style="margin:0;background:#050506;color:#f2f2f3;font-family:-apple-system,BlinkMacSystemFont,Helvetica,Arial,sans-serif;">
          <div style="height:100vh;display:flex;align-items:center;justify-content:center;text-align:center;padding:32px;">
            <div>
              <h1 style="font-size:28px;margin:0 0 10px;">Cell Genesis Studio WebGL Tracks</h1>
              <p style="font-size:15px;color:#b8b9bd;max-width:720px;line-height:1.45;">{safe_message}</p>
            </div>
          </div>
        </body>
        </html>
        """

    def _viewer_root(self) -> Path:
        return Path(self.repo_line.text()).expanduser()

    def _viewer_base_url(self) -> str:
        return f"http://127.0.0.1:{self.viewer_port.value()}/"

    def _npm_program(self) -> str | None:
        npm = shutil.which("npm")
        if npm:
            return npm
        for candidate in ("/opt/homebrew/bin/npm", "/usr/local/bin/npm"):
            if Path(candidate).is_file():
                return candidate
        return None

    def _node_program(self) -> str | None:
        node = shutil.which("node")
        if node:
            return node
        for candidate in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
            if Path(candidate).is_file():
                return candidate
        return None

    def _vite_program(self) -> Path | None:
        root = self._viewer_root()
        for candidate in (
            root / "node_modules" / ".bin" / "vite",
            root / "node_modules" / "vite" / "bin" / "vite.js",
        ):
            if candidate.is_file():
                return candidate
        return None

    def _viewer_url(self) -> str:
        data_url = self.data_url_line.text().strip()
        if not data_url:
            return self._viewer_base_url()
        viewer_state = {
            "dataUrl": data_url,
            "curTime": 0,
            "minTime": -6,
            "maxTime": 5,
            "maxPointsPerTimepoint": 0,
            "pointBrightness": 1.0,
            "selectedPointIds": [],
            "showTracks": True,
            "showTrackHighlights": True,
            "cameraPosition": [-4, 0, 0],
            "cameraTarget": [0, 0, 0],
            "pointSize": 0.1,
            "trackWidthFactor": 1,
            "colorBy": False,
            "colorByEvent": {
                "name": "uniform",
                "label": 0,
                "type": "default",
                "action": "default",
                "numCategorical": None,
            },
            "colormapTracks": "coolwarm",
            "colormapCellsCategorical": "glasbey",
            "colormapCellsContinuous": "viridis",
            "selectionMode": "BOX",
            "sphereSelector": {
                "position": [0, 0, 0],
                "scale": [1, 1, 1],
                "rotation": [0, 0, 0],
                "visible": False,
            },
        }
        encoded = urllib.parse.urlencode(
            {"viewerState": json.dumps(viewer_state, separators=(",", ":"))}
        )
        return f"{self._viewer_base_url()}#{encoded}"

    def install_dependencies(self) -> None:
        if getattr(sys, "frozen", False):
            self._log("Packaged Studio does not install executable dependencies. Reinstall a complete Studio package.")
            return
        root = self._viewer_root()
        if not (root / "package.json").is_file():
            self._log(f"Cannot find package.json in {root}")
            return
        if self.install_process is not None:
            self._log("npm install is already running.")
            return
        npm = self._npm_program()
        if npm is None:
            self._log("Cannot find npm. Install Node.js or add npm to PATH.")
            return
        self._log(f"$ cd {root}")
        cache = Path(tempfile.gettempdir()) / "cell_genesis_npm_cache"
        logs = Path(tempfile.gettempdir()) / "cell_genesis_npm_logs"
        self._log(f"$ npm ci --cache {cache} --logs-dir {logs}")
        self.install_process = QtCore.QProcess(self)
        self.install_process.setProgram(npm)
        self.install_process.setArguments(
            [
                "ci",
                "--cache",
                str(cache),
                "--logs-dir",
                str(logs),
            ]
        )
        self.install_process.setWorkingDirectory(str(root))
        self.install_process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.install_process.readyReadStandardOutput.connect(self._read_install_output)
        self.install_process.finished.connect(self._install_finished)
        self.install_process.errorOccurred.connect(self._install_process_error)
        self.install_btn.setEnabled(False)
        self._install_pending = True
        self._install_caption = "Installing viewer dependencies…"
        self._refresh_loading_indicator()
        self.install_process.start()

    def install_pyqt_webengine(self) -> None:
        if getattr(sys, "frozen", False):
            self._log("Packaged Studio does not install executable dependencies. Use Open in browser or reinstall a complete package.")
            return
        if self.install_process is not None:
            self._log("An install process is already running.")
            return
        self._log(f"$ {sys.executable} -m pip install --force-reinstall --no-user PyQtWebEngine==5.15.7")
        self._log("[APP] Restart Cell Genesis Studio after this install finishes.")
        self.install_process = QtCore.QProcess(self)
        self.install_process.setProgram(sys.executable)
        self.install_process.setArguments(
            ["-m", "pip", "install", "--force-reinstall", "--no-user", "PyQtWebEngine==5.15.7"]
        )
        self.install_process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.install_process.readyReadStandardOutput.connect(self._read_install_output)
        self.install_process.finished.connect(self._install_finished)
        self.install_process.errorOccurred.connect(self._install_process_error)
        self.install_webengine_btn.setEnabled(False)
        self._install_pending = True
        self._install_caption = "Installing the embedded browser…"
        self._refresh_loading_indicator()
        self.install_process.start()

    def start_viewer(self) -> None:
        if self.viewer_server is not None or self.viewer_process is not None:
            self.load_viewer()
            return
        root = self._viewer_root()
        static_root = static_frontend_root(root)
        if static_root is not None:
            handler = functools.partial(ScopedRequestHandler, directory=str(static_root))
            try:
                server = ThreadingHTTPServer(("127.0.0.1", self.viewer_port.value()), handler)
            except OSError as exc:
                self._log(f"Cannot start local viewer on this port: {exc}. Choose another viewer port.")
                return
            self.viewer_server = server
            self.viewer_server_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            self.viewer_server_thread.start()
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.viewer_port.setEnabled(False)
            self._log(f"[APP] serving static viewer at {self._viewer_base_url()}")
            self.load_viewer()
            return
        if getattr(sys, "frozen", False):
            self._log("This package has no static viewer assets. Reinstall a complete Studio package; npm and Node.js are not run inside the app.")
            return
        if not (root / "package.json").is_file():
            self._log(f"Cannot start viewer. Missing package.json: {root}")
            return
        vite = self._vite_program()
        if vite is None:
            self._log("inTRACKtive JavaScript dependencies are missing or incomplete.")
            self._log("Click Install npm deps, or run this in Terminal:")
            self._log(f'Change directory to: {root}')
            self._log(f'npm ci --cache "{Path(tempfile.gettempdir()) / "cell_genesis_npm_cache"}" --logs-dir "{Path(tempfile.gettempdir()) / "cell_genesis_npm_logs"}"')
            return
        if self.viewer_process is not None:
            self._log("Viewer process is already running; reloading the embedded page.")
            self.load_viewer()
            return
        node = self._node_program()
        if node is None:
            self._log("Cannot find node. Install Node.js or add node to PATH.")
            return

        port = self.viewer_port.value()
        self._log(f"$ cd {root}")
        self._log(f"$ node {vite} --host 127.0.0.1 --port {port}")
        self.viewer_process = QtCore.QProcess(self)
        self.viewer_process.setProgram(node)
        self.viewer_process.setArguments([str(vite), "--host", "127.0.0.1", "--port", str(port)])
        self.viewer_process.setWorkingDirectory(str(root))
        self.viewer_process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.viewer_process.readyReadStandardOutput.connect(self._read_viewer_output)
        self.viewer_process.finished.connect(self._viewer_finished)
        self.viewer_process.errorOccurred.connect(self._viewer_process_error)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._viewer_start_pending = True
        self._refresh_loading_indicator()
        self.viewer_process.start()
        process = self.viewer_process
        QtCore.QTimer.singleShot(2500, lambda: self._load_started_viewer(process))

    def stop_viewer(self) -> None:
        WebGLTracksPanel._stop_browser_loading(self, "Viewer stopped.")
        if self.viewer_server is not None:
            self.viewer_server.shutdown()
            self.viewer_server.server_close()
            self.viewer_server = None
            self.viewer_server_thread = None
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.viewer_port.setEnabled(True)
            self._log("[APP] local static viewer stopped")
        if self.viewer_process is None:
            return
        self._log("[APP] stopping inTRACKtive dev server")
        self.viewer_process.terminate()
        QtCore.QTimer.singleShot(2500, self._kill_viewer_if_needed)

    def _kill_viewer_if_needed(self) -> None:
        if self.viewer_process is not None and self.viewer_process.state() != QtCore.QProcess.NotRunning:
            self.viewer_process.kill()

    def load_viewer(self) -> None:
        url = self._viewer_url()
        self._log(f"[APP] loading {url}")
        if self.web_view is None:
            self._viewer_start_pending = False
            self._loading_message = "Embedded browser unavailable. Use Open in browser."
            self._refresh_loading_indicator()
            return
        self._viewer_document_requested = True
        self._viewer_start_pending = False
        self.web_view.load(QtCore.QUrl(url))

    def _load_started_viewer(self, process) -> None:
        # A delayed startup callback must not reopen a viewer the user stopped
        # or accidentally load a replacement server's URL.
        try:
            if (self._viewer_start_pending and self.viewer_process is process
                    and process.state() != QtCore.QProcess.NotRunning):
                self.load_viewer()
        except RuntimeError:
            pass

    def _refresh_loading_indicator(self) -> None:
        indicator = getattr(self, "loading_indicator", None)
        if indicator is None:
            return
        if getattr(self, "_install_pending", False):
            message = getattr(self, "_install_caption", "Installing dependencies…")
            known = False
        elif getattr(self, "_viewer_start_pending", False):
            message, known = "Starting the local WebGL viewer…", False
        elif getattr(self, "_page_loading", False):
            message = f"Opening WebGL page: {self._page_progress}%"
            known = True
        elif getattr(self, "_dataset_loading", False):
            message, known = "Loading track data…", False
        else:
            indicator.setBusy(False)
            indicator.hide()
            self.loading_status.setText(getattr(self, "_loading_message", ""))
            self.loading_status.setVisible(bool(self.loading_status.text()))
            return
        self.loading_status.hide()
        indicator.setBusy(True)
        indicator.setLabelText(message)
        if known:
            indicator.setRange(0, 100)
            indicator.setValue(self._page_progress)
        else:
            indicator.setRange(0, 0)
        indicator.show()

    def _web_view_load_started(self) -> None:
        if not self._viewer_document_requested or self._closing_webgl:
            return
        self._viewer_loading_generation += 1
        self._page_loading = True
        self._page_progress = 0
        self._dataset_loading = False
        self._web_loading_query_pending = False
        self._web_loading_timer.stop()
        self._refresh_loading_indicator()

    def _web_view_load_progress(self, percent: int) -> None:
        if not self._viewer_document_requested or not self._page_loading or self._closing_webgl:
            return
        self._page_progress = max(0, min(100, percent))
        self._refresh_loading_indicator()

    def _web_view_load_finished(self, ok: bool) -> None:
        if not self._viewer_document_requested or self._closing_webgl:
            return
        self._page_loading = False
        if ok:
            self._log("[APP] embedded WebGL page loaded.")
            # Chromium's 100% only describes HTML/assets, not the asynchronous
            # Zarr reads. The viewer already exposes their actual loading flag.
            self._dataset_loading = True
            self._loading_message = "WebGL page opened. Waiting for track data."
            if self.isVisible():
                self._web_loading_timer.start()
                self._poll_web_loading()
        else:
            self._log("[APP] embedded WebGL page failed to load. Use Open in browser to separate WebGL from napari.")
            self._dataset_loading = False
            self._loading_message = "WebGL page could not open. Check the runtime log or use Open in browser."
            self._web_loading_timer.stop()
        self._refresh_loading_indicator()

    def _poll_web_loading(self) -> None:
        if (not self.isVisible() or self.web_view is None or self._closing_webgl
                or not self._viewer_document_requested or self._page_loading or self._web_loading_query_pending):
            return
        generation = self._viewer_loading_generation
        self._web_loading_query_pending = True
        script = """(() => ({
            reported: typeof window.__intracktive_loading === 'boolean',
            loading: window.__intracktive_loading === true,
            frames: Number(window.__intracktive_numTimes) || 0
        }))()"""
        reference = weakref.ref(self)
        def complete(state):
            panel = reference()
            if panel is not None and not sip.isdeleted(panel):
                panel._web_loading_state(state, generation)
        try:
            self.web_view.page().runJavaScript(script, complete)
        except RuntimeError:
            self._web_loading_query_pending = False
            self._web_loading_timer.stop()

    def _web_loading_state(self, state, generation: int) -> None:
        if generation != self._viewer_loading_generation or self._closing_webgl or not self._viewer_document_requested:
            return
        self._web_loading_query_pending = False
        if not isinstance(state, dict) or not state.get("reported"):
            self._dataset_loading = True
        else:
            self._dataset_loading = bool(state.get("loading"))
            if not self._dataset_loading:
                self._loading_message = ("Track data ready." if state.get("frames", 0) > 0 else
                                         "Viewer is open; no track data is ready yet.")
        self._refresh_loading_indicator()

    def _stop_browser_loading(self, message: str = "") -> None:
        self._viewer_document_requested = False
        self._viewer_loading_generation = getattr(self, "_viewer_loading_generation", 0) + 1
        self._page_loading = self._dataset_loading = self._viewer_start_pending = False
        self._web_loading_query_pending = False
        self._loading_message = message
        timer = getattr(self, "_web_loading_timer", None)
        if timer is not None:
            timer.stop()
        WebGLTracksPanel._refresh_loading_indicator(self)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._viewer_document_requested and not self._page_loading and not self._closing_webgl:
            self._web_loading_timer.start()

    def hideEvent(self, event) -> None:
        self._web_loading_timer.stop()
        super().hideEvent(event)

    def _viewer_process_error(self, error) -> None:
        if error == QtCore.QProcess.FailedToStart:
            self._loading_message = "Could not start the local viewer. See the runtime log."
            self._viewer_finished(-1, QtCore.QProcess.CrashExit)

    def _install_process_error(self, error) -> None:
        if error == QtCore.QProcess.FailedToStart:
            self._install_finished(-1, QtCore.QProcess.CrashExit)

    def open_external_browser(self) -> None:
        if self.viewer_process is None and self.viewer_server is None:
            self.start_viewer()
        if self.viewer_process is None and self.viewer_server is None:
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(self._viewer_url()))

    def serve_selected_zarr(self) -> None:
        zarr_path = Path(self.zarr_line.text()).expanduser()
        if not zarr_path.exists() or not zarr_path.is_dir():
            self._log(f"Choose an existing .zarr directory first: {zarr_path}")
            return
        if zarr_path.suffix != ".zarr":
            self._log("The selected folder does not end with .zarr. Serving it anyway, but inTRACKtive expects a Zarr bundle.")
        self.stop_data_server()
        port = find_available_port(DEFAULT_DATA_PORT)
        root = zarr_path.resolve()
        handler = functools.partial(CORSRequestHandler, directory=str(root), enable_logging=False)
        try:
            self.data_server = ThreadingHTTPServer(("127.0.0.1", port), handler)
        except OSError as exc:
            self._log(f"Cannot serve selected Zarr: {exc}")
            return
        self.data_server_root = root
        self.data_server_thread = threading.Thread(target=self.data_server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.data_server_thread.start()
        data_url = f"http://127.0.0.1:{port}/"
        self.data_url_line.setText(data_url)
        self.stop_data_btn.setEnabled(True)
        self._log(f"[APP] serving {root}")
        self._log(f"[APP] data url set to {data_url}")

    def stop_data_server(self) -> None:
        if self.data_server is None:
            return
        self._log("[APP] stopping local Zarr data server")
        self.data_server.shutdown()
        self.data_server.server_close()
        self.data_server = None
        self.data_server_thread = None
        self.data_server_root = None
        self.stop_data_btn.setEnabled(False)

    def _read_viewer_output(self) -> None:
        if self.viewer_process is None:
            return
        text = bytes(self.viewer_process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if text:
            self._log(text.rstrip())

    def _read_install_output(self) -> None:
        if self.install_process is None:
            return
        text = bytes(self.install_process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if text:
            self._log(text.rstrip())

    def _viewer_finished(self, exit_code: int, status: QtCore.QProcess.ExitStatus) -> None:
        self._log(f"[APP] inTRACKtive viewer stopped exit={exit_code} status={status}")
        self.viewer_process = None
        self._stop_browser_loading("Viewer stopped." if exit_code == 0 else "Local viewer stopped with an error. See the runtime log.")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.viewer_port.setEnabled(True)

    def _install_finished(self, exit_code: int, status: QtCore.QProcess.ExitStatus) -> None:
        self._log(f"[APP] install process finished exit={exit_code} status={status}")
        self.install_process = None
        self._install_pending = False
        self._loading_message = ("Dependencies installed. Restart Studio if the browser was updated." if exit_code == 0 else
                                 "Dependency installation failed. See the runtime log.")
        self._refresh_loading_indicator()
        self.install_btn.setEnabled(True)
        self.install_webengine_btn.setEnabled(True)

    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._closing_webgl = True
        self._web_loading_timer.stop()
        self.stop_data_server()
        self.stop_viewer()
        super().closeEvent(event)
