"""Real Qt ownership checks for the diagnostic command's finite lifetime."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5 import QtCore, QtWidgets, sip


SPEC = importlib.util.spec_from_file_location(
    "studio_gui_cleanup_test", Path(__file__).resolve().parents[1] / "packaging/launcher.py")
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def make_test_widgets(retained):
    window = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(window)
    child = QtWidgets.QPushButton("Synthetic check", window)
    layout.addWidget(child)
    parentless = QtWidgets.QLineEdit("Not in the original cleanup list")
    menu = QtWidgets.QMenu()
    menu.addAction("Test")
    # These Python cycles must not leave native controls for SIP's exit hook.
    window.reference_cycle = window
    parentless.reference_cycle = {"widget": parentless}
    retained.extend((window, child, parentless, menu))


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.mark.parametrize("fails", [False, True])
def test_cleanup_preserves_existing_widgets_even_when_check_raises(app, tmp_path, fails):
    existing = QtWidgets.QLineEdit("Keep this editor")
    existing.show()
    app.processEvents()
    original_quit = app.quitOnLastWindowClosed()
    retained = []

    def synthetic_check(_):
        app.setQuitOnLastWindowClosed(False)
        make_test_widgets(retained)
        if fails:
            raise ValueError("synthetic failure")
        return {"status": "passed"}

    try:
        with patch.object(launcher, "_gui_self_test", synthetic_check):
            if fails:
                with pytest.raises(ValueError, match="synthetic failure"):
                    launcher.gui_self_test(tmp_path)
            else:
                report = launcher.gui_self_test(tmp_path)
                assert report["qt_cleanup"]["application_created"] is False
                assert report["qt_cleanup"]["test_widgets_before"] >= 4
                assert report["qt_cleanup"]["test_widgets_after"] == 0
                assert report["qt_cleanup"]["existing_widgets_preserved"] >= 1
        assert all(sip.isdeleted(widget) for widget in retained)
        assert not sip.isdeleted(existing)
        assert existing.isVisible()
        assert existing.text() == "Keep this editor"
        assert app.quitOnLastWindowClosed() == original_quit
    finally:
        existing.close()
        existing.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def probe_new_application(output):
    assert QtWidgets.QApplication.instance() is None
    retained = []

    def synthetic_check(_):
        make_test_widgets(retained)
        return {"status": "passed"}

    with patch.object(launcher, "_gui_self_test", synthetic_check):
        report = launcher.gui_self_test(Path(output))
    assert all(sip.isdeleted(widget) for widget in retained)
    assert report["qt_cleanup"]["application_created"] is True
    assert report["qt_cleanup"]["widgets_after"] == 0
    print(json.dumps(report), flush=True)


def test_created_application_exits_normally_with_no_native_widgets(tmp_path):
    # A subprocess checks both ownership when no application exists and the
    # actual SIP interpreter exit hook; the outer pytest process owns its app.
    command = "import runpy,sys; runpy.run_path(sys.argv[1])['probe_new_application'](sys.argv[2])"
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-I", "-B", "-c", command, __file__, str(tmp_path)],
        text=True, capture_output=True, timeout=30,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    assert report["qt_cleanup"]["test_widgets_before"] >= 4
    assert report["qt_cleanup"]["widgets_after"] == 0
