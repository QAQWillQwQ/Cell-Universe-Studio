"""Keep the original handwriting and give the CSS time to finish a whole cycle."""
import json
import os
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets
import pytest

from celluniverse_napari_app.startup import startup_floating_glass as module


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_original_letters_are_bundled_in_reading_order():
    assert module.SCENE.is_file()
    data = module.SCENE.with_name("glyphs.js").read_text()
    wordmark = json.loads(data.split("window.floatingGlyphs = ")[1].rstrip(";\n"))
    assert wordmark["size"] == [1672, 941]
    assert "".join(g["char"] for g in wordmark["letters"]) == "CellUniverseStudio"
    assert all(g["d"].startswith("M") and g["bounds"][2] > 0 for g in wordmark["letters"])


@pytest.mark.parametrize("ready_at, finish_at", [(-1, 10), (2.35, 10), (9.9, 10), (12.2, 20)])
def test_ready_editor_finishes_the_current_css_cycle(app, ready_at, finish_at):
    splash = module.StartupSplash()
    try:
        splash._native = Mock()
        splash._native.CGSFloatingSceneState.return_value = 2
        clock = splash._native.CGSFloatingSceneTime
        clock.return_value = ready_at
        with patch.object(splash, "close") as close:
            splash._tick()
            splash.complete()
            clock.return_value = finish_at - .02
            splash._tick()
            close.assert_not_called()
            clock.return_value = finish_at
            splash._tick()
            close.assert_called_once()
    finally:
        splash._native = None
        splash.close()


def test_waiting_editor_can_loop_and_qt_canvas_is_clear(app):
    splash = module.StartupSplash()
    try:
        with patch.object(splash, "close") as close:
            splash._register_time(22.5)
            splash._tick()
            close.assert_not_called()
        image = QtGui.QImage(500, 310, QtGui.QImage.Format_ARGB32_Premultiplied)
        image.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(image)
        splash._paint_scene(painter, QtCore.QRectF(image.rect()), 100, 4.)
        painter.end()
        assert not any(image.constBits().asstring(image.sizeInBytes()))
        assert splash.windowFlags() & QtCore.Qt.NoDropShadowWindowHint
        assert splash.windowFlags() & QtCore.Qt.WindowTransparentForInput
    finally:
        splash.close()
