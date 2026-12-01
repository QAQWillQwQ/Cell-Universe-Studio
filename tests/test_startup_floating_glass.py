"""Glyph geometry stays registered with the desktop lens throughout assembly."""
import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets
import pytest

from celluniverse_napari_app.startup import startup_floating_glass as module


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_poses_assemble_into_three_words_without_clipping(app):
    letters = module._wordmark()
    assert len(letters) == len("CellUniverseStudio")
    assert max(g.delay for g in letters) + 1.52 < module.ASSEMBLY_SECONDS
    for letter in letters:
        assert letter.pose(0.)[-1] == 0.
        assert letter.pose(module.ASSEMBLY_SECONDS) == (letter.x, letter.y, 0., 1., 1.)
        box = letter.path.boundingRect().translated(letter.x, letter.y)
        assert QtCore.QRectF(0, 0, module.WIDTH, module.HEIGHT).contains(box)
        assert {cmd[0] for cmd in module._commands(letter.path)} <= {0, 1, 2}
    top, bottom = letters[:12], letters[12:]
    assert max(g.y for g in top) < min(g.y for g in bottom)
    word_space = top[4].path.boundingRect().translated(top[4].x, top[4].y).left()
    assert word_space - top[3].path.boundingRect().translated(top[3].x, top[3].y).right() > 10


def test_transparent_fallback_completes_only_when_main_window_ready(app):
    splash = module.StartupSplash(style="fancy")
    try:
        with patch.object(module.time, "monotonic", return_value=splash._started + 20):
            with patch.object(splash, "close") as close:
                splash._tick()
                close.assert_not_called()
                assert splash.visual_progress == 100.
                img = QtGui.QImage(1000, 510, QtGui.QImage.Format_ARGB32_Premultiplied)
                img.fill(QtCore.Qt.transparent)
                p = QtGui.QPainter(img)
                splash._paint_scene(p, QtCore.QRectF(img.rect()), 100, 20)
                p.end()
                assert all(img.pixelColor(x, y).alpha() == 0 for x in (0, 999) for y in (0, 509))
                assert any(img.pixelColor(x, 229).alpha() > 200 for x in range(150, 850))
                splash.complete()
                splash._tick()
                close.assert_called_once()
    finally:
        splash.close()
        splash.deleteLater()
