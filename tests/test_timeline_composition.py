"""Timeline children must preserve the canvas pixels already composed by Qt."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import pytest
from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.ui.theme import apply_theme
from celluniverse_napari_app.ui.visual_style import apply_visual_style
from celluniverse_napari_app.ui.native_glass import prepare_canvas_overlay
from celluniverse_napari_app.ui.sequence_controls import (
    SequenceTimelineSlider, SliceTimelineSlider, SequenceStepButton, SequencePlayButton,
)
from celluniverse_napari_app.ui.frame_number_input import FrameNumberInput
from celluniverse_napari_app.editor.synced_review import FrameRangeSlider


class Backdrop(QtWidgets.QWidget):
    @staticmethod
    def color_at(x):
        return QtGui.QColor("#33645e" if (x // 80) % 2 == 0 else "#221e40")

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        for x in range(0, self.width(), 80):
            painter.fillRect(x, 0, 80, self.height(), self.color_at(x))


@pytest.mark.parametrize("kind", ["sequence", "slice", "sync2", "sync4"])
@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("style", ["fancy", "minimal"])
def test_canvas_continues_across_transport_and_timeline(kind, theme, style):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    old_theme = app.property("cellGenesisTheme") or "dark"
    old_style = app.property("cellGenesisVisualStyle") or "fancy"
    apply_theme(app, theme)
    apply_visual_style(app, style)
    window = Backdrop()
    window.resize(1000, 120)
    panel = QtWidgets.QWidget(window)
    panel.setObjectName("SequenceControls")
    prepare_canvas_overlay(panel)
    layout = QtWidgets.QHBoxLayout(panel)
    layout.setContentsMargins(2, 0, 2, 0)
    layout.setSpacing(6)
    nav = QtWidgets.QWidget(panel)
    nav.setObjectName("SequenceNavigation")
    buttons = QtWidgets.QHBoxLayout(nav)
    buttons.setContentsMargins(0, 0, 0, 0)
    buttons.setSpacing(1)
    for button in (SequenceStepButton(-1), SequencePlayButton(), SequenceStepButton(1)):
        buttons.addWidget(button)
    entry = FrameNumberInput()
    entry.set_frames(range(150), 30)
    buttons.addWidget(entry)
    if kind.startswith("sync"):
        slider = FrameRangeSlider(list(range(150)), int(kind[-1]), panel)
    else:
        slider = SliceTimelineSlider(panel) if kind == "slice" else SequenceTimelineSlider(panel)
        slider.setRange(0, 149)
    layout.addWidget(nav)
    layout.addWidget(slider, 1)
    try:
        window.show()
        for width, value in ((980, 30), (730, 110), (880, 50)):
            panel.setGeometry(10, 35, width, 48)
            slider.setValue(value)
            app.processEvents()
            rendered = window.grab().toImage()
            # These clear lanes cross both sides of the former seam and the
            # whole rail, outside glyphs and ticks. Alpha=0 used to punch a
            # rectangular hole in the backing store at the slider boundary.
            for x in range(panel.x() + 2, panel.geometry().right() - 2, 7):
                for y in (panel.y() + 2, panel.geometry().bottom() - 1):
                    assert rendered.pixelColor(x, y) == window.color_at(x), (kind, theme, style, x, y)
    finally:
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        apply_theme(app, old_theme)
        apply_visual_style(app, old_style)
