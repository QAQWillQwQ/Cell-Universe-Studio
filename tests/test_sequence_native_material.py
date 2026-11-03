"""Native presentation must not alter sequence identity or slider input."""
import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtTest, QtWidgets
from celluniverse_napari_app.ui.sequence_controls import SequencePlayButton, SequenceTimelineSlider


def application():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_native_frame_label_follows_sparse_identity_even_with_blocked_signals():
    app = application()
    slider = SequenceTimelineSlider()
    slider.resize(520, 46)
    slider.setRange(0, 2)
    slider.set_frame_numbers([3, 7, 12])
    with QtCore.QSignalBlocker(slider):
        slider.setValue(2)
    with patch.object(slider._native_region, "update", return_value=True) as native:
        assert not slider.grab().isNull()
        assert native.call_args.kwargs["text"] == "12"
        assert native.call_args.args[0] == QtCore.QRectF(slider.bubble_rect())
    assert slider.displayed_frame_number() == 12
    assert not slider.testAttribute(QtCore.Qt.WA_NativeWindow)
    assert not slider.findChildren(QtWidgets.QWidget)
    slider.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_scrub_and_keyboard_actions_keep_original_qt_signals():
    app = application()
    slider = SequenceTimelineSlider()
    slider.resize(520, 46)
    slider.setRange(0, 2)
    slider.set_frame_numbers([3, 7, 12])
    slider.show()
    app.processEvents()
    next_frame = QtTest.QSignalSpy(slider.nextFrameRequested)
    previous_frame = QtTest.QSignalSpy(slider.previousFrameRequested)
    play = QtTest.QSignalSpy(slider.playPauseRequested)
    QtTest.QTest.mousePress(slider, QtCore.Qt.LeftButton, pos=QtCore.QPoint(509, 21))
    QtTest.QTest.mouseRelease(slider, QtCore.Qt.LeftButton, pos=QtCore.QPoint(509, 21))
    assert slider.value() == 2
    assert slider.bubble_text() == "12"
    assert not slider.isSliderDown()
    for key in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right, QtCore.Qt.Key_Space):
        QtTest.QTest.keyClick(slider, key)
    assert [len(previous_frame), len(next_frame), len(play)] == [1, 1, 1]
    slider.close()
    slider.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_native_playback_symbol_and_loading_visibility_follow_state():
    app = application()
    button = SequencePlayButton()
    with patch.object(button._native_region, "update", return_value=True) as native:
        button.set_playback_state("pause")
        button.grab()
        assert native.call_args.kwargs["symbol"] == "pause.fill"
        assert not native.call_args.args[0].isEmpty()
        button.set_playback_state("loading")
        button.grab()
        assert native.call_args.args[0].isEmpty()
        button.set_playback_state("play")
        button.grab()
        assert native.call_args.kwargs["symbol"] == "play.fill"
    assert not button.testAttribute(QtCore.Qt.WA_NativeWindow)
    button.close()
    button.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
