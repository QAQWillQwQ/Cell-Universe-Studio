"""Actual frame numbers and the annotation panel's independent canvas lane."""
import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtTest, QtWidgets
import pytest

from celluniverse_napari_app.ui.frame_number_input import FrameNumberInput
from celluniverse_napari_app.ui.annotation_available import PreviousAnnotationButton
from celluniverse_napari_app.ui.viewer_controls import ViewerHostFrame


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_frame_entry_jumps_to_actual_number_not_slider_offset(app):
    entry = FrameNumberInput()
    entry.set_frames([3, 7, 12, 149], 0)
    requested = QtTest.QSignalSpy(entry.frameIndexRequested)
    entry.setText("12")
    QtTest.QTest.keyClick(entry, QtCore.Qt.Key_Return)
    assert list(requested) == [[2]]
    assert entry.text() == "12"
    with patch.object(QtWidgets.QToolTip, "showText"):
        for invalid in ("4", "999", ""):
            entry.setText(invalid)
            QtTest.QTest.keyClick(entry, QtCore.Qt.Key_Return)
        assert list(requested) == [[2]]
    entry.set_frames([20, 30], 1)
    assert entry.text() == "30"
    entry.setText("20")
    QtTest.QTest.keyClick(entry, QtCore.Qt.Key_Escape)
    assert entry.text() == "30"
    entry.set_frames([])
    assert not entry.isEnabled() and not entry.text()


def test_loading_does_not_overwrite_a_number_being_typed(app):
    window = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(window)
    entry = FrameNumberInput()
    other = QtWidgets.QPushButton("Other")
    layout.addWidget(entry)
    layout.addWidget(other)
    entry.set_frames([3, 7, 12], 0)
    window.show()
    entry.setFocus()
    app.processEvents()
    entry.setText("12")
    entry.set_current_index(1)
    assert entry.text() == "12"
    other.setFocus()
    app.processEvents()
    assert entry.text() == "7"
    window.close()


def test_first_click_replaces_existing_frame_number(app):
    window = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(window)
    entry, other = FrameNumberInput(), QtWidgets.QPushButton('Other')
    layout.addWidget(entry)
    layout.addWidget(other)
    entry.set_frames([13, 49], 0)
    window.show()
    other.setFocus()
    app.processEvents()
    QtTest.QTest.mouseClick(entry, QtCore.Qt.LeftButton)
    QtTest.QTest.keyClicks(entry, '49')
    assert entry.text() == '49'
    window.close()


def test_annotation_floats_above_timeline_and_follows_resize(app):
    host = ViewerHostFrame()
    host.resize(900, 500)
    timeline, toggle = QtWidgets.QWidget(), QtWidgets.QToolButton()
    timeline.setFixedHeight(42)
    toggle.setFixedSize(25, 25)
    host.set_bottom_overlay_widgets(timeline, toggle)
    badge = PreviousAnnotationButton()
    host.set_above_timeline_widget(badge)
    host.show()
    timeline.show()
    badge.show()
    app.processEvents()
    host.position_bottom_overlay_widgets()
    before_width = timeline.width()
    assert badge.parent() is host
    assert badge.geometry().bottom() < timeline.y()
    assert host.width() - badge.geometry().right() == 11
    badge.setText("Previous Annotation Available · 12")
    host.position_above_timeline_widget()
    assert timeline.width() == before_width
    host.resize(600, 400)
    app.processEvents()
    assert badge.geometry().bottom() < timeline.y()
    assert host.width() - badge.geometry().right() == 11
    host.close()


def test_annotation_menu_opens_upward(app):
    host = QtWidgets.QWidget()
    host.setGeometry(50, 50, 600, 500)
    badge = PreviousAnnotationButton(host)
    badge.setGeometry(280, 420, 300, 36)
    host.show()
    app.processEvents()
    menu = QtWidgets.QMenu(host)
    menu.addAction("Import existing annotation")
    menu.addAction("Refresh GT inventory")
    with patch.object(menu, "popup") as popup:
        badge.popup_above(menu)
    anchor = popup.call_args.args[0]
    assert anchor.y() + menu.sizeHint().height() <= badge.mapToGlobal(QtCore.QPoint()).y()
    host.close()
