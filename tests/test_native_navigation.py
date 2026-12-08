"""Native navigation keeps page identity and compact keyboard access."""
import os
from unittest.mock import patch

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
from celluniverse_napari_app.ui.navigation import GlassNavButton, InitializerTabStrip, PAGE_APPEARANCE


def test_pages_keep_unique_symbols_colors_and_native_content():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    pages = {'home', 'initializer', 'gallery', 'lineage_creator', 'monitor', 'diagnostics', 'video'}
    assert set(PAGE_APPEARANCE) == pages
    assert len({v[0] for v in PAGE_APPEARANCE.values()}) == len(pages)
    assert len({v[1] for v in PAGE_APPEARANCE.values()}) == len(pages)
    for key in PAGE_APPEARANCE:
        button = GlassNavButton(key, page_key=key)
        button.setCheckable(True)
        button.resize(button.sizeHint())
        with patch.object(button._material, 'update', return_value=True) as native:
            button.grab()
            assert native.call_args.kwargs['symbol'] == PAGE_APPEARANCE[key][0]
            assert native.call_args.kwargs['text'] == key
            button.set_compact(True)
            button.grab()
            assert native.call_args.kwargs['text'] == ''
            button.setChecked(True)
            button.resize(button.sizeHint())
            button.grab()
            assert native.call_args.kwargs['text'] == key
            assert native.call_args.kwargs['active']
        assert button.accessibleName() == key
        assert not button.testAttribute(QtCore.Qt.WA_NativeWindow)
        clicked = QtTest.QSignalSpy(button.clicked)
        QtTest.QTest.keyClick(button, QtCore.Qt.Key_Space)
        assert len(clicked) == 1
        button.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_native_hover_press_do_not_change_page_selection():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    button = GlassNavButton('Gallery', page_key='gallery')
    button.setCheckable(True)
    button.resize(button.sizeHint())
    button.show()
    app.processEvents()
    button.setDown(True)
    with patch.object(button._material, 'update', return_value=True) as native:
        button.grab()
        assert native.call_args.kwargs['pressed']
        assert not button.isChecked()
    button.close()
    button.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_dataset_tabs_route_clicks_close_and_overflow_by_id():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    strip = InitializerTabStrip()
    entries = [('position-a', 'Pos1', '/first/Pos1'), ('position-b', 'Pos1', '/second/Pos1')]
    selected = QtTest.QSignalSpy(strip.selectRequested)
    closed = QtTest.QSignalSpy(strip.closeRequested)
    created = QtTest.QSignalSpy(strip.newRequested)
    strip.set_sessions(entries, 'position-a')
    strip.fit_width(280)
    app.processEvents()
    assert strip.tabs.tabToolTip(1) == '/second/Pos1'
    assert not strip.tabs.tabIcon(0).isNull()
    QtTest.QTest.mouseClick(strip.tabs, QtCore.Qt.LeftButton, pos=strip.tabs.tabRect(1).center())
    assert list(selected) == [['position-b']]
    QtTest.QTest.mouseClick(strip.tabs, QtCore.Qt.LeftButton, pos=strip.tabs.tabRect(1).center())
    assert list(selected) == [['position-b'], ['position-b']]
    strip.tabs.tabButton(0, QtWidgets.QTabBar.RightSide).click()
    assert list(closed) == [['position-a']]
    strip.add_button.click()
    assert len(created) == 1
    # A scrolling strip still leaves the current short tab and its close button reachable.
    strip.fit_width(175)
    app.processEvents()
    assert strip.tabs.isVisible()
    close = strip.tabs.tabButton(1, QtWidgets.QTabBar.RightSide)
    assert strip.tabs.childAt(close.mapTo(strip.tabs, close.rect().center())) is close
    strip.fit_width(strip.minimum_width())
    assert strip.overflow.isVisible() and strip.tabs.isHidden()
    assert strip.add_button.isVisible()
    assert strip.add_button.geometry().left() > strip.overflow.geometry().right()
    QtTest.QTest.mouseClick(strip.add_button, QtCore.Qt.LeftButton)
    assert len(created) == 2
    strip._populate_menu()
    actions = strip.overflow.menu().actions()
    assert actions[1].isChecked()
    actions[0].trigger()
    assert list(selected)[-1] == ['position-a']
    actions[-1].trigger()
    assert list(closed)[-1] == ['position-b']
    strip.close()


def test_active_dataset_tab_keeps_contrast_on_a_transparent_toolbar():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    strip = InitializerTabStrip()
    strip.set_sessions([('a', 'Pos1', ''), ('b', 'Pos2', '')], 'a')
    strip.fit_width(strip.preferred_width())
    app.processEvents()
    rect = strip.tabs.tabRect(0)
    # Sample the interior above the favicon and text, below the outline.
    sample = QtCore.QPoint(rect.center().x(), rect.top() + 4)
    for foreground in (QtGui.QColor('#151829'), QtGui.QColor('#f4f5fa')):
        palette = strip.tabs.palette()
        palette.setColor(QtGui.QPalette.Window, QtGui.QColor(0, 0, 0, 0))
        palette.setColor(QtGui.QPalette.WindowText, foreground)
        strip.tabs.setPalette(palette)
        image = strip.tabs.grab().toImage()
        fill = image.pixelColor(sample * image.devicePixelRatio())
        assert abs(fill.lightness() - foreground.lightness()) >= 120
    strip.close()


@pytest.mark.parametrize('page_key,label', [('initializer', 'Cell Initializer'), ('monitor', 'Algorithm Monitor')])
def test_group_chip_keeps_page_icon_and_accent_in_every_group_state(page_key, label):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    button = GlassNavButton(label, page_key=page_key)
    button.setFixedHeight(30)
    accent = QtGui.QColor(PAGE_APPEARANCE[page_key][1])
    def painted_symbol(image, left):
        return {(x, y) for x in range(16) for y in range(16)
                if image.pixelColor(QtCore.QPoint(left + x, 7 + y) * image.devicePixelRatio()) == accent}

    with patch.object(button._material, 'update', return_value=False):
        original = painted_symbol(button.grab().toImage(), 9)
    assert len(original) >= 8
    for expanded in (True, False):
        button.set_group_chip(True, expanded)
        for compact in (False, True):
            button.set_compact(compact, show_selected=False)
            image = button.grab().toImage()
            scale = image.devicePixelRatio()
            assert painted_symbol(image, 8) == original
            rule = image.pixelColor(QtCore.QPoint(button.width() // 2, button.height() - 1) * scale)
            assert (rule == accent) == expanded
    button.close()


def test_group_releases_paint_device_when_icon_drawing_raises():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    button = GlassNavButton("Algorithm Monitor", page_key="monitor")
    button.set_group_chip(True, True)
    image = QtGui.QImage(button.size(), QtGui.QImage.Format_ARGB32)
    # Hold the painter as a traceback would, so cleanup cannot rely on GC.
    painter = QtGui.QPainter(image)
    with patch.object(QtGui, "QPainter", return_value=painter, Antialiasing=QtGui.QPainter.Antialiasing):
        with patch.object(button, "_paint_icon", side_effect=ValueError("icon paint failed")):
            with pytest.raises(ValueError, match="icon paint failed"):
                button.paintEvent(None)
    assert not painter.isActive()
    button.close()


def test_monitor_strip_uses_its_icon_color_and_clips_tabs_during_reversal():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    strip = InitializerTabStrip(page_key="monitor")
    strip.set_sessions([("a", "Pos3", ""), ("b", "Pos4", "")], "a")
    full = strip.preferred_width()
    strip.fit_width(full)
    strip.show()
    app.processEvents()
    rect = strip.tabs.tabRect(1)
    image = strip.tabs.grab().toImage()
    point = QtCore.QPoint(rect.center().x(), strip.tabs.height() - 1)
    assert image.pixelColor(point * image.devicePixelRatio()) == QtGui.QColor(PAGE_APPEARANCE["monitor"][1])
    second_tab = strip.tabs.tabRect(1)
    strip.set_expanded(False)
    strip._reveal.setCurrentTime(strip._reveal.duration() // 2)
    half = strip.width()
    assert 0 < half < full
    assert strip.tabs.tabRect(1) == second_tab
    assert not strip.overflow.isVisible()
    strip.set_expanded(True)
    assert strip.width() == half
    strip._reveal.setCurrentTime(strip._reveal.duration())
    assert strip.width() == full
    assert strip.add_button.isVisible()
    strip.close()



def test_monitor_rename_keeps_close_button_and_selection_during_reveal():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    strip = InitializerTabStrip(page_key="monitor")
    strip.set_sessions([("a", "A", ""), ("b", "B", "")], "b")
    strip.fit_width(320)
    strip.show()
    app.processEvents()
    close = strip.tabs.tabButton(0, QtWidgets.QTabBar.RightSide)
    strip.set_expanded(False)
    strip._reveal.setCurrentTime(strip._reveal.duration() // 3)
    position = strip._reveal.currentTime()
    strip.set_sessions([("a", "Pos3 & sample", "input TIFF directory"), ("b", "B", "")], "b")
    assert strip.tabs.currentIndex() == 1
    assert strip.tabs.tabText(0) == "Pos3 && sample"
    assert strip.tabs.tabToolTip(0) == "input TIFF directory"
    assert strip.tabs.tabButton(0, QtWidgets.QTabBar.RightSide) is close
    assert close.toolTip() == close.accessibleName() == "Close Pos3 & sample"
    assert not strip.expanded and strip._reveal.currentTime() == position
    strip.set_expanded(True)
    strip._reveal.setCurrentTime(strip._reveal.duration())
    app.processEvents()
    point = close.mapTo(strip, close.rect().center())
    assert strip.childAt(point) is close
    closed = QtTest.QSignalSpy(strip.closeRequested)
    QtTest.QTest.mouseClick(close, QtCore.Qt.LeftButton)
    assert list(closed) == [["a"]]
    strip.close()
