"""Native navigation keeps page identity and compact keyboard access."""
import os
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5 import QtCore, QtTest, QtWidgets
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
    QtTest.QTest.mouseClick(strip.tabs, QtCore.Qt.LeftButton, pos=strip.tabs.tabRect(1).center())
    assert list(selected) == [['position-b']]
    QtTest.QTest.mouseClick(strip.tabs, QtCore.Qt.LeftButton, pos=strip.tabs.tabRect(1).center())
    assert list(selected) == [['position-b'], ['position-b']]
    strip.tabs.tabButton(0, QtWidgets.QTabBar.RightSide).click()
    assert list(closed) == [['position-a']]
    strip.add_button.click()
    assert len(created) == 1
    # Even when only one whole tab fits, names such as Pos1 stay legible.
    strip.fit_width(128)
    app.processEvents()
    option = QtWidgets.QStyleOptionTab()
    strip.tabs.initStyleOption(option, 1)
    assert option.text == 'Pos1'
    strip.fit_width(42)
    assert strip.overflow.isVisible() and strip.tabs.isHidden()
    strip._populate_menu()
    actions = strip.overflow.menu().actions()
    assert actions[1].isChecked()
    actions[0].trigger()
    assert list(selected)[-1] == ['position-a']
    actions[-1].trigger()
    assert list(closed)[-1] == ['position-b']
    strip.close()
