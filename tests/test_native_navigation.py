"""Native navigation keeps page identity and compact keyboard access."""
import os
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5 import QtCore, QtTest, QtWidgets
from celluniverse_napari_app.ui.navigation import GlassNavButton, PAGE_APPEARANCE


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
