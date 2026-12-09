"""Native regions preserve Qt composition and own only top-level decoration."""
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.ui import native_glass as module


def test_navigation_symbol_avoids_appkit_without_a_cocoa_window():
    image = Mock()
    appkit = SimpleNamespace(NSImage=image, NSFontWeightRegular=0, NSImageSymbolConfiguration=Mock())
    with patch.object(module.sys, 'platform', 'darwin'), \
         patch.object(module, '_has_cocoa_window', return_value=False), \
         patch.dict(module.sys.modules, AppKit=appkit):
        assert module.native_symbol_icon('waveform.path.ecg', QtGui.QColor('orange')).isNull()
    image.imageWithSystemSymbolName_accessibilityDescription_.assert_not_called()


def make_region():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = QtWidgets.QWidget(); window.resize(400, 200)
    owner = QtWidgets.QWidget(window); owner.setGeometry(30,40,100,30)
    window.show(); app.processEvents()
    region = module.NativeGlassRegion(owner, role='timeline')
    bridge = SimpleNamespace(CGSCreateGlassRegion=Mock(return_value=1234),
        CGSUpdateGlassRegion=Mock(return_value=2), CGSRemoveGlassRegion=Mock())
    return app, window, owner, region, bridge


def test_region_never_creates_native_child_and_maps_native_text():
    app, window, owner, region, bridge = make_region()
    try:
        with patch.object(module, '_has_cocoa_window', return_value=True), \
             patch.object(module, 'glass_effects_enabled', return_value=True), \
             patch.object(module, '_load_bridge', return_value=bridge), \
             patch.object(owner, 'winId', side_effect=AssertionError('No native canvas child')):
            assert region.update(QtCore.QRectF(5,2,60,25), text='54', symbol='play.fill', color=QtGui.QColor('#24aaff'))
            args = bridge.CGSUpdateGlassRegion.call_args.args
            assert args[1:5] == (35.,42.,60.,25.)
            data=json.loads(args[5]); assert data['text']=='54' and data['symbol']=='play.fill'
            assert data['clip']==[0.,0.,60.,25.]
            assert not owner.testAttribute(QtCore.Qt.WA_NativeWindow)
            assert not owner.testAttribute(QtCore.Qt.WA_TranslucentBackground)
            owner.hide(); app.processEvents()
            assert not region.active
            assert not json.loads(bridge.CGSUpdateGlassRegion.call_args.args[-1])['visible']
    finally:
        region.close(); window.close(); window.deleteLater(); app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete)
    bridge.CGSRemoveGlassRegion.assert_called_once()


def test_missing_native_region_uses_plain_fallback_without_loading_bridge():
    app, window, owner, region, bridge = make_region()
    try:
        with patch.object(module, '_has_cocoa_window', return_value=False), patch.object(module,'_load_bridge') as load:
            assert not region.update(QtCore.QRectF(owner.rect()), text='12')
            load.assert_not_called()
    finally:
        window.close(); window.deleteLater(); app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete)


def test_reparent_detaches_old_decoration_and_destruction_cancels_queued_sync():
    app, window, owner, region, bridge = make_region()
    other = QtWidgets.QWidget(); other.show()
    with patch.object(module, '_has_cocoa_window', return_value=True), \
         patch.object(module, 'glass_effects_enabled', return_value=True), \
         patch.object(module, '_load_bridge', return_value=bridge):
        assert region.update(QtCore.QRectF(owner.rect()), text='17')
        owner.setParent(other); owner.show(); app.processEvents()
        assert bridge.CGSRemoveGlassRegion.call_count==1
        assert bridge.CGSCreateGlassRegion.call_count==2
        owner.deleteLater(); app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete); app.processEvents()
        assert bridge.CGSRemoveGlassRegion.call_count==2
    for w in (window,other):w.close();w.deleteLater()
    app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete)


def test_parented_loader_uses_its_own_window_clip():
    app, window, owner, unused, bridge = make_region()
    dialog = QtWidgets.QDialog(owner)
    dialog.resize(380, 280)
    bar = QtWidgets.QWidget(dialog)
    bar.setGeometry(16, 46, 348, 212)
    dialog.show()
    app.processEvents()
    region = module.NativeGlassRegion(bar, role="loader")
    try:
        with patch.object(module, "_has_cocoa_window", return_value=True), \
             patch.object(module, "glass_effects_enabled", return_value=True), \
             patch.object(module, "_load_bridge", return_value=bridge):
            for offset in (-120, 180):
                dialog.move(window.pos() + QtCore.QPoint(offset, 70))
                app.processEvents()
                assert region.update(bar.rect())
                args = bridge.CGSUpdateGlassRegion.call_args.args
                assert args[1:5] == (16., 46., 348., 212.)
                assert json.loads(args[-1])["clip"] == [0., 0., 348., 212.]
    finally:
        region.close()
        unused.close()
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
