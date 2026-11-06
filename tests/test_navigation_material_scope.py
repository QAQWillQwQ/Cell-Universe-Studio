"""Navigation material must not replace unrelated control presentation."""
import ast
import os
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.ui import native_glass
from celluniverse_napari_app.ui.dialog_glass import DialogGlassManager
from celluniverse_napari_app.ui.sculpted_buttons import SculptedActionButton
from celluniverse_napari_app.ui.holographic_toggle import HolographicToggle
from celluniverse_napari_app.ui.value_controls import DatasetGammaSlider
from celluniverse_napari_app.ui.sequence_controls import SequencePlayButton, SequenceStepButton


def test_native_region_call_sites_stay_with_explicitly_migrated_controls():
    source = Path(__file__).resolve().parents[1] / 'src/celluniverse_napari_app'
    allowed = {'ui/native_glass.py', 'ui/navigation.py', 'ui/dialog_glass.py',
               'ui/native_loader.py', 'ui/memory_monitor.py', 'ui/native_timeline.py'}
    for path in source.rglob('*.py'):
        if path.relative_to(source).as_posix() in allowed:
            continue
        tree = ast.parse(path.read_text())
        references = [node for node in ast.walk(tree)
                      if (isinstance(node, ast.Name) and node.id == 'NativeGlassRegion')
                      or (isinstance(node, ast.Attribute) and node.attr == 'NativeGlassRegion')
                      or (isinstance(node, ast.alias) and node.name == 'NativeGlassRegion')]
        assert not references, f'Native material expanded outside its approved controls: {path}'


def test_existing_control_renderers_do_not_install_navigation_material():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    controls = [SculptedActionButton('Auto Detect'), HolographicToggle(),
                DatasetGammaSlider(), SequencePlayButton(), SequenceStepButton(1)]
    try:
        with patch.object(native_glass, 'NativeGlassRegion', side_effect=AssertionError('Unrelated control migrated')):
            for control in controls:
                control.resize(control.sizeHint())
                assert not control.grab().isNull()
    finally:
        for control in controls:
            control.close()
            control.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_native_tooltip_routing_only_applies_over_navigation():
    class Tip(QtWidgets.QLabel):
        def inherits(self, name):
            return name == 'QTipLabel' or super().inherits(name)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    manager = DialogGlassManager()
    tip = Tip('Gallery')
    owner = QtWidgets.QWidget()
    native = Mock()
    native.update.return_value = True
    try:
        with patch.object(QtWidgets.QApplication, 'widgetAt', return_value=owner), \
                patch.object(native_glass, 'NativeGlassRegion', return_value=native) as create:
            assert not manager.eventFilter(tip, QtCore.QEvent(QtCore.QEvent.Paint))
            create.assert_not_called()
            owner.setObjectName('NavButton')
            assert manager.eventFilter(tip, QtCore.QEvent(QtCore.QEvent.Paint))
            create.assert_called_once()
            owner.setObjectName('OrdinaryControl')
            assert not manager.eventFilter(tip, QtCore.QEvent(QtCore.QEvent.Paint))
            native.hide.assert_called_once()
    finally:
        for widget in (tip, owner):
            widget.deleteLater()
        manager.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
