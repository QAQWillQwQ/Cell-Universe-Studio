"""Recent GT and drop dispatch use the same safe CSV open path."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
from celluniverse_napari_app.editor.csv_open import RECENT_CSV_SETTINGS_KEY
import json


class RecentFilesUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.app.setProperty("cellGenesisVisualStyle", "fancy")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        self.settings = QtCore.QSettings(str(self.path / 'prefs.ini'), QtCore.QSettings.IniFormat)
        self.editor = InitialStateBuilder(settings=self.settings)
        self.editor._recovery_prompt_handled = True

    def tearDown(self):
        self.editor._close_approved = True
        self.editor.close()
        self.editor.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.temp.cleanup()

    def test_csv_recent_button_reopens_its_annotation_source(self):
        path = self.path / 'sample.csv'
        path.write_text('frame,x,y,z\n1,2,3,4\n')
        self.settings.setValue(RECENT_CSV_SETTINGS_KEY, json.dumps([dict(path=str(path),kind='csv',frame=1,index=0,count=3)]))
        self.editor._refresh_recent_tiff_panel()
        buttons = self.editor.recent_tiff_panel.findChildren(QtWidgets.QPushButton, 'RecentTiffButton')
        self.assertEqual(len(buttons), 1)
        self.assertIn('GT CSV', buttons[0].text())
        self.assertFalse(bool(buttons[0].property('qtCanvasOverlay')))
        with patch('celluniverse_napari_app.editor.csv_open.open_csv_with_error_dialog', return_value=True) as opened:
            buttons[0].click()
        opened.assert_called_once_with(self.editor, path)

    def test_csv_drop_dispatches_and_rejects_multiple_sources(self):
        mime = QtCore.QMimeData()
        a, b = self.path/'a.csv', self.path/'b.csv'
        a.write_text('x,y,z\n1,2,3\n');b.write_text(a.read_text())
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(a))])
        self.assertTrue(self.editor._visualizer_inputs_from_mime(mime))
        with patch('celluniverse_napari_app.editor.csv_open.open_csv_with_error_dialog', return_value=True) as opened:
            self.assertTrue(self.editor._load_visualizer_mime_with_error_dialog(mime))
        opened.assert_called_once_with(self.editor,a)
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(a)),QtCore.QUrl.fromLocalFile(str(b))])
        with patch.object(QtWidgets.QMessageBox,'warning'), patch('celluniverse_napari_app.editor.csv_open.open_csv_with_error_dialog') as opened:
            self.assertFalse(self.editor._load_visualizer_mime_with_error_dialog(mime))
            opened.assert_not_called()

    def test_recent_panel_can_install_actual_native_material(self):
        panel=self.editor.recent_tiff_panel
        self.assertFalse(bool(panel.property('qtCanvasOverlay')))
        self.editor.show()
        with patch('celluniverse_napari_app.editor.initial_state_tool.apply_macos_vibrancy',return_value=2) as native:
            self.editor._install_recent_tiff_native_glass(allow_hidden=True)
        native.assert_called_once()
        self.assertTrue(native.call_args.kwargs['clear_style'])
        self.assertTrue(native.call_args.kwargs['behind_window'])
        self.assertEqual(panel.property('nativeGlassResult'),2)

    def test_csv_drop_reaches_editor_from_nested_recent_viewport(self):
        path = self.path / 'sample.csv'
        path.write_text('frame,x,y,z\n1,2,3,4\n')
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(path))])
        self.editor.show()
        target = self.editor.recent_files_scroll.viewport()
        enter = QtGui.QDragEnterEvent(QtCore.QPoint(4, 4), QtCore.Qt.CopyAction,
                                     mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
        drop = QtGui.QDropEvent(QtCore.QPointF(4, 4), QtCore.Qt.CopyAction,
                               mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
        with patch('celluniverse_napari_app.editor.csv_open.open_csv_with_error_dialog', return_value=True) as opened:
            self.app.sendEvent(target, enter)
            self.app.sendEvent(target, drop)
        self.assertTrue(enter.isAccepted())
        self.assertTrue(drop.isAccepted())
        opened.assert_called_once_with(self.editor, path)
