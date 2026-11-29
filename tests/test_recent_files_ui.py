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
        self.path = Path(self.temp.name).resolve()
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
        with patch('celluniverse_napari_app.ui.native_loader.preparation') as animation, patch(
            'celluniverse_napari_app.editor.csv_open.open_csv_with_error_dialog', return_value=True,
        ) as opened:
            animation.return_value.started = True
            animation.return_value.complete = False
            animation.return_value.error = ""
            buttons[0].click()
            dialog = self.editor._recent_open_dialog
            self.assertTrue(dialog.isVisible())
            self.assertEqual(dialog.minimum(), dialog.maximum())
            opened.assert_not_called()
            buttons[0].click()  # No second import while loading.
            from PyQt5.QtTest import QTest
            QTest.qWait(50)
            opened.assert_called_once()
            self.assertEqual(opened.call_args.args, (self.editor, path))
            self.assertTrue(callable(opened.call_args.kwargs['progress']))
            self.assertIsNone(self.editor._recent_open_dialog)

    def test_recent_loader_closes_after_error_and_allows_retry(self):
        from PyQt5.QtTest import QTest
        entry = dict(path=str(self.path / 'broken.tif'), kind='file')
        with patch.object(self.editor, '_open_recent_tiff_loaded', side_effect=ValueError('broken TIFF')), \
                patch.object(self.editor, '_show_tiff_load_error') as error:
            self.editor._open_recent_tiff(entry)
            QTest.qWait(50)
            error.assert_called_once()
            self.assertIsNone(self.editor._recent_open_dialog)
            self.editor._open_recent_tiff(entry)
            self.assertTrue(self.editor._recent_open_dialog.isVisible())
            QTest.qWait(50)
            self.assertEqual(error.call_count, 2)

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

    def test_main_window_drop_displays_one_loader_through_navigation_and_import(self):
        from PyQt5.QtTest import QTest
        from celluniverse_napari_app.app.local_app import CellUniverseLocalApp
        from celluniverse_napari_app.ui.loading_indicators import OrbProgressDialog

        host = QtWidgets.QMainWindow()
        host.show()
        observed = []
        def record(stage):
            dialogs = [d for d in host.findChildren(OrbProgressDialog) if d.isVisible()]
            observed.append((stage, len(dialogs), id(dialogs[0]) if dialogs else None))

        def navigate(key):
            record(key)
            return self.editor

        host._open_page = navigate
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(self.path / "sample.csv"))])
        drop = QtGui.QDropEvent(QtCore.QPointF(4, 4), QtCore.Qt.CopyAction,
                                mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
        with patch("celluniverse_napari_app.editor.csv_open.open_csv_with_error_dialog",
                   side_effect=lambda *args, **kwargs: record("import")):
            CellUniverseLocalApp.dropEvent(host, drop)
            self.assertTrue(drop.isAccepted())
            QTest.qWait(40)
        self.assertEqual([r[:2] for r in observed], [("initializer", 1), ("import", 1)])
        self.assertEqual(observed[0][2], observed[1][2])
        self.assertFalse(any(d.isVisible() for d in host.findChildren(OrbProgressDialog)))
        host.close()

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
            opened.assert_not_called()
            self.app.processEvents()
            self.assertTrue(self.editor._recent_open_dialog.isVisible())
            from PyQt5.QtTest import QTest
            for _ in range(120):
                if opened.called:
                    break
                QTest.qWait(50)
        self.assertTrue(enter.isAccepted())
        self.assertTrue(drop.isAccepted())
        opened.assert_called_once()
        self.assertEqual(opened.call_args.args, (self.editor, path))

    def test_recent_rows_fit_resized_viewport_without_clipped_text(self):
        from celluniverse_napari_app.ui.recent_files import RecentFileButton
        from celluniverse_napari_app.ui.theme import apply_theme
        paths = []
        for index in range(8):
            path = self.path / (f'pos{index}_' + 'Long_annotation_name_' * 6 + '.csv')
            path.touch()
            paths.append(dict(path=str(path), kind='csv', frame=46, index=0, count=80))
        self.settings.setValue(RECENT_CSV_SETTINGS_KEY, json.dumps(paths))
        self.editor._refresh_recent_tiff_panel()
        self.editor.set_recent_tiff_expanded(True, persist=False)
        page = self.editor.workspace_empty_page
        page.setParent(None)
        try:
            for theme in ('dark', 'light'):
                apply_theme(self.app, theme)
                for width, height in ((1500, 900), (900, 650), (620, 460)):
                    page.resize(width, height)
                    page.show()
                    self.app.processEvents()
                    scroll = self.editor.recent_files_scroll
                    self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
                    self.assertFalse(scroll.horizontalScrollBar().isVisible())
                    panel = self.editor.recent_tiff_panel
                    self.assertLessEqual(panel.width(), page.width())
                    if width == 1500:
                        self.assertGreaterEqual(panel.width(), 1000)
                        self.assertGreaterEqual(scroll.height(), 300)
                    rows = panel.findChildren(RecentFileButton)
                    self.assertEqual(len(rows), 8)
                    for row in rows:
                        self.assertLessEqual(row.width(), scroll.viewport().width())
                        for rect in row.text_rects():
                            self.assertTrue(row.rect().contains(rect), (row.rect(), rect, row.sizeHint()))
                        self.assertFalse(bool(row.property('nativeGlassActive')))
                    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
                    self.app.processEvents()
                    last = rows[-1]
                    bottom = last.mapTo(scroll.viewport(), last.rect().bottomLeft()).y()
                    self.assertLess(bottom, scroll.viewport().height())
        finally:
            page.setParent(self.editor.viewer_host)
            self.editor.viewer_host_layout.addWidget(page)
