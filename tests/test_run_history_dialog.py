import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.diagnostics.run_history_dialog import RunHistoryDialog, _open_path


class RunHistoryDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / 'session_Pos4'
        self.run.mkdir()
        self.csv = self.run / '1~40✅Pos4.csv'
        self.csv.write_text('frame,name\n40,C1\n')
        self.record = SimpleNamespace(path=self.run, dataset='Pos4', state='paused', created=1796610000,
                                      start=38, accepted=40, start_kind='Manual correction',
                                      source=self.csv, parent_run=None, manual_reviews=())
        self.history = Mock()
        self.history.runs.return_value = [self.record]
        self.history.files.return_value = [SimpleNamespace(path=self.csv, label='Saved correction')]
        self.history.deletion_outputs.return_value = ()
        self.active = []
        self.dialog = RunHistoryDialog(self.history, lambda: tuple(self.active), None)
        self.dialog.show()
        self.dialog.refresh()
        self.wait()
        self.addCleanup(self.dialog.close)

    def wait(self, dialog=None):
        dialog = dialog or self.dialog
        until = time.monotonic() + 5
        while dialog._tickets and time.monotonic() < until:
            self.app.processEvents()
            QtCore.QThread.msleep(2)
        self.assertFalse(dialog._tickets)

    def test_results_actions_open_actual_output_and_reveal_exact_csv(self):
        item = self.dialog.runs_table.currentItem()
        self.assertEqual((item.text(0), item.text(2), item.text(3)), ('Pos4', '38', '40'))
        self.assertEqual(self.dialog.files_table.currentItem().text(0), 'Saved correction')
        with patch('celluniverse_napari_app.diagnostics.run_history_dialog._open_path') as opened:
            self.dialog.file_button.click()
            opened.assert_called_with(self.csv, False)
            self.dialog.reveal_button.click()
            opened.assert_called_with(self.csv, True)
            self.dialog.folder_button.click()
            opened.assert_called_with(self.run, False)
        if sys.platform == 'darwin':
            with patch('subprocess.Popen') as launch:
                _open_path(self.csv, True)
                launch.assert_called_once_with(['/usr/bin/open', '-R', str(self.csv)])

    def test_locate_run_starts_beside_the_selected_record(self):
        from celluniverse_napari_app.runtime import file_dialog_history as dialogs

        settings = QtCore.QSettings(str(self.run.parent / 'history.ini'), QtCore.QSettings.IniFormat)
        elsewhere = self.run.parent / 'different run collection'
        elsewhere.mkdir()
        opened = []

        def inspect(dialog):
            opened.append(Path(dialog.directory().absolutePath()).resolve())
            return QtWidgets.QDialog.Rejected

        with patch.object(dialogs.QtCore, 'QSettings', return_value=settings), \
                patch.object(QtWidgets.QFileDialog, 'exec_', inspect):
            dialogs.remember_directory('monitor_history_run', elsewhere)
            self.dialog.locate_button.click()
        self.assertEqual(opened, [self.run.parent.resolve()])
        self.history.remember.assert_not_called()

    def test_double_click_run_browses_files_and_opens_selected_csv_in_editor(self):
        metadata = self.run / 'status.json'
        metadata.write_text('{"state":"paused"}')
        subdir = self.run / 'transitions' / 'f0040'
        subdir.mkdir(parents=True)
        (subdir / 'worker.log').write_text('frame 40')
        self.dialog.manual_filter.click()
        self.wait()
        row = self.dialog.runs_table.currentItem()
        self.assertEqual(row.text(5), 'Manual correction')
        self.dialog.runs_table.itemDoubleClicked.emit(row, 0)
        self.wait()
        detail = self.dialog._details
        self.assertTrue(detail.isVisible())
        self.assertEqual(detail.tree.currentItem().text(0), self.csv.name)
        flags = QtCore.Qt.MatchContains | QtCore.Qt.MatchRecursive
        self.assertIn('worker state', detail.tree.findItems(metadata.name, flags)[0].text(1))
        folder = detail.tree.findItems('transitions', flags)[0]
        folder.setExpanded(True)
        self.wait()
        folder.child(0).setExpanded(True)
        self.wait()
        self.assertEqual(folder.child(0).child(0).text(0), 'worker.log')
        selected = []
        self.dialog.edit_csv_requested.connect(selected.append)
        detail.edit_button.click()
        self.assertEqual(selected, [str(self.csv)])
        self.assertFalse(detail.isVisible())

    def test_cancel_active_guard_and_confirmed_delete(self):
        removed = []
        self.dialog.removed.connect(removed.append)
        def choose(role):
            def click():
                box = self.app.activeModalWidget()
                self.assertIn(str(self.run), box.text())
                next(b for b in box.buttons() if box.buttonRole(b) == role).click()
            QtCore.QTimer.singleShot(0, click)
            self.dialog.delete_button.click()
        choose(QtWidgets.QMessageBox.RejectRole)
        self.history.delete.assert_not_called()
        self.active.append(self.run)
        self.dialog.update_actions()
        self.assertFalse(self.dialog.delete_button.isEnabled())
        self.active.clear()
        self.dialog.update_actions()
        choose(QtWidgets.QMessageBox.DestructiveRole)
        self.wait()
        self.history.delete.assert_called_once_with(self.record, active=(), expected_outputs=())
        self.assertEqual(removed, [self.run])

    def test_deleting_attached_paused_run_from_monitor_clears_views_and_keeps_input(self):
        from celluniverse_napari_app.diagnostics.algorithm_monitor import AlgorithmMonitor
        from celluniverse_napari_app.runtime.run_history import RunHistory

        run = self.run.resolve()
        seed = run.parent / 'Reviewed Pos4.csv'
        self.csv.rename(seed)
        (run / 'studio_session_input.json').write_text(json.dumps({
            'schema': 'cell_universe_assisted_v1', 'output_root': str(run),
            'dataset': 'Pos4', 'input_dir': str(run.parent / 'TIFF'),
            'start': 38, 'end': 149, 'reviewed_csv': str(seed)}))
        (run / 'session.json').write_text(json.dumps({'run_id': 'paused-test'}))
        (run / 'status.json').write_text(json.dumps({'state': 'paused', 'accepted_frame': 40}))
        (run / 'session.lock').touch()
        (run / 'accepted').mkdir()
        latest = run / 'accepted' / 'f0040.csv'
        latest.write_bytes(seed.read_bytes())
        (run / 'ledger.json').write_text(json.dumps({'accepted_csv': str(latest)}))
        settings = QtCore.QSettings(str(run.parent / 'history.ini'), QtCore.QSettings.IniFormat)
        model = RunHistory(settings, [run.parent])
        monitor = AlgorithmMonitor()
        self.addCleanup(monitor.deleteLater)
        self.addCleanup(monitor.close)
        monitor.show()
        monitor.assisted_controller.session_dir = run
        monitor.assisted_controller.status = {'state': 'paused'}
        monitor.assisted_panel.reviewed_csv.setText(str(seed))
        monitor.assisted_panel.correction_csv.setText(str(latest))
        monitor._assisted_csv = latest
        monitor._update_frame_slider([38, 39, 40])
        with patch('celluniverse_napari_app.runtime.run_history.RunHistory', return_value=model):
            monitor.history_button.click()
        history = monitor._history_dialog
        self.wait(history)
        self.assertEqual(history.files_table.currentItem().text(1), latest.name)
        def confirm():
            box = self.app.activeModalWidget()
            next(b for b in box.buttons() if box.buttonRole(b) == box.DestructiveRole).click()
        QtCore.QTimer.singleShot(0, confirm)
        with patch.object(QtWidgets.QMessageBox, 'warning') as warning:
            history.delete_button.click()
            self.wait(history)
            warning.assert_not_called()
        self.assertFalse(run.exists())
        self.assertTrue(seed.is_file())
        self.assertEqual(monitor.assisted_panel.reviewed_csv.text(), str(seed))
        self.assertFalse(monitor.assisted_panel.correction_csv.text())
        self.assertFalse(monitor.frame_slider.isEnabled())
        self.assertIsNone(monitor.assisted_controller.session_dir)
        self.assertEqual(monitor.assisted_controller.status['state'], 'idle')
        self.assertTrue(monitor.isVisible())
        self.assertEqual(history.runs_table.topLevelItemCount(), 0)
