from __future__ import annotations

import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.diagnostics.algorithm_monitor import AlgorithmMonitor
from celluniverse_napari_app.diagnostics.assisted_monitor_panel import AssistedRunPanel, RecordedLineageView
from celluniverse_napari_app.core.models import CellRecord


class AssistedMonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.monitor = AlgorithmMonitor()
        self.start_patch = patch.object(self.monitor.assisted_controller, "start")
        self.start_patch.start()
        self.notify_patch = patch.object(self.monitor.assisted_controller, "_notify")
        self.notify_patch.start()
        self.addCleanup(self.notify_patch.stop)
        self.addCleanup(self.start_patch.stop)
        self.resume_patch = patch.object(self.monitor.assisted_controller, "resume")
        self.resume_patch.start()
        self.addCleanup(self.resume_patch.stop)
        self.addCleanup(self.close)

    def close(self):
        self.monitor.assisted_controller._timer.stop()
        self.monitor.close(); self.monitor.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.directory.cleanup()

    def test_modes_and_start_payload_are_explicit(self):
        panel = self.monitor.assisted_panel
        results = []; panel.start_requested.connect(results.append)
        panel.input_dir.setText('/raw'); panel.dataset.setText('Pos3')
        panel.start_frame.setValue(91); panel.end_frame.setValue(95)
        panel._start()
        self.assertFalse(panel.monitor_switch.isChecked())
        self.assertEqual(results[0]['mode'], 'automatic')
        self.assertEqual((results[0]['start'], results[0]['end']), (91, 95))
        panel.monitor_switch.setChecked(True); panel._start()
        self.assertEqual(results[1]['mode'], 'assisted')

    def test_voxel_preview_uses_selected_tiff_and_shows_the_frozen_run_values(self):
        import numpy as np
        import tifffile
        from PyQt5.QtTest import QTest

        panel = self.monitor.assisted_panel
        for frame, z in ((1, 0.8), (2, 1.2)):
            tifffile.imwrite(self.root / f't{frame:03}.ome.tif', np.zeros((5, 8, 8), np.uint16),
                             photometric='minisblack', metadata=dict(
                                 axes='ZYX', PhysicalSizeX=0.2, PhysicalSizeY=0.2, PhysicalSizeZ=z))
        panel.input_dir.setText(str(self.root))
        panel.start_frame.setValue(2)
        deadline = QtCore.QDeadlineTimer(3000)
        while 'Reading' in panel.voxel_preview.text() and not deadline.hasExpired():
            QTest.qWait(10)
        self.assertIn('X 0.2  ·  Y 0.2  ·  Z 1.2 µm', panel.voxel_preview.text())
        self.monitor.assisted_controller.start.assert_not_called()
        panel.start_frame.setValue(1)
        panel.voxel_preview.show_recorded(dict(voxel_spacing_xyz=[0.4, 0.4, 2],
                                              voxel_calibration_source='manual'))
        self.assertFalse(panel.voxel_preview.timer.isActive())
        self.assertIn('Z 2 µm  (manual)', panel.voxel_preview.text())

    def test_manual_ratio_is_reviewed_in_monitor_and_clears_for_another_folder(self):
        import numpy as np
        import tifffile
        from PyQt5.QtTest import QTest
        panel = self.monitor.assisted_panel
        folder = self.root / 'unknown'
        folder.mkdir()
        tifffile.imwrite(folder / 't001.tif', np.ones((3,4,5), np.uint8), photometric='minisblack')
        panel.input_dir.setText(str(folder))
        panel.dataset.setText('Example')
        panel.start_frame.setValue(1)
        panel.end_frame.setValue(1)
        for value, expected in (('', 'Manual voxel ratio'), ('2:3:1', '1:1.5:0.5')):
            panel.manual_voxel_ratio.setText(value)
            deadline = QtCore.QDeadlineTimer(3000)
            while expected not in panel.voxel_preview.text() and not deadline.hasExpired():
                QTest.qWait(10)
            self.assertIn(expected, panel.voxel_preview.text())
        panel.start_button.click()
        self.assertEqual(self.monitor.assisted_controller.start.call_args.args[0]['manual_voxel_ratio'], '2:3:1')
        panel.input_dir.setText(str(self.root))
        self.assertEqual(panel.manual_voxel_ratio.text(), '')

    def test_output_folder_is_independent_for_each_run_and_defaults_can_change(self):
        from celluniverse_napari_app.runtime.assisted_run_controller import default_output_root
        settings_file = str(self.root / 'prefs.ini')
        panel = self.monitor.assisted_panel
        panel.settings = QtCore.QSettings(settings_file, QtCore.QSettings.IniFormat)
        default = self.root / "default results"
        panel.output_root.setText(str(default))
        panel.default_output_button.click()
        self.assertEqual(default_output_root(QtCore.QSettings(settings_file, QtCore.QSettings.IniFormat)), str(default))
        one_off = self.root / 'Pos4 review 🧪'
        panel.output_root.setText(str(one_off))
        panel.dataset.setText('Pos4')
        panel.input_dir.setText(str(self.root))
        result = []
        panel.start_requested.connect(result.append)
        panel._start()
        panel._start()
        first, second = (Path(config['output_root']) for config in result)
        self.assertEqual(first.parent, one_off)
        self.assertEqual(second.parent, one_off)
        self.assertNotEqual(first, second)
        self.assertIn('Pos4', first.name)
        panel.set_status(dict(state='preparing', session_dir=str(first)))
        self.assertEqual(panel.next_output_folder(), str(default))
        self.assertTrue(panel.default_output_button.isEnabled())
        replacement = self.root / 'another default'
        panel.output_root.setText(str(replacement))
        panel.default_output_button.click()
        self.assertEqual(default_output_root(QtCore.QSettings(settings_file, QtCore.QSettings.IniFormat)), str(replacement))
        self.assertEqual(panel.next_output_folder(), str(replacement))

    def test_worker_alert_stays_modeless_and_one_ok_dismisses_it(self):
        self.monitor._show_alert({'message': 'Worker exited'})
        dialog = self.monitor._alert_box
        self.monitor._show_alert({'message': 'Saved frame 60'})
        self.assertIs(dialog, self.monitor._alert_box)
        self.assertTrue(dialog.isVisible())
        self.assertFalse(dialog.isModal())
        self.assertIsNone(self.app.activeModalWidget())
        button = dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.Ok)
        button.click()
        self.assertFalse(dialog.isVisible())

    def test_setup_pickers_open_their_displayed_paths_despite_another_dataset_in_history(self):
        from celluniverse_napari_app.runtime import file_dialog_history
        panel = self.monitor.assisted_panel
        files = {'engine_yaml': 'presets/main.yaml', 'reviewed_csv': 'Pos4 GT/start.csv',
                 'delivery_csv': 'exports/final.csv', 'correction_csv': 'edits/revision.csv'}
        fields = {getattr(panel, key): self.root / value for key, value in files.items()}
        for field, path in fields.items():
            path.parent.mkdir()
            if field is not panel.delivery_csv:
                path.touch()
        folders = {panel.input_dir: self.root / 'Pos4 images', panel.output_root: self.root / 'runs'}
        for path in folders.values():
            path.mkdir()
        wrong = self.root / 'Pos0'
        wrong.mkdir()
        settings = QtCore.QSettings(str(self.root / 'history.ini'), QtCore.QSettings.IniFormat)
        for field, path in {**fields, **folders}.items():
            field.setText(str(path))
            button = panel._path_buttons[field]
            category = 'monitor_' + button.accessibleName().removeprefix('Choose ')
            settings.setValue(file_dialog_history._settings_key(category), str(wrong))
            locations = []
            def inspect(dialog):
                locations.append((Path(dialog.directory().absolutePath()), dialog.selectedFiles()))
                return QtWidgets.QDialog.Rejected
            with self.subTest(path=path), patch.object(QtCore, 'QSettings', return_value=settings), \
                    patch.object(QtWidgets.QFileDialog, 'exec_', inspect):
                button.click()
                self.assertEqual(locations[0][0].resolve(), (path.parent if field in fields else path).resolve())
                if field in fields:
                    self.assertEqual(Path(locations[0][1][0]).resolve(), path.resolve())

    def test_attached_run_uses_its_actual_folder_and_manifest_while_running_and_paused(self):
        import json
        panel = self.monitor.assisted_panel
        opened = (self.root / 'copied run').resolve()
        opened.mkdir()
        original = self.root / 'old run location'
        seed = self.root / 'Pos4 seed.csv'
        preset = self.root / 'main.yaml'
        tiffs = self.root / 'Pos4 TIFF'
        seed.touch()
        preset.touch()
        tiffs.mkdir()
        config = dict(schema='cell_universe_assisted_v1', dataset='Pos4', start=55, end=149,
                      output_root=str(original), input_dir=str(tiffs), engine_yaml=str(preset),
                      reviewed_csv=str(seed), delivery_csv=str(original / 'Final cell annotations.csv'))
        (opened / 'Run setup.json').write_text(json.dumps(config))
        controller = self.monitor.assisted_controller
        panel.engine_yaml.setText('previous.yaml')
        with patch.object(controller, 'load_run', side_effect=lambda path: setattr(controller, 'session_dir', path)):
            self.monitor._open_saved_run(opened)
        self.assertEqual((panel.dataset.text(), panel.start_frame.value(), panel.end_frame.value()), ('Pos4',55,149))
        self.assertEqual(panel.current_output.text(), str(opened))
        self.assertNotEqual(panel.output_root.text(), str(opened))
        final = opened / 'Final cell annotations.csv'
        self.assertEqual(panel.delivery_csv.placeholderText(), str(final))
        for state in ('running', 'paused', 'completed'):
            panel.set_status(dict(state=state, session_dir=str(opened)))
            with patch('celluniverse_napari_app.diagnostics.run_history_dialog._open_path') as reveal:
                panel._path_buttons[panel.current_output].click()
                reveal.assert_called_once_with(opened, reveal=False)
                if state != 'completed':
                    for field, expected in ((panel.reviewed_csv, seed), (panel.engine_yaml, preset),
                                            (panel.input_dir, tiffs), (panel.delivery_csv, opened)):
                        button = panel._path_buttons[field]
                        self.assertTrue(button.isEnabled())
                        self.assertTrue(field.isReadOnly())
                        button.click()
                        reveal.assert_called_with(expected, reveal=field is not panel.input_dir)
        with patch('celluniverse_napari_app.diagnostics.assisted_monitor_panel.choose_directory', return_value='') as choose:
            panel.attach_button.click()
            self.assertEqual(choose.call_args.args[3], str(opened))
            self.assertTrue(choose.call_args.kwargs['prefer_current'])
        panel.set_status({'state': 'idle'})
        self.assertFalse(panel.current_output.text())
        self.assertFalse(panel._path_buttons[panel.current_output].isEnabled())

    def test_csv_drop_on_nested_sync_child_waits_for_run_and_uses_edited_settings(self):
        import json
        import numpy as np
        import tifffile
        from celluniverse_napari_app.runtime.assisted_run_controller import default_engine_yaml
        from celluniverse_napari_app.tracking.lineage_selection import inspect_csv_selection
        previous = (self.root / 'previous').resolve()
        previous.mkdir()
        (previous / 'Run setup.json').write_text(json.dumps({'schema': 'cell_universe_assisted_v1'}))
        checkpoint = previous / 'Accepted cell CSVs' / 'cells through frame 30.csv'
        checkpoint.parent.mkdir()
        checkpoint.write_text('file,x,y,z\nt030.tif,1,2,3\n')
        images = (self.root / 'Pos0').resolve()
        images.mkdir()
        for frame in (30, 31, 32):
            tifffile.imwrite(images / f't{frame:03}.tif', np.zeros((2, 3, 4), np.uint8), photometric='minisblack')
        tifffile.imwrite(images / 't033.tif', np.zeros((3, 4), np.uint8), photometric='minisblack')
        source = (self.root / 'seed.csv').resolve()
        source.write_text('file,x,y,z,reviewSourceCsv,datasetName,datasetTiffFolder\n'
                          f't030.tif,1,2,4,{checkpoint},Pos0,{images}\n')
        selection = inspect_csv_selection([source], for_generation=False)
        self.monitor.assisted_panel.engine_yaml.setText('/previous-workflow.yaml')
        self.monitor.assisted_controller.session_dir = previous
        self.monitor._assisted_status_changed(dict(state='paused', session_dir=str(previous), accepted_frame=57))
        self.monitor.live_views.open_sync()
        region = self.monitor.live_views._detail_slot
        child = QtWidgets.QWidget(region); child.setAcceptDrops(True)
        mime = QtCore.QMimeData(); mime.setUrls([QtCore.QUrl.fromLocalFile(str(source))])
        with patch.object(self.monitor, '_queue_assisted_preview') as preview, \
             patch.object(self.monitor, '_show_alert') as alert:
            enter = QtGui.QDragEnterEvent(QtCore.QPoint(1,1), QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
            self.app.sendEvent(child, enter)
            self.assertTrue(enter.isAccepted())
            drop = QtGui.QDropEvent(QtCore.QPointF(1,1), QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
            self.app.sendEvent(child, drop)
            self.assertTrue(self.monitor._csv_import_progress.isVisible())
            timer = QtCore.QElapsedTimer(); timer.start()
            while self.monitor._continuation_task is not None and timer.elapsed() < 5000:
                self.app.processEvents(); QtCore.QThread.msleep(5)
            self.assertIsNone(self.monitor._continuation_task)
            self.monitor.assisted_controller.start.assert_not_called()
            preview.assert_not_called()
            alert.assert_not_called()
            self.assertTrue(self.monitor.assisted_panel.start_button.isEnabled())
            self.assertIn('t033.tif', self.monitor.monitor_status.text())
            self.monitor.runtime_details._flush()
            self.assertIn('t033.tif', self.monitor.log.toPlainText())
            self.assertIn('click Run', self.monitor.monitor_status.text())
            self.assertFalse(self.monitor.live_views.sync_is_open())
            self.assertIsNone(self.monitor.assisted_controller.session_dir)
            self.assertEqual(self.monitor.assisted_panel.engine_yaml.text(), default_engine_yaml())
            self.assertEqual(self.monitor.assisted_panel.input_dir.text(), str(images))
            self.assertEqual(self.monitor.assisted_panel.end_frame.value(), 32)
            self.monitor.assisted_panel.end_frame.setValue(31)
            self.monitor.assisted_panel.engine_yaml.setText('/selected-workflow.yaml')
            self.monitor.assisted_panel.start_button.click()
            self.monitor.assisted_controller.start.assert_called_once()
            sent = self.monitor.assisted_controller.start.call_args.args[0]
            self.assertEqual((sent['start'], sent['end']), (30, 31))
            self.assertEqual(sent['engine_yaml'], '/selected-workflow.yaml')
            self.assertEqual(sent['reviewed_csv_sha256'], selection.source_hashes[source])
            self.assertEqual(sent['studio_start_origin'], dict(kind='manual_correction', parent_run=str(previous)))
            preview.assert_called_once_with(str(source), 30)
            self.assertEqual(self.monitor.assisted_panel.dataset.text(), 'Pos0')
            self.assertEqual(self.monitor.windowTitle(), 'Pos0')

    def test_drop_position_folder_configures_named_monitor_without_starting(self):
        import numpy as np
        import tifffile
        from celluniverse_napari_app.runtime.assisted_run_controller import default_engine_yaml
        position = (self.root / 'Pos4').resolve()
        images = position / 'SPIMA'
        images.mkdir(parents=True)
        for frame in (1, 2):
            tifffile.imwrite(images / f'SPIMA_t{frame:03}.tif', np.zeros((2, 3, 4), np.uint8), photometric='minisblack')
        tifffile.imwrite(images / 'SPIMA_t003.tif', np.zeros((3, 4), np.uint8), photometric='minisblack')
        child = self.monitor.assisted_panel.dataset
        panel = self.monitor.assisted_panel
        panel.engine_yaml.setText(str(self.root / 'old-preset.yaml'))
        panel.reviewed_csv.setText(str(self.root / 'old-seed.csv'))
        previous = self.root / 'old-session'
        self.monitor.assisted_controller.session_dir = previous
        paused = dict(state='paused', session_dir=str(previous), accepted_frame=57,
                      input_dir=str(self.root / 'old-images'))
        self.monitor._assisted_status_changed(paused)
        child.setAcceptDrops(True)
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(position))])
        enter = QtGui.QDragEnterEvent(QtCore.QPoint(1, 1), QtCore.Qt.CopyAction, mime,
                                      QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
        drop = QtGui.QDropEvent(QtCore.QPointF(1, 1), QtCore.Qt.CopyAction, mime,
                                QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
        self.app.sendEvent(child, enter)
        self.app.sendEvent(child, drop)
        self.assertTrue(enter.isAccepted() and drop.isAccepted())
        self.monitor._assisted_status_changed(paused)
        self.assertFalse(panel.start_button.isEnabled())
        self.assertIsNotNone(self.monitor._csv_import_progress)
        timer = QtCore.QElapsedTimer()
        timer.start()
        while self.monitor._continuation_task is not None and timer.elapsed() < 5000:
            self.app.processEvents()
            QtCore.QThread.msleep(5)
        self.assertEqual(self.monitor.windowTitle(), 'Pos4', self.monitor.monitor_status.text())
        self.assertIsNone(self.monitor.assisted_controller.session_dir)
        self.assertEqual((panel.dataset.text(), panel.input_dir.text()), ('Pos4', str(images)))
        self.assertEqual((panel.start_frame.value(), panel.end_frame.value()), (1, 2))
        self.assertIn('SPIMA_t003.tif', self.monitor.monitor_status.text())
        self.assertFalse(panel.reviewed_csv.text())
        self.assertEqual(panel.engine_yaml.text(), default_engine_yaml())
        self.monitor.assisted_controller.start.assert_not_called()
        panel.start_button.click()
        self.monitor.assisted_controller.start.assert_called_once()
        submitted = self.monitor.assisted_controller.start.call_args.args[0]
        self.assertEqual(submitted['engine_yaml'], default_engine_yaml())
        self.assertEqual(submitted['input_dir'], str(images))
        self.assertNotIn('reviewed_csv', submitted)

    def test_manual_tiff_folder_sets_range_and_keeps_reviewed_choices(self):
        import numpy as np
        import tifffile
        panel = self.monitor.assisted_panel
        sequence = (self.root / 'UCLA').resolve()
        sequence.mkdir()
        for frame in (7, 8, 9):
            tifffile.imwrite(sequence / f't{frame:03}.tif', np.zeros((2, 3, 4), np.uint8), photometric='minisblack')
        preset = self.root / 'custom.yaml'
        preset.touch()
        panel.engine_yaml.setText(str(preset))
        seed = self.root / '7~8✅review.csv'
        seed.write_text('file,x,y,z\nt007.tif,2,3,4\nt008.tif,2,3,4\n')
        panel.reviewed_csv.setText(str(seed))
        final = self.root / 'result.csv'
        panel.delivery_csv.setText(str(final))
        with patch('celluniverse_napari_app.diagnostics.assisted_monitor_panel.choose_directory', return_value=str(sequence)):
            panel._path_buttons[panel.input_dir].click()
        deadline = QtCore.QElapsedTimer(); deadline.start()
        while self.monitor._continuation_task is not None and deadline.elapsed() < 5000:
            self.app.processEvents()
            QtCore.QThread.msleep(5)
        self.assertEqual(panel.dataset.text(), 'UCLA')
        self.assertEqual(panel.input_dir.text(), str(sequence))
        self.assertEqual((panel.start_frame.value(), panel.end_frame.value()), (7, 9))
        self.assertEqual(panel.reviewed_csv.text(), str(seed))
        self.assertEqual(panel.engine_yaml.text(), str(preset))
        self.assertEqual(panel.delivery_csv.text(), str(final))
        opened = []
        self.monitor.initializer_frame_requested.connect(lambda path, frame: opened.append((path, frame)))
        panel.annotate_start_button.click()
        self.assertEqual(opened, [(str(sequence), 7)])
        panel.end_frame.setValue(8)
        with patch.object(self.monitor, '_queue_assisted_preview') as preview:
            self.monitor._preview_start_csv()
            preview.assert_called_once_with(str(seed), 7)
        self.monitor.assisted_controller.start.assert_not_called()
        panel.start_button.click()
        config = self.monitor.assisted_controller.start.call_args.args[0]
        self.assertEqual((config['start'], config['end']), (7, 8))
        self.assertEqual(config['reviewed_csv'], str(seed))
        self.assertEqual(config['engine_yaml'], str(preset))

    def test_start_previews_csv_even_before_engine_result(self):
        config = dict(reviewed_csv='/seed.csv', input_dir='/images', start=30)
        events = []
        with patch.object(self.monitor, '_queue_assisted_preview', side_effect=lambda *a: events.append('preview')), \
             patch.object(self.monitor.assisted_controller, 'start', side_effect=lambda *a: events.append('start')):
            self.monitor._start_assisted(config)
        self.assertEqual(events, ['preview', 'start'])

    def test_csv_popup_tracks_preview_stages_without_blocking_pause(self):
        self.monitor.show()
        self.app.processEvents()
        with patch.object(QtCore.QThreadPool.globalInstance(), 'start'):
            self.monitor._drop_continuation(str(self.root / 'seed.csv'))
        popup = self.monitor._csv_import_progress
        self.assertTrue(popup.isWindow() and popup.isVisible())
        self.assertFalse(popup.isModal())
        self.assertIsNone(self.app.activeModalWidget())
        self.assertIn('seed.csv', popup.labelText())
        self.assertIn('Elapsed 0:00', popup.labelText())
        self.assertLess((popup.frameGeometry().center() - self.monitor.frameGeometry().center()).manhattanLength(), 50)
        self.monitor._continuation_task.signals.progress.emit('Matching 30 saved frames…')
        self.assertIn('30 saved frames', popup.labelText())
        self.monitor._finish_continuation_lookup()
        popup.preview_requested = True
        self.monitor._preview_loading('Building lineage tree…')
        self.assertIn('Building lineage tree', popup.labelText())
        self.assertFalse(any(bar.accessibleName() == "Loading" for bar in
                             self.monitor.panel_bar.parentWidget().findChildren(QtWidgets.QProgressBar)))
        self.monitor._assisted_status_changed({'status': 'pause_requested'})
        self.assertIsNone(self.monitor._csv_import_progress)
        self.assertFalse(popup.isVisible())

    def test_csv_popup_follows_fullscreen_and_survives_its_close(self):
        self.monitor.show()
        self.monitor.live_views.open_sync()
        detail = self.monitor.live_views._window
        self.app.processEvents()
        with patch.object(QtCore.QThreadPool.globalInstance(), 'start'):
            self.monitor._drop_continuation(str(self.root / 'seed.csv'))
        popup = self.monitor._csv_import_progress
        self.assertEqual(popup.windowHandle().transientParent(), detail.windowHandle())
        self.assertIs(self.monitor._csv_dialog_owner(), detail)
        self.monitor.live_views.close_sync()
        self.app.processEvents()
        self.assertIs(self.monitor._csv_dialog_owner(), self.monitor.window())
        self.assertTrue(popup.isVisible())
        self.assertEqual(popup.windowHandle().transientParent(), self.monitor.windowHandle())

    def test_hidden_csv_popup_stays_hidden_until_preview_finishes(self):
        self.monitor.show()
        self.app.processEvents()
        with patch.object(QtCore.QThreadPool.globalInstance(), 'start'):
            self.monitor._drop_continuation(str(self.root / 'seed.csv'))
        popup = self.monitor._csv_import_progress
        popup.findChild(QtWidgets.QPushButton).click()
        self.assertTrue(popup.dismissed)
        self.monitor._finish_continuation_lookup()
        popup.preview_requested = True
        self.monitor._preview_loading('Opening the first frame…')
        self.monitor.hide()
        self.monitor.show()
        self.assertFalse(popup.isVisible())
        self.monitor._live_views_loaded(1)
        self.assertIsNone(self.monitor._csv_import_progress)

    def test_drop_during_run_does_not_replace_inputs(self):
        with patch.object(self.monitor, 'is_algorithm_busy', return_value=True), \
             patch.object(self.monitor, '_show_alert') as alert:
            self.monitor._drop_continuation('/seed.csv')
        alert.assert_called_once(); self.monitor.assisted_controller.start.assert_not_called()

    def test_unsaved_review_guard_cancels_csv_drop(self):
        with patch.object(self.monitor.live_views, 'prepare_for_snapshot_change', return_value=False):
            self.monitor._drop_continuation('/seed.csv')
        self.assertIsNone(self.monitor._continuation_task)
        self.monitor.assisted_controller.start.assert_not_called()

    def test_missing_dataset_never_starts_and_can_retry(self):
        panel = self.monitor.assisted_panel; calls = []
        panel.start_requested.connect(calls.append)
        panel.engine_yaml.setText('/engine.yaml'); panel.input_dir.setText('/Pos0')
        panel.output_root.setText(str(self.root)); panel.dataset.clear()
        with patch.object(QtWidgets.QMessageBox, 'warning') as warning:
            panel._start()
        self.assertEqual(calls, [])
        self.assertIn('Dataset name', warning.call_args.args[2])
        panel.dataset.setText('Pos0'); panel._start()
        self.assertEqual(calls[0]['dataset'], 'Pos0')

    def test_invalid_range_never_starts(self):
        panel = self.monitor.assisted_panel; calls = []
        panel.start_requested.connect(calls.append)
        panel.start_frame.setValue(90); panel.end_frame.setValue(2)
        with patch.object(QtWidgets.QMessageBox, 'warning') as warning: panel._start()
        self.assertEqual(calls, []); warning.assert_called_once()

    def test_request_locks_start_and_waits_for_saved_correction(self):
        self.monitor._assisted_review_required({'request_id':'one', 'frame':8, 'session_dir':str(self.root), 'issues':[{'reason':'near_tie', 'message':'Two identities compete', 'cell_ids':['A']}], 'draft_csv':'/missing'})
        panel = self.monitor.assisted_panel
        self.assertFalse(panel.start_button.isEnabled())
        self.assertTrue(panel.edit_button.isEnabled())
        self.assertEqual(self.monitor._suspect_ids, {'A'})
        self.assertIn('Two identities compete', panel.issues.item(0).text())
        self.assertEqual(panel.correction_csv.text(), '')

    def test_saving_never_resumes_and_stale_editor_is_rejected(self):
        self.monitor._review_request = {'request_id':'new','session_dir':str(self.root),'frame':8}
        saved = self.root / 'saved.csv'; saved.write_text('file,name,x,y,z\n')
        with patch.object(self.monitor.assisted_controller, 'resume') as resume, patch.object(QtWidgets.QMessageBox,'warning') as warning:
            self.monitor.set_review_csv(saved, request_id='old', session_dir=str(self.root))
            warning.assert_called_once(); self.assertEqual(self.monitor.assisted_panel.correction_csv.text(),'')
            self.monitor.set_review_csv(saved, request_id='new', session_dir=str(self.root))
            resume.assert_not_called()
        self.assertEqual(self.monitor.assisted_panel.correction_csv.text(), str(saved))

    def test_controller_state_aliases_preserve_review(self):
        self.monitor._review_request = {'request_id':'new'}
        self.monitor._suspect_ids = {'A'}
        self.monitor._assisted_status_changed({'state':'needs_review','frame':8})
        self.assertIsNotNone(self.monitor._review_request)
        self.assertEqual(self.monitor._suspect_ids, {'A'})
        self.monitor._assisted_status_changed({'state':'completed', 'end':8})
        self.assertEqual(self.monitor.assisted_panel.state_label.text(),'Complete - CSV ready')
        self.assertEqual(self.monitor.assisted_panel.progress.value(),8)

    def test_hidden_review_does_not_create_viewer(self):
        saved = self.root / 'saved.csv'; saved.write_text('file,name,x,y,z\n')
        with patch.object(self.monitor, '_ensure_viewer') as viewer:
            self.monitor._queue_assisted_preview(str(saved),8)
            self.app.processEvents()
            viewer.assert_not_called()
        self.assertEqual(self.monitor._pending_preview,(str(saved),8))

    def test_detached_sync_receives_updates_while_monitor_page_is_hidden(self):
        saved = self.root / 'accepted.csv'
        saved.write_text('file,name,x,y,z\n')
        self.assertFalse(self.monitor.isVisible())
        with patch.object(self.monitor.live_views, 'sync_is_open', return_value=True), \
             patch.object(self.monitor.live_views, 'set_snapshot') as snapshot:
            self.monitor._queue_assisted_preview(str(saved), 8)
            self.app.processEvents()
            snapshot.assert_called_once_with(str(saved), str(self.monitor._real_dir()), 8, None)
        self.assertIsNone(self.monitor._pending_preview)

    def test_calibrated_csv_uses_raw_slice_center_and_red_suspect(self):
        (self.root / 't008.tif').touch()
        source = self.root / 'cells.csv'
        fields = ['file','name','nodeId','parentId','manualLineageLinked','lineageRoot','x','y','z','displayZ','aRadius','bRadius','cRadius','displayCRadius','voxel_size_x','voxel_size_y','voxel_size_z','theta_x','theta_y','theta_z']
        with source.open('w',newline='') as handle:
            writer = csv.DictWriter(handle,fieldnames=fields); writer.writeheader()
            writer.writerow(dict(file='t008.tif',name='A',nodeId='identityA',manualLineageLinked='1',lineageRoot='identityA',x=11,y=12,z=16,displayZ=4,aRadius=5,bRadius=4,cRadius=8,displayCRadius=2,voxel_size_x=1,voxel_size_y=1,voxel_size_z=4,theta_x=0,theta_y=0,theta_z=0))
        self.monitor._assisted_csv = source
        self.monitor.assisted_panel.input_dir.setText(str(self.root))
        self.monitor.z_scale_spin.setValue(4)
        self.monitor._suspect_ids = {'identityA'}
        data = self.monitor._assisted_visual_data(8)
        self.assertEqual(data.cells_count,1)
        self.assertEqual(data.pred_centers[0].tolist(),[4,12,11])
        self.assertEqual(data.pred_center_colors[0].tolist(),[1,.12,.25,1])
        self.assertEqual(self.monitor._overlay_layer_scale(),(4,1,1))
        self.assertTrue(data.pred_rings)

    def test_lineage_draws_only_recorded_links_and_clicks_exact_frame(self):
        cell = lambda name,parent: CellRecord('t001.tif',name,1,2,3,4,4,4,0,0,0,{'nodeId':name,'parentId':parent})
        graph = RecordedLineageView(self.monitor)
        graph.set_frames({1:[cell('mother','')],2:[cell('daughter','mother')]},{'daughter'},2)
        self.assertIn('2 identities', graph.caption.text())
        dots = [i for i in graph.scene.items() if hasattr(i,'frame')]
        self.assertEqual(sorted(i.frame for i in dots),[1,2])
        self.assertEqual(next(i for i in dots if i.frame==2).brush().color().name(),'#ff405b')

    def test_panel_raw_state_replaces_stale_review_and_error_aliases(self):
        panel = self.monitor.assisted_panel
        panel.set_request({'frame':8,'request_id':'one','session_dir':str(self.root),'issues':[]})
        panel.set_status({'state':'running','frame':9})
        self.assertEqual(panel._state,'running')
        self.assertTrue(panel.pause_button.isEnabled())
        self.assertTrue(panel.review_group.isHidden())
        panel.set_status({'state':'error','error':'old failure'})
        panel.set_status({'state':'running','stage':'tracking','frame':9})
        self.assertNotIn('old failure',panel.stage_label.text())
        panel.set_status({'state':'completed','end':9})
        self.assertEqual(panel._state,'complete')
        self.assertEqual(panel.progress.value(),9)

    def test_refreshing_review_issues_does_not_open_or_raise_sync(self):
        panel = self.monitor.assisted_panel
        issue = {'cell_ids': ['A'], 'reason': 'near tie'}
        request = {'frame': 8, 'request_id': 'one', 'session_dir': str(self.root), 'issues': [issue]}
        self.monitor._assisted_csv = self.root / 'accepted.csv'
        with patch.object(self.monitor.live_views, 'focus_issue') as focus:
            panel.set_request(request)
            panel.set_request(dict(request, frame=9))
            focus.assert_not_called()
            self.assertFalse(self.monitor.live_views.sync_is_open())
            panel.issues.itemClicked.emit(panel.issues.item(0))
            focus.assert_called_once_with(issue)

    def test_background_preview_stat_retries_missing_csv_and_detects_replacement(self):
        import json
        import threading
        from PyQt5 import QtTest
        from celluniverse_napari_app.core.io import CellSequenceReader

        controller = self.monitor.assisted_controller
        controller.session_dir = self.root
        source = self.root / 'accepted.csv'
        (self.root / 'status.json').write_text(json.dumps(dict(
            state='running', frame=3, accepted_frame=2, accepted_csv=str(source))))
        started, release = threading.Event(), threading.Event()
        main = threading.get_ident()
        checks = []
        signature = CellSequenceReader.signature
        def disk_signature(path):
            checks.append(threading.get_ident())
            started.set()
            release.wait(2)
            return signature(path)

        def finish_poll():
            clock = QtCore.QElapsedTimer()
            clock.start()
            while controller._poll_task is not None and clock.elapsed() < 3000:
                QtTest.QTest.qWait(2)
            self.assertIsNone(controller._poll_task)

        with patch.object(CellSequenceReader, 'signature', side_effect=disk_signature):
            try:
                controller.poll()
                self.assertTrue(started.wait(1))
                self.monitor._assisted_status_changed(dict(
                    state='pause_requested', frame=3, accepted_frame=2, accepted_csv=str(source)))
                ui_turns = []
                QtCore.QTimer.singleShot(0, lambda: ui_turns.append(True))
                QtTest.QTest.qWait(10)
                self.assertEqual(ui_turns, [True])
            finally:
                release.set()
            finish_poll()
            self.assertIsNone(self.monitor._pending_preview)
            source.write_text('new')
            controller.poll(); finish_poll()
            self.assertEqual(self.monitor._pending_preview, (str(source), 2))
            old_key = self.monitor._preview_key
            controller.poll(); finish_poll()
            self.assertEqual(self.monitor._preview_key, old_key)
            replacement = self.root / 'updated.csv'
            replacement.write_text('two')
            replacement.replace(source)
            controller.poll(); finish_poll()
            self.assertNotEqual(self.monitor._preview_key, old_key)
        self.assertEqual(len(checks), 4)
        self.assertNotIn(main, checks)

    def test_current_computation_displays_accepted_geometry_not_old_draft(self):
        with patch.object(self.monitor, '_queue_assisted_preview') as preview:
            self.monitor._assisted_status_changed({'state':'running', 'frame':9, 'accepted_frame':8, 'accepted_csv':'/corrected.csv', 'preview_csv':'/old_draft.csv', 'checked_preview':('/corrected.csv', (1,2,3,4))})
            preview.assert_called_once_with('/corrected.csv',8,stamp=(1,2,3,4))

    def test_saved_ready_session_offers_resume(self):
        panel = self.monitor.assisted_panel
        panel.set_status({'status':'ready','frame':8})
        self.assertTrue(panel.start_button.isEnabled())
        self.assertTrue(panel.resume_button.isEnabled())
        results=[]; panel.resume_requested.connect(results.append); panel._resume()
        self.assertEqual(results,[''])

    def test_saved_and_watched_runs_use_their_own_dataset_names(self):
        import json
        config = {'schema': 'cell_universe_assisted_v1', 'input_dir': str(self.root)}
        saved = (self.root / 'saved').resolve()
        saved.mkdir()
        (saved / 'session.json').write_text(json.dumps({'config': dict(config, dataset='Pos3')}))
        (saved / 'studio_engine_binding.json').write_text('{}')
        controller = self.monitor.assisted_controller
        with patch.object(controller, 'load_run', side_effect=lambda path: setattr(controller, 'session_dir', path)):
            self.monitor._open_saved_run(saved)
        self.assertEqual(self.monitor.windowTitle(), 'Pos3')

        watched = self.root / 'watched'
        watched.mkdir()
        (watched / 'Run setup.json').write_text(json.dumps(dict(config, dataset='Pos4')))
        self.monitor.output_dir.setText(str(watched))
        with patch.object(self.monitor, '_store_settings'):
            self.assertTrue(self.monitor._open_watch())
        self.assertEqual(self.monitor.windowTitle(), 'Pos4')
        self.monitor.stop_monitoring()
        self.assertEqual(self.monitor.windowTitle(), 'Pos3')

    def test_closing_watch_restores_completed_csv_not_stale_request(self):
        self.monitor.assisted_controller.request = {'request_id':'old','frame':8}
        self.monitor.assisted_panel.set_status({'state':'completed','end':10,'accepted_frame':10,'accepted_csv':'/accepted.csv','checked_preview':('/accepted.csv',(1,2,3,4))})
        self.monitor.output_dir.setText(str(self.root))
        with patch.object(self.monitor, '_store_settings'):
            self.assertTrue(self.monitor._open_watch())
        with patch.object(self.monitor, '_queue_assisted_preview') as preview, patch.object(self.monitor, '_assisted_review_required') as review:
            self.monitor.stop_monitoring()
            preview.assert_called_once_with('/accepted.csv',10,stamp=(1,2,3,4))
            review.assert_not_called()

    def test_closing_watch_restores_actual_pending_review(self):
        request={'request_id':'current','frame':8}
        self.monitor.assisted_controller.request=request
        self.monitor.assisted_panel.set_status({'state':'needs_review','frame':8})
        self.monitor.output_dir.setText(str(self.root))
        with patch.object(self.monitor, '_store_settings'):
            self.assertTrue(self.monitor._open_watch())
        with patch.object(self.monitor, '_assisted_review_required') as review:
            self.monitor.stop_monitoring()
            review.assert_called_once_with(request)

    def test_disappeared_identity_remains_available_for_last_position_marker(self):
        self.monitor._assisted_review_required({'request_id':'one','frame':8,'session_dir':str(self.root),'issues':[{'reason':'identity_disappeared','cell_ids':[],'previous_cell_ids':['missingA']}], 'draft_csv':'/missing'})
        self.assertIn('missingA', self.monitor._suspect_ids)
        self.assertIn('Previous identities: missingA', self.monitor.assisted_panel.issues.item(0).text())

    def test_paused_prefix_stages_trusted_anchor_without_resuming_old_worker(self):
        import json
        panel = self.monitor.assisted_panel
        (self.root / "session.json").write_text(json.dumps({"config": {"engine_yaml": "/engine.yaml", "end": 149}}))
        state = dict(state="paused", accepted_csv="/accepted/f0064.csv", accepted_frame=64, frame=64,
                     dataset="Pos4", input_dir=str(self.root), session_dir=str(self.root))
        with patch.object(self.monitor, "_queue_assisted_preview") as preview:
            self.monitor._assisted_status_changed(state)
            self.assertTrue(panel.edit_button.isEnabled())
            self.assertTrue(self.monitor._review_request["manual_pause"])
            saved = self.root / "1~55✅Pos4_12062026.1930.csv"
            saved.write_text("prefix")
            self.monitor.live_views.reviewed_prefix_saved.emit(str(saved), 55, "digest", str(self.root))
            self.monitor._assisted_status_changed(state)
            self.assertTrue(panel.start_button.isEnabled())
            self.assertEqual(panel.reviewed_csv.text(), str(saved))
            self.assertEqual(panel.start_frame.value(), 55)
            self.monitor.assisted_controller.start.assert_not_called()
            panel.resume_button.click()
            self.monitor.assisted_controller.resume.assert_not_called()
            config = self.monitor.assisted_controller.start.call_args.args[0]
            self.assertEqual((config["start"], config["end"], config["reviewed_csv_sha256"]), (55, 149, "digest"))

    def test_dirty_pause_save_rebuilds_run_from_new_revision_even_after_prior_save(self):
        import json
        m, controller = self.monitor, self.monitor.assisted_controller
        panel, views = m.assisted_panel, m.live_views
        state = dict(state="paused", accepted_csv="/accepted/f57.csv", accepted_frame=57,
                     session_dir=str(self.root), dataset="Pos4", input_dir=str(self.root))
        (self.root / "session.json").write_text(json.dumps({"config": {"engine_yaml": "/preset.yaml", "end": 149}}))
        for revision in range(2):
            m._assisted_status_changed(state)
            views._request = dict(m._review_request)
            saved = self.root / f"1~57✅Pos4_revision{revision}.csv"
            def save(*, cutoff):
                self.assertEqual(cutoff, 57)
                saved.write_text(str(revision))
                views.reviewed_prefix_saved.emit(str(saved), cutoff, str(revision), str(self.root))
                dirty.return_value = False
                return True
            with patch.object(views, 'has_unsaved_review', return_value=True) as dirty, \
                    patch.object(views, '_choose_snapshot_action', return_value='save') as choose, \
                    patch.object(views, 'save_correction', side_effect=save):
                panel.start_button.click()
            choose.assert_called_once_with(resume_frame=57)
            controller.resume.assert_not_called()
            controller.start.assert_called_once()
            config = controller.start.call_args.args[0]
            self.assertEqual((config['reviewed_csv'], config['reviewed_csv_sha256'], config['start']),
                             (str(saved), str(revision), 57))
            self.assertEqual(config['studio_start_origin']['parent_run'], str(self.root))
            controller.start.reset_mock()

    def test_dirty_pause_cancel_failed_save_and_discard(self):
        m, controller = self.monitor, self.monitor.assisted_controller
        panel, views = m.assisted_panel, m.live_views
        m._assisted_status_changed(dict(state='paused', accepted_csv='/accepted/f57.csv', accepted_frame=57,
                                       session_dir=str(self.root), dataset='Pos4'))
        views._request = dict(m._review_request)
        with patch.object(views, 'has_unsaved_review', return_value=True) as dirty, \
                patch.object(views, '_choose_snapshot_action', side_effect=['cancel', 'save', 'discard']), \
                patch.object(views, 'save_correction', return_value=False) as save, \
                patch.object(views, 'discard_correction', side_effect=lambda: setattr(dirty, 'return_value', False) or True) as discard:
            panel.start_button.click()
            panel.start_button.click()
            save.assert_called_once_with(cutoff=57)
            discard.assert_not_called()
            controller.start.assert_not_called()
            controller.resume.assert_not_called()
            panel.start_button.click()
            discard.assert_called_once()
            controller.resume.assert_called_once_with('')
            controller.start.assert_not_called()

    def test_safe_pause_without_review_resumes_with_empty_path(self):
        panel = self.monitor.assisted_panel
        panel.set_status({'state': 'pause_requested', 'accepted_frame': 57})
        self.assertFalse(panel.start_button.isEnabled())
        panel.set_status({'state': 'paused', 'accepted_frame': 57, 'frame': 57})
        self.assertTrue(panel.start_button.isEnabled())
        panel.start_button.click()
        self.monitor.assisted_controller.resume.assert_called_once_with('')
        self.monitor.assisted_controller.start.assert_not_called()


if __name__ == '__main__': unittest.main()
