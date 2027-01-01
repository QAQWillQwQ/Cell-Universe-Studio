from __future__ import annotations

import os
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.diagnostics.algorithm_monitor import AlgorithmMonitor
from celluniverse_napari_app.runtime.run_layout import LEGACY_SETUP, SETUP_NAME, run_path
from celluniverse_napari_app.ui.value_controls import LiquidDisplayToggle


class MonitorWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        from celluniverse_napari_app.ui.visual_style import apply_visual_style
        apply_visual_style(cls.app, 'fancy')

    def setUp(self):
        self.monitor = AlgorithmMonitor()
        self.addCleanup(self.clean)

    def clean(self):
        self.monitor.assisted_controller._timer.stop()
        self.monitor.assisted_controller.status = {'state': 'completed'}
        self.monitor.close()
        self.monitor.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.app.processEvents()

    def test_four_regions_and_paths_fit_at_requested_widths(self):
        m = self.monitor
        for width in (1000, 1440, 2100):
            with self.subTest(width=width):
                m.resize(width, 900); m.show(); self.app.processEvents()
                self.assertEqual(m.top_split.orientation(), QtCore.Qt.Horizontal)
                self.assertEqual(m.top_split.widget(0), m.live_views.lineage_widget)
                self.assertGreater(m.top_split.widget(1).width(), 200)
                self.assertGreater(m.live_views.lineage_widget.width(), 200)
                self.assertGreater(m.runtime_region.mapTo(m, QtCore.QPoint()).y(), m.top_split.mapTo(m, QtCore.QPoint()).y())
                heading = m.runtime_heading.geometry()
                self.assertGreaterEqual(heading.top(), 10)
                self.assertGreaterEqual(heading.height(), m.runtime_heading.fontMetrics().height())
                self.assertLess(heading.bottom(), m.runtime_details.y())
                self.assertEqual(m.controls_scroll.horizontalScrollBar().maximum(), 0)
                for button in (m.lineage_button, m.sync_button, m.fullscreen_button):
                    pos = button.mapTo(m, QtCore.QPoint())
                    self.assertLessEqual(pos.x() + button.width(), m.width())
                viewport = m.controls_scroll.viewport()
                for name in ('engine_yaml', 'input_dir', 'output_root', 'dataset', 'reviewed_csv', 'delivery_csv'):
                    field = getattr(m.assisted_panel, name)
                    pos = field.mapTo(viewport, QtCore.QPoint())
                    self.assertGreaterEqual(pos.x(), 0, name)
                    self.assertLessEqual(pos.x() + field.width(), viewport.width(), name)
        self.assertIsInstance(m.assisted_panel.monitor_switch, LiquidDisplayToggle)

    def test_sidebar_sections_expand_independently_without_changing_the_preview(self):
        m = self.monitor
        m.show()
        self.assertTrue(m.algorithm_section.is_expanded())
        self.assertFalse(m.watch_section.is_expanded())
        m.watch_section.toggle_button.click()
        self.assertTrue(m.algorithm_section.is_expanded())
        self.assertTrue(m.watch_section.is_expanded())
        m.algorithm_section.toggle_button.click()
        self.assertTrue(m.watch_section.is_expanded())
        self.assertIsNone(m._watch_root)
        self.assertIs(m.sync_stack.currentWidget(), m.live_views.sync_widget)

    def test_watch_pickers_open_displayed_paths_despite_other_dialog_history(self):
        from celluniverse_napari_app.runtime import file_dialog_history as dialogs

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            stale, results, images, annotations = [root / name for name in ('Pos0', 'run', 'TIFF', 'GT')]
            for directory in (stale, results, images, annotations):
                directory.mkdir()
            source = annotations / 'Pos4.csv'
            source.touch()
            m = self.monitor
            m.output_dir.setText(str(results))
            m.real_tif_dir.setText(str(images))
            m.gt_csv.setText(str(source))
            settings = QtCore.QSettings(str(root / 'history.ini'), QtCore.QSettings.IniFormat)
            opened = []

            def inspect(dialog):
                opened.append((Path(dialog.directory().absolutePath()), dialog.selectedFiles()))
                return QtWidgets.QDialog.Rejected

            with patch.object(dialogs.QtCore, 'QSettings', return_value=settings), \
                    patch.object(QtWidgets.QFileDialog, 'exec_', inspect):
                for key in ('watch_results', 'watch_tiffs', 'watch_reference'):
                    dialogs.remember_directory(key, stale)
                for picker in m._watch_pickers:
                    picker.findChild(QtWidgets.QToolButton).click()
                self.assertEqual([directory for directory, _ in opened], [results, images, annotations])
                self.assertEqual(opened[-1][1], [str(source)])

    def test_new_output_filename_and_empty_field_history(self):
        from celluniverse_napari_app.runtime import file_dialog_history as dialogs

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            other, target = root / 'previous folder', root / 'current run'
            other.mkdir()
            target.mkdir()
            settings = QtCore.QSettings(str(root / 'history.ini'), QtCore.QSettings.IniFormat)
            opened = []

            def inspect(dialog):
                opened.append((Path(dialog.directory().absolutePath()), dialog.selectedFiles()))
                return QtWidgets.QDialog.Rejected

            with patch.object(dialogs.QtCore, 'QSettings', return_value=settings), \
                    patch.object(QtWidgets.QFileDialog, 'exec_', inspect):
                dialogs.remember_directory('export', other)
                dialogs.choose_directory(self.monitor, 'Choose destination', 'export', '', prefer_current=True)
                self.assertEqual(opened[-1][0], other)
                future = target / 'Final result.csv'
                dialogs.choose_save_file(self.monitor, 'Final CSV', 'export', future, prefer_current=True)
                self.assertEqual(opened[-1], (target, [str(future)]))
                dialogs.choose_directory(self.monitor, 'Unrelated picker', 'export', other)
                self.assertEqual(opened[-1][0], target)

    def test_watch_studio_run_follows_accepted_frames_in_the_chosen_copy(self):
        m = self.monitor
        m.show()
        for marker in (LEGACY_SETUP, SETUP_NAME):
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as folder, \
                    patch.object(m, '_store_settings'), patch.object(m.live_views, 'set_snapshot') as display, \
                    patch.object(m, '_monitor_can_refresh', return_value=True):
                original = Path(folder) / 'original'
                run = Path(folder) / 'copy'
                images = Path(folder) / 'Pos4' / 'SPIMA'
                original.mkdir()
                run.mkdir()
                images.mkdir(parents=True)
                (run / marker).write_text(json.dumps(dict(schema='cell_universe_assisted_v1', input_dir=str(images))))
                accepted = run_path(run, 'accepted')
                accepted.mkdir()
                m.output_dir.setText(str(run))
                m.real_tif_dir.setText(str(original))
                for frame in (38, 39):
                    name = f'frame {frame}.csv'
                    # Both copies exist and the ledger contains the old absolute path.
                    (original / name).touch()
                    (accepted / name).touch()
                    run_path(run, 'ledger.json').write_text(json.dumps(dict(accepted_csv=str(original / name),
                                                                             accepted_frame=frame)))
                    if frame == 38:
                        m.start_monitoring()
                    else:
                        m.scan_once()
                    self.app.processEvents()
                    display.assert_called_with(str(accepted / name), str(images), frame, None)
                    self.assertFalse(m.real_tif_dir.isVisible())
                m.stop_monitoring()
                self.assertIsNone(m._watch_root)
                self.assertEqual(m.real_tif_dir.text(), str(original))

    def test_sync_window_uses_full_content_area_while_waiting(self):
        views = self.monitor.live_views
        views.open_sync()
        window = views._window
        window.showNormal()
        for width in (1000, 1680):
            window.resize(width, 850)
            self.app.processEvents()
            self.assertEqual(views._detail_slot.geometry(), window.rect())
            self.assertIsNone(window.findChild(QtWidgets.QScrollArea))
            self.assertIsNone(window.findChild(QtWidgets.QPushButton))

    def test_frame_navigation_stays_visible_and_skips_missing_results(self):
        m = self.monitor
        m.resize(1000, 660)
        m.show()
        m._update_frame_slider([13, 27, 41])
        self.app.processEvents()
        bar = m.workspace_scroll.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        initial = m.frame_input.mapTo(m, QtCore.QPoint())
        bar.setValue(bar.maximum())
        self.app.processEvents()
        self.assertEqual(m.frame_input.mapTo(m, QtCore.QPoint()), initial)
        self.assertLessEqual(initial.y() + m.frame_input.height(), m.height())
        self.assertEqual(m.frame_input.text(), '41')
        self.assertFalse(m.next_frame_button.isEnabled())
        with patch.object(m, 'render_frame') as render:
            m.previous_frame_button.click()
            render.assert_called_once_with(27, reason='timeline')
            m.frame_input.setText('13')
            m.frame_input.returnPressed.emit()
            render.assert_called_with(13, reason='timeline')
        m._update_frame_slider([])
        self.assertFalse(m.frame_input.isEnabled())
        self.assertFalse(m.previous_frame_button.isEnabled())
        self.assertFalse(m.next_frame_button.isEnabled())

    def test_collapse_and_expand_preserve_full_underlying_workspace(self):
        m = self.monitor; m.resize(1440, 900); m.show(); self.app.processEvents()
        width = m.sidebar_host.content.width()
        m.sidebar_host.set_expanded(False); self.app.processEvents()
        self.assertEqual(m.sidebar_host.content.width(), width)
        self.assertEqual(m.workspace_layout.contentsMargins().left(), 8)
        m.sidebar_host.set_expanded(True)
        m.fullscreen_button.click(); self.app.processEvents()
        self.assertTrue(m.live_views.sync_is_open())
        self.assertFalse(m.lineage_view.isHidden())
        self.assertFalse(m.runtime_region.isHidden())
        m.fullscreen_button.click()
        with tempfile.TemporaryDirectory() as folder, patch.object(m, '_store_settings'):
            m.output_dir.setText(folder)
            self.assertTrue(m._open_watch())
        m.fullscreen_button.click(); self.app.processEvents()
        self.assertIs(m.sync_stack.currentWidget(), m.viewer_host)
        self.assertFalse(m.live_views.sync_is_open())
        self.assertTrue(m.lineage_view.isHidden())
        self.assertTrue(m.runtime_region.isHidden())
        self.assertEqual(m.workspace_layout.contentsMargins().left(), 8)
        m.fullscreen_button.click(); self.app.processEvents()
        self.assertFalse(m.lineage_view.isHidden())
        self.assertFalse(m.runtime_region.isHidden())

    def test_loaded_workspace_keeps_run_controls_visible_at_both_widths(self):
        m = self.monitor
        m.resize(1680, 1000); m.show(); self.app.processEvents()
        m.assisted_panel.set_status({'state': 'running', 'frame': 8})
        for width in (1680, 1000):
            m.resize(width, 1000)
            m._live_views_loaded(8)
            self.app.processEvents()
            self.assertTrue(m.sidebar_host.is_expanded())
            self.assertEqual(m.workspace_layout.contentsMargins().left(), 348)
            self.assertTrue(m.assisted_panel.pause_button.isVisible())
            self.assertTrue(m.assisted_panel.pause_button.isEnabled())
        m.sidebar_host.set_expanded(False)
        m._live_views_loaded(9)
        self.assertFalse(m.sidebar_host.is_expanded())
        m.sidebar_host.set_expanded(True)
        for width in (1000, 1680, 1000):
            m.resize(width, 1000); self.app.processEvents()
            self.assertEqual(m.sidebar_host.content.width(), width)
            for widget in (m.lineage_button, m.sync_button, m.fullscreen_button,
                           m.assisted_panel.progress, m.assisted_panel.stage_progress):
                point = widget.mapTo(m, QtCore.QPoint())
                self.assertGreaterEqual(point.x(), 0)
                self.assertLessEqual(point.x() + widget.width(), width)
        self.assertEqual(m.workspace_layout.sizeConstraint(), QtWidgets.QLayout.SetNoConstraint)

    def test_panes_restore_independently_after_hiding_all_or_focusing_sync(self):
        m = self.monitor
        m.resize(1200, 780)
        m.show()
        self.app.processEvents()
        tree, sync, runtime = (m.panel_toggles[key] for key in ('lineage', 'sync', 'runtime'))
        for button in (tree, sync, runtime):
            button.click()
        self.app.processEvents()
        self.assertTrue(m.top_split.isHidden())
        self.assertTrue(m.runtime_region.isHidden())
        self.assertEqual(m.workspace_scroll.verticalScrollBar().maximum(), 0)
        for button in (tree, sync, runtime):
            self.assertTrue(button.isVisible())
            self.assertTrue(button.accessibleName().startswith('Expand '))
        sync.click()
        m.fullscreen_button.click()
        m.fullscreen_button.click()
        self.assertFalse(m.sync_region.isHidden())
        self.assertTrue(m.lineage_view.isHidden())
        self.assertTrue(m.runtime_region.isHidden())
        runtime.click()
        self.app.processEvents()
        scrollbar = m.workspace_scroll.verticalScrollBar()
        y = runtime.mapTo(m, QtCore.QPoint()).y()
        scrollbar.setValue(scrollbar.maximum())
        self.assertEqual(runtime.mapTo(m, QtCore.QPoint()).y(), y)
        tree.click()
        self.assertFalse(m.lineage_view.isHidden())
        self.assertIs(m.top_split.widget(0), m.live_views.lineage_widget)

    def test_drop_over_detached_editor_control_uses_monitor_run_guard(self):
        m = self.monitor
        shell = QtWidgets.QWidget()
        m.setParent(shell)
        m.live_views.open_sync()
        child = QtWidgets.QLineEdit(m.live_views._window)
        child.setAcceptDrops(True)
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile('/saved.csv')])
        with patch.object(m, 'is_algorithm_busy', return_value=True), patch.object(m, '_show_alert') as alert:
            enter = QtGui.QDragEnterEvent(QtCore.QPoint(1,1), QtCore.Qt.CopyAction, mime,
                                          QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
            self.app.sendEvent(child, enter)
            self.assertTrue(enter.isAccepted())
            drop = QtGui.QDropEvent(QtCore.QPointF(1,1), QtCore.Qt.CopyAction, mime,
                                    QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
            self.app.sendEvent(child, drop)
            alert.assert_called_once()
            self.assertIn('pause', alert.call_args.args[0]['message'].lower())
            self.assertEqual(child.text(), '')
        m.live_views.close_sync()
        m.setParent(None)

    def test_raw_dataset_ready_rechecks_edits_before_replacing_review(self):
        m = self.monitor
        view = m.live_views
        m.assisted_panel.dataset.setText("Original dataset")
        view.open_sync()
        with patch.object(view, 'prepare_for_snapshot_change', return_value=False):
            m._continuation_ready((None, (), {'dataset': 'Replacement'}))
        self.assertEqual(m.assisted_panel.dataset.text(), "Original dataset")
        self.assertTrue(view.sync_is_open())
        view.close_sync()

    def test_required_configuration_prevents_run(self):
        panel = self.monitor.assisted_panel
        panel.engine_yaml.clear(); panel.input_dir.clear(); panel.output_root.clear()
        emitted = []; panel.start_requested.connect(emitted.append)
        with patch.object(QtWidgets.QMessageBox, 'warning') as warning:
            panel._start()
        warning.assert_called_once(); self.assertEqual(emitted, [])

    def test_switch_and_spinner_follow_actual_run_state(self):
        panel = self.monitor.assisted_panel
        panel.monitor_switch.setChecked(False)
        self.assertEqual(panel.mode.currentData(), 'automatic')
        panel.mode.setCurrentIndex(0)
        self.assertTrue(panel.monitor_switch.isChecked())
        panel.set_status({'state': 'running', 'frame': 9, 'stage': 'cell_lumen'})
        self.assertFalse(panel.start_button._spinner_timer.isActive())
        self.monitor.show()
        self.app.processEvents()
        self.assertTrue(panel.start_button._spinner_timer.isActive())
        with patch.object(panel.start_button, '_clock') as clock:
            clock.elapsed.return_value = 0
            panel.start_button._advance()
            before = panel.start_button.icon().pixmap(24).toImage()
            clock.elapsed.return_value = 250
            panel.start_button._advance()
            self.assertNotEqual(panel.start_button.icon().pixmap(24).toImage(), before)
        self.assertFalse(panel.monitor_switch.isEnabled())
        self.assertEqual(panel.stage_progress.maximum(), 0)
        panel.set_status({'state': 'needs_review', 'frame': 9})
        self.assertFalse(panel.start_button._spinner_timer.isActive())

    def test_progress_distinguishes_computed_from_accepted_and_unknown_stage(self):
        panel = self.monitor.assisted_panel
        panel.set_status({'state': 'needs_review', 'frame': 9, 'progress': {
            'accepted_frames': 4, 'completed_frames': 5, 'total_frames': 10,
            'stage_label': 'Review', 'stage_fraction': None}})
        self.assertEqual(panel.progress.value(), 4)
        self.assertIn('Computed 5/10', panel.progress.format())
        self.assertNotIn('%', panel.stage_progress.format())
        panel.set_status({'state': 'running', 'progress': {'stage_fraction': .25}})
        self.assertEqual(panel.stage_progress.value(), 250)

    def test_pause_does_not_repaint_the_seed_as_a_computed_frame(self):
        monitor = self.monitor
        panel = monitor.assisted_panel
        monitor.show()
        self.app.processEvents()
        status = dict(start=91, first_prediction_frame=92, end=142, accepted_frame=91,
                      frame=92, stage='texture', timing=dict(current_frame=92,
                      active_component='segmentation', frames=[dict(frame=92)]))
        changes = []
        panel.progress.valueChanged.connect(changes.append)
        publish = monitor.assisted_controller._publish
        publish(dict(status, state='running'))
        self.assertTrue(monitor.run_border._running)
        self.assertTrue(panel.runtime_widget._timer.isActive())
        self.assertEqual((panel.progress.maximum(), panel.progress.value()), (51, 0))
        self.assertNotIn(91, changes)
        changes.clear()
        publish(dict(status, state='pause_requested'))
        self.assertFalse(monitor.run_border._running)
        self.assertFalse(panel.runtime_widget._timer.isActive())
        self.assertFalse(panel.start_button._spinner_timer.isActive())
        self.assertFalse(panel.start_button.isEnabled())
        self.assertIn('Pausing', panel.state_label.text())
        for _ in range(4):
            publish(dict(status, state='paused', frame=91, stage='paused_at_checkpoint'))
        self.assertEqual(changes, [])
        self.assertEqual(panel.progress.text(), '0% · Accepted 0/51 · Computed 0/51')
        self.assertTrue(panel.start_button.property('starLinkStill'))
        self.assertTrue(panel.start_button.isEnabled())
        self.assertFalse(panel.pause_button.isEnabled())
        publish(dict(status, state='running', accepted_frame=92))
        self.assertFalse(panel.start_button.property('starLinkStill'))
        self.assertEqual(changes, [1])
        self.assertTrue(monitor.run_border._running)
        publish(dict(status, state='completed'))

    def test_monitor_tabs_keep_wallpaper_still_and_other_pages_resume(self):
        from celluniverse_napari_app.app.local_app import MonitorTabs
        from celluniverse_napari_app.ui.visual_shell import SharedWorkspaceSurface
        pages = QtWidgets.QStackedWidget()
        tabs = MonitorTabs(QtWidgets.QWidget)
        pages.addWidget(tabs)
        pages.addWidget(QtWidgets.QWidget())
        surface = SharedWorkspaceSurface(pages)
        self.addCleanup(surface.deleteLater)
        self.assertFalse(surface.backdrop._running_requested)
        pages.setCurrentIndex(1)
        self.assertTrue(surface.backdrop._running_requested)
        pages.setCurrentIndex(0)
        self.assertFalse(surface.backdrop._running_requested)

    def test_busy_locks_conflicts_and_protects_direct_close(self):
        m = self.monitor
        calls = []; m.busy_changed.connect(calls.append)
        with patch.object(m.live_views, 'set_running_locked') as lock:
            m.assisted_controller._publish({'state': 'running'})
            m.assisted_controller._publish({'state': 'running', 'frame': 2})
            self.assertTrue(m.is_algorithm_busy())
            self.assertFalse(m.passive_source_group.isEnabled())
            self.assertEqual(calls, [True]); lock.assert_called_once_with(True)
        event = type('CloseEvent', (), {'ignore': lambda self: setattr(self, 'ignored', True)})()
        with patch.object(m, '_show_alert'):
            m.closeEvent(event)
        self.assertTrue(event.ignored)
        m.assisted_controller._publish({'state': 'paused'})
        self.assertFalse(m.is_algorithm_busy())
        self.assertTrue(m.passive_source_group.isEnabled())

    def test_unsaved_review_cannot_switch_source_or_run_or_resume_stale_csv(self):
        m = self.monitor; request = {'request_id': 'pending', 'frame': 8}
        m._review_request = request
        with patch.object(m.live_views, 'prepare_for_snapshot_change', return_value=False):
            with tempfile.TemporaryDirectory() as folder:
                m.output_dir.setText(folder)
                m.start_monitoring()
            self.assertIsNone(m._watch_root)
            self.assertIs(m._review_request, request)
            with patch.object(m.assisted_controller, 'load_run') as load:
                m._controller_action_with_review_guard(m.assisted_controller.load_run, '/other')
                load.assert_not_called()
        with patch.object(m.live_views, 'has_unsaved_review', return_value=True), patch.object(QtWidgets.QMessageBox, 'warning') as warning, patch.object(m.assisted_controller, 'resume') as resume:
            m._resume_checked('/old_saved.csv')
            resume.assert_not_called(); warning.assert_called_once()
        with patch.object(m.live_views, 'has_unsaved_review', return_value=False), patch.object(m.assisted_controller, 'resume') as resume:
            m._resume_checked('/latest_saved.csv')
            resume.assert_called_once_with('/latest_saved.csv')

    def test_assisted_render_uses_original_views_and_watch_path_stays_separate(self):
        m = self.monitor
        m._assisted_csv = '/saved.csv'; m._frames = [8]; m._review_request = {'request_id': 'r', 'frame': 8}
        with patch.object(m.live_views, 'set_snapshot') as load, patch.object(m, '_ensure_viewer') as old:
            m.render_frame(8, reason='review')
            load.assert_called_once(); old.assert_not_called()
        with tempfile.TemporaryDirectory() as folder, patch.object(m, '_store_settings'):
            m.output_dir.setText(folder)
            self.assertTrue(m._open_watch())
        self.assertEqual(m.sync_stack.currentWidget(), m.viewer_host)
        self.assertIsNone(m._assisted_csv)


if __name__ == '__main__':
    unittest.main()
