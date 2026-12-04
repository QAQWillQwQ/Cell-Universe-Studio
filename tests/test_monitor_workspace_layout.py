from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.diagnostics.algorithm_monitor import AlgorithmMonitor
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

    def test_fullscreen_editor_controls_fit_separate_scroll_area(self):
        m = self.monitor
        m.live_views.open_sync()
        with tempfile.TemporaryDirectory() as directory:
            builder = m.live_views._create_builder(Path(directory) / 'settings.ini')
            m.live_views.builder = builder
            window = m.live_views._window
            window.showNormal()
            for width in (1000, 1680):
                window.resize(width, 850)
                self.app.processEvents()
                viewport = window.findChild(QtWidgets.QScrollArea).viewport()
                self.assertIs(builder.control_panel.parentWidget(), m.live_views._detail_controls)
                self.assertFalse(m.controls_scroll.isAncestorOf(builder.control_panel))
                for field in builder.control_panel.findChildren(QtWidgets.QPushButton):
                    if field.isVisibleTo(builder.control_panel):
                        point = field.mapTo(viewport, QtCore.QPoint())
                        self.assertGreaterEqual(point.x(), 0, field.text())
                        self.assertLessEqual(point.x() + field.width(), viewport.width(), field.text())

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
        m.source_tabs.setCurrentIndex(1)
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
            self.assertIn('Pause', alert.call_args.args[0]['message'])
            self.assertEqual(child.text(), '')
        m.live_views.close_sync()
        m.setParent(None)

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
        self.assertTrue(panel.start_button._spinner_timer.isActive())
        before = panel.start_button._angle; panel.start_button._advance()
        self.assertNotEqual(panel.start_button._angle, before)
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

    def test_busy_locks_conflicts_and_protects_direct_close(self):
        m = self.monitor
        calls = []; m.busy_changed.connect(calls.append)
        with patch.object(m.live_views, 'set_running_locked') as lock:
            m.assisted_controller._publish({'state': 'running'})
            m.assisted_controller._publish({'state': 'running', 'frame': 2})
            self.assertTrue(m.is_algorithm_busy())
            self.assertFalse(m.source_tabs.isTabEnabled(1))
            self.assertEqual(calls, [True]); lock.assert_called_once_with(True)
        event = type('CloseEvent', (), {'ignore': lambda self: setattr(self, 'ignored', True)})()
        with patch.object(m, '_show_alert'):
            m.closeEvent(event)
        self.assertTrue(event.ignored)
        m.assisted_controller._publish({'state': 'paused'})
        self.assertFalse(m.is_algorithm_busy())
        self.assertTrue(m.source_tabs.isTabEnabled(1))

    def test_unsaved_review_cannot_switch_source_or_run_or_resume_stale_csv(self):
        m = self.monitor; request = {'request_id': 'pending', 'frame': 8}
        m._review_request = request
        with patch.object(m.live_views, 'prepare_for_snapshot_change', return_value=False):
            m.source_tabs.setCurrentIndex(1)
            self.assertEqual(m.source_tabs.currentIndex(), 0)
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
        m._source_tab_changed(1)
        self.assertEqual(m.sync_stack.currentWidget(), m.viewer_host)
        self.assertIsNone(m._assisted_csv)


if __name__ == '__main__':
    unittest.main()
