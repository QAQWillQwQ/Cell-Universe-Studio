from __future__ import annotations
import os
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.diagnostics.algorithm_runtime_view import AlgorithmRuntimeView, FLOW_GROUPS
from celluniverse_napari_app.diagnostics.algorithm_monitor import AlgorithmMonitor


class RuntimeViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.view = AlgorithmRuntimeView()
        self.addCleanup(self.close)

    def close(self):
        self.view.close(); self.view.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def component(self, key, own, inclusive=None, status='completed'):
        return {'key': key, 'label': key, 'exclusive_seconds': own, 'inclusive_seconds': own if inclusive is None else inclusive, 'calls': 1, 'status': status}

    def fixture(self):
        rows = [self.component('segmentation', 5), self.component('perturbation', 3, 10), self.component('residual_cost', 7)]
        return {'state': 'running', 'frame': 2, 'timing': {'total_compute_seconds': 17, 'total_review_wait_seconds': 4, 'current_frame_seconds': 2, 'active_component': 'perturbation', 'components': rows, 'frames': [{'frame': 1, 'compute_seconds': 15, 'completed': True, 'components': rows}, {'frame': 2, 'compute_seconds': 2, 'completed': False, 'components': [self.component('perturbation', 2, 2, 'running')]}]}}

    def test_old_logs_never_become_fake_zero_or_done(self):
        self.view.update_timing({'state': 'completed', 'frame': 80})
        self.assertEqual(self.view.total_compute.text(), 'Not recorded')
        self.assertTrue(all(step._state == 'unknown' for step in self.view.steps.values()))
        self.assertIn('Timing not recorded', self.view.measurement_note.text())

    def test_nested_residual_is_counted_once(self):
        self.view.update_timing(self.fixture())
        self.view.frame_picker.setCurrentIndex(self.view.frame_picker.findData(1))
        self.assertEqual(self.view.steps['perturbation'].time.text(), '10.00 s')
        group = self.view.table.topLevelItem(1)
        self.assertEqual(group.childCount(), 2)
        self.assertEqual(group.child(0).text(2), '20.0%')
        self.assertEqual(group.child(1).text(2), '46.7%')
        self.view.table.setCurrentItem(group.child(0))
        self.assertIn('core call incl.: 10.00 s', self.view.detail_label.text())

    def test_past_frame_does_not_follow_live_stage_or_change_on_poll(self):
        self.view.update_timing(self.fixture())
        self.assertEqual(self.view.steps['perturbation']._state, 'running')
        self.view.frame_picker.setCurrentIndex(self.view.frame_picker.findData(1))
        self.assertEqual(self.view.steps['perturbation']._state, 'completed')
        self.assertIn('Frame 1 · completed', self.view.flow_caption.text())
        self.view.update_timing(self.fixture())
        self.assertEqual(self.view.frame_picker.currentData(), 1)
        self.view.latest_button.click()
        self.assertEqual(self.view.frame_picker.currentData(), 'latest')
        self.assertEqual(self.view.steps['perturbation']._state, 'running')

    def test_click_step_filters_details_and_actual_order_is_preserved(self):
        self.view.update_timing(self.fixture())
        self.view.steps['perturbation'].selected.emit('perturbation')
        self.assertEqual(self.view.table.topLevelItemCount(), 1)
        self.assertEqual(self.view.table.topLevelItem(0).text(0), 'Perturbation')
        self.view.all_steps.click(); self.assertEqual(self.view.table.topLevelItemCount(), 7)
        keys = [row[0] for row in FLOW_GROUPS]
        self.assertLess(keys.index('scene_review'), keys.index('multiframe_joint'))

    def test_poll_preserves_selected_component_and_expansion(self):
        state = self.fixture(); self.view.update_timing(state)
        self.view.frame_picker.setCurrentIndex(self.view.frame_picker.findData(1))
        group = self.view.table.topLevelItem(1)
        self.view.table.setCurrentItem(group.child(0))
        detail = self.view.detail_label.text()
        self.view.table.topLevelItem(0).setExpanded(False)
        self.view.update_timing(state)
        self.assertEqual(self.view.detail_label.text(), detail)
        self.assertFalse(self.view.table.topLevelItem(0).isExpanded())
        state['timing']['frames'][0]['components'][1]['exclusive_seconds'] = 4
        self.view.update_timing(state)
        self.assertEqual(self.view.table.currentItem().data(0, QtCore.Qt.UserRole)['key'], 'perturbation')
        self.assertIn('4.00 s own time', self.view.detail_label.text())
        self.assertFalse(self.view.table.topLevelItem(0).isExpanded())

    def test_not_applicable_and_stale_are_not_recording_failures_or_fake_motion(self):
        state = self.fixture()
        state['timing']['frames'][1]['components'] = [self.component('multiframe_joint', None, None, 'not_applicable')]
        state['timing']['active_component'] = None
        self.view.update_timing(state)
        self.assertEqual(self.view.steps['multiframe_joint']._state, 'not_applicable')
        self.assertIn('Not applicable', self.view.steps['multiframe_joint'].state.text())
        state = self.fixture(); state['timing']['heartbeat_stale'] = True
        self.view.update_timing(state)
        self.assertEqual(self.view.steps['perturbation']._state, 'stale')
        self.assertFalse(self.view._timer.isActive())

    def test_clock_and_measurements_keep_rows_and_pulse_only_the_active_label(self):
        state = self.fixture()
        self.view.show()
        self.view.update_timing(state)
        self.assertTrue(self.view._timer.isActive())
        group = self.view.table.topLevelItem(1)
        current = group.child(0)
        self.view.table.setCurrentItem(current)
        step = self.view.steps['perturbation']
        inactive = self.view.steps['segmentation']
        with patch.object(self.view.table, 'clear', wraps=self.view.table.clear) as clear, \
             patch.object(step, 'setStyleSheet', wraps=step.setStyleSheet) as style, \
             patch.object(inactive, 'set_state', wraps=inactive.set_state) as set_inactive:
            self.view._animate()
            set_inactive.assert_not_called()
            self.assertIn('◉', step.state.text())
            state['timing']['frames'][1]['compute_seconds'] += 1
            self.view.update_timing(state)
            state['timing']['frames'][1]['components'][0]['exclusive_seconds'] += 1
            self.view.update_timing(state)
            clear.assert_not_called()
            style.assert_not_called()
        self.assertIs(self.view.table.currentItem(), current)
        self.assertEqual(current.text(1), '3.00 s')
        self.view.hide()
        self.assertFalse(self.view._timer.isActive())

    def test_timing_warning_is_visible_without_interrupting_the_run(self):
        state = self.fixture(); state['timing']['warning'] = 'Timing snapshot is incomplete.'
        self.view.update_timing(state)
        self.assertFalse(self.view.telemetry_warning.isHidden())
        self.assertIn('incomplete', self.view.telemetry_warning.text())
        self.assertEqual(self.view.steps['perturbation']._state, 'running')
        state['timing'].pop('warning'); self.view.update_timing(state)
        self.assertTrue(self.view.telemetry_warning.isHidden())

    def test_new_run_does_not_reuse_previous_elapsed_time(self):
        from celluniverse_napari_app.diagnostics.assisted_monitor_panel import AssistedRunPanel
        panel = AssistedRunPanel()
        try:
            first = self.fixture(); first['session_dir'] = '/first'
            panel.set_status(first)
            self.assertEqual(panel.runtime_widget.total_compute.text(), '17.00 s')
            panel.set_status({'state': 'preparing', 'session_dir': '/second'})
            self.assertEqual(panel.runtime_widget.total_compute.text(), 'Not recorded')
        finally:
            panel.close(); panel.deleteLater()
            self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def test_full_component_table_uses_page_scroll_and_shrinks_when_filtered(self):
        state = self.fixture()
        keys = [key for _, _, keys in FLOW_GROUPS for key in keys]
        rows = [self.component(key, 1) for key in keys]
        state['timing']['frames'][1]['components'] = rows
        self.view.resize(1000, 1100); self.view.show()
        self.view.update_timing(state); self.app.processEvents()
        self.assertEqual(sum(1 + self.view.table.topLevelItem(i).childCount() for i in range(self.view.table.topLevelItemCount())), 17)
        height = self.view.table.height()
        self.assertGreater(height, 300)
        self.assertEqual(self.view.table.verticalScrollBar().maximum(), 0)
        self.view._select_group('perturbation'); self.app.processEvents()
        self.assertLess(self.view.table.height(), height)
        self.assertEqual(self.view.table.verticalScrollBar().maximum(), 0)
        self.view._select_group(None); self.app.processEvents()
        self.assertEqual(self.view.table.height(), height)
        self.view.table.collapseAll(); self.app.processEvents()
        self.assertLess(self.view.table.height(), height)

    def test_outer_volume_review_is_the_only_running_flow_card(self):
        state = self.fixture()
        state['timing']['active_component'] = 'volume_review'
        state['timing']['frames'][1]['components'] = [self.component('scene_review', 1), self.component('six_model_review', 2, status='running'), self.component('volume_review', 3, status='running')]
        self.view.update_timing(state)
        self.assertEqual([key for key, step in self.view.steps.items() if step._state == 'running'], ['volume_review'])
        state['timing']['error'] = 'Timing file could not be read.'
        self.view.update_timing(state)
        self.assertIn('could not be read', self.view.telemetry_warning.text())
        self.assertFalse(self.view.telemetry_warning.isHidden())

    def test_whole_workspace_scrolls_without_horizontal_clipping(self):
        monitor = AlgorithmMonitor()
        try:
            monitor.resize(1000, 900); monitor.show(); self.app.processEvents()
            self.assertGreater(monitor.workspace_scroll.verticalScrollBar().maximum(), 0)
            self.assertEqual(monitor.workspace_scroll.horizontalScrollBar().maximum(), 0)
            self.assertGreaterEqual(monitor.top_split.height(), 620)
            self.assertTrue(monitor.runtime_details.body.isVisible())
            log = monitor.runtime_details
            log.editor.setPlainText(('x' * 500 + '\n') * 50)
            self.app.processEvents()
            self.assertGreaterEqual(log.editor.viewport().height() - 2 * log.editor.document().documentMargin(),
                                    5 * log.editor.fontMetrics().lineSpacing())
            for height in (300, 80):
                log.resize_handle.heightRequested.emit(height)
                self.app.processEvents()
                self.assertEqual(log.editor.height(), height)
            monitor.workspace_scroll.verticalScrollBar().setValue(monitor.workspace_scroll.verticalScrollBar().maximum())
            self.app.processEvents()
            position = monitor.assisted_panel.runtime_widget.table.mapTo(monitor.workspace_scroll.viewport(), QtCore.QPoint())
            self.assertLess(position.y(), monitor.workspace_scroll.viewport().height())
            self.assertGreater(position.y() + monitor.assisted_panel.runtime_widget.table.height(), 0)
        finally:
            monitor.assisted_controller._timer.stop(); monitor.close(); monitor.deleteLater()
            self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


if __name__ == '__main__': unittest.main()
