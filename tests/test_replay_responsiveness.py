"""Real napari model regressions for responsive playback and cached geometry."""
import unittest
from unittest.mock import patch, Mock
import numpy as np
import test_hayes_replay as replay_fixtures
from test_hayes_replay import geometry
import test_replay_review as review_fixtures
from celluniverse_napari_app.replay.replay_review import GTReview


class ResponsiveReplayTests(unittest.TestCase):
    setUpClass = classmethod(replay_fixtures.ReplayTests.setUpClass.__func__)
    setUp = replay_fixtures.ReplayTests.setUp
    tearDown = replay_fixtures.ReplayTests.tearDown
    until = replay_fixtures.ReplayTests.until
    open_trace = replay_fixtures.ReplayTests.open_trace

    def reviewed_trace(self):
        fixture = review_fixtures.ReviewTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.window.load_trace(fixture.path)
        self.until(lambda: self.window._image_frame == 1)
        self.window.review = GTReview(self.window.trace, fixture.gt)
        self.window.review_mode_changed()
        return fixture

    def test_input_and_output_toggles_keep_their_meaning_in_reference_view(self):
        self.reviewed_trace()
        w = self.window
        w.show_final_review.setChecked(True)
        self.assertTrue(w.layers['context'].visible)
        self.assertTrue(w.layers['gt_final'].visible)
        self.assertFalse(w.layers['final_output'].visible)
        w.show_input.setChecked(False)
        self.assertFalse(w.layers['context'].visible)
        w.show_output.setChecked(False)
        self.assertFalse(w.layers['gt_final'].visible)
        self.assertFalse(w.layers['tracked'].visible)

    def test_unchanged_geometry_and_gt_do_not_rebuild_each_tick(self):
        self.reviewed_trace()
        w = self.window
        w.show_final_review.setChecked(True)
        callbacks = {}
        for name in ('gt_final', 'gt_missing', 'context', 'previous', 'accepted'):
            callbacks[name] = Mock()
            w.layers[name].events.data.connect(callbacks[name])
        raw_changed = Mock()
        w.layers['raw'].events.colormap.connect(raw_changed)
        for _ in range(3):
            w.render_event()
        for callback in callbacks.values():
            callback.assert_not_called()
        raw_changed.assert_not_called()

    def test_width_matches_initializer_and_changes_without_replacing_layers(self):
        from celluniverse_napari_app.editor.initial_state_tool import DEFAULT_ELLIPSOID_SHELL_WIDTH
        self.reviewed_trace()
        w = self.window
        w.show_final_review.setChecked(True)
        names = ('previous', 'proposed', 'accepted', 'context', 'gt_final')
        identities = {key: id(w.layers[key]) for key in names}
        for key in names:
            self.assertTrue(np.allclose(w.layers[key].edge_width, DEFAULT_ELLIPSOID_SHELL_WIDTH))
        w.display.shell_width.setValue(45, emit=True)
        w.step(1)
        self.until(lambda: w._image_frame == 2)
        for key in names:
            self.assertEqual(id(w.layers[key]), identities[key])
            self.assertTrue(np.allclose(w.layers[key].edge_width, .45))
        w.display.shell.setValue(8, emit=True)
        self.assertEqual(w.layers['gt_final'].opacity, .08)

    def test_pause_and_error_jump_ignore_old_playback_tick(self):
        self.reviewed_trace()
        w = self.window
        w.toggle_play()
        self.assertTrue(w._playing)
        with patch.object(w, '_draw_event', wraps=w._draw_event) as draw:
            w.first_error()
        self.assertEqual(draw.call_count, 1)
        self.assertFalse(w._playing)
        self.assertFalse(w.timer.isActive())
        target = w.filtered[w.cursor]
        w._tick()  # A timeout already delivered before Pause must do nothing.
        self.assertEqual(w.filtered[w.cursor], target)
        self.assertEqual(w.trace.event(target)['kind'], 'birth')

    def test_slider_burst_draws_only_latest_requested_event(self):
        self.open_trace()
        w = self.window
        with patch.object(w, '_draw_event', wraps=w._draw_event) as draw:
            for i in (1, 2, 0, 1):
                w._seek(i)
            self.assertEqual(draw.call_count, 0)
            self.app.processEvents()
            self.assertEqual(draw.call_count, 1)
        self.assertEqual(w.cursor, 1)
        self.assertFalse(w._playing)

    def test_slow_image_completion_cannot_replace_newer_navigation(self):
        self.open_trace()
        w = self.window
        with patch.object(w, '_submit'):
            w._ensure_image(2)
        old_generation = w._generation['image']
        self.assertFalse(w.layers['raw'].visible)
        w._ensure_image(1)
        w._worker_ready('image', old_generation,
                        (2, np.full((8, 20, 30), 2), [geometry()], False))
        self.assertEqual(w._image_frame, 1)
        self.assertTrue(w.layers['raw'].visible)
        self.assertEqual(w.layers['raw'].data[0, 0, 0], 1)

    def test_catalog_switch_pauses_and_invalidates_old_async_trace(self):
        self.open_trace()
        w = self.window
        w._install_catalog(([dict(manifest_path=str(self.path), dataset='Pos0', frame_start=1,
                                  frame_end=30, status='complete', replay_scope='recorded_trials')], ''))
        self.assertIn('Pos0', w.replay_picker.itemText(1))
        w._playing = True
        with patch.object(w, '_submit') as submit:
            w._catalog_selected(1)
            self.assertFalse(w._playing)
            self.assertEqual(submit.call_args.args[0], 'trace')
        old = w._generation['trace']
        w._generation['trace'] += 1
        with patch.object(w, '_install_trace') as install:
            w._worker_ready('trace', old, w.trace)
            install.assert_not_called()

    def test_final_decision_does_not_duplicate_final_geometry_as_local_trial(self):
        self.window.load_trace(self.path)
        self.until(lambda: self.window._image_frame == 1, timeout=60)
        w = self.window
        row = w.trace.event(0)
        row.update(kind='decision', decision='accepted')
        w._draw_event(row)
        self.assertEqual(len(w.layers['accepted'].data), 0)
        self.assertEqual(len(w.layers['proposed'].data), 0)
        self.assertEqual(len(w.layers['centers'].data), 0)
        self.assertTrue(w.layers['final_output'].visible)
        self.assertIs(w.viewer.layers.selection.active, w.layers['tracked'])
        w.show_output.blockSignals(True)
        w.show_output.setChecked(False)
        w.show_output.blockSignals(False)
        w.display.apply_overlays()
        self.assertFalse(w.layers['final_output'].visible)
        self.assertFalse(w.layers['tracked'].visible)
        row['kind'] = 'perturb'
        w._draw_event(row)
        self.assertGreater(len(w.layers['accepted'].data), 0)
        self.assertTrue(w.layers['accepted'].visible)
        self.assertIs(w.viewer.layers.selection.active, w.layers['centers'])
        w.trace.lineage_frames.pop(1)
        row['kind'] = 'decision'
        w._draw_event(row)
        self.assertEqual(len(w.layers['centers'].data), len(row.get('proposed', [])))
        self.assertFalse(w.layers['accepted'].visible)
        self.assertEqual(w.layers['accepted'].name, 'Recorded final state')

    def test_manual_reference_selection_invalidates_pending_discovery(self):
        self.open_trace()
        w = self.window
        old_generation = w._generation['reference']
        with patch.object(w, '_submit') as submit:
            w.load_gt(self.folder / 'manual.csv')
            self.assertEqual(submit.call_args.args[0], 'review')
            with patch.object(w, 'load_gt') as load_gt:
                w._worker_ready('reference', old_generation, (self.path, 'stale discovery'))
                load_gt.assert_not_called()
        self.assertNotEqual(w._generation['reference'], old_generation)

    def test_old_reference_and_review_cannot_attach_during_new_trace_load(self):
        self.open_trace()
        w = self.window
        old_reference, old_review = w._generation['reference'], w._generation['review']
        with patch.object(w, '_submit'), patch.object(w, 'load_gt') as load_gt:
            w.load_trace(self.path)
            w._worker_ready('reference', old_reference, (self.path, 'stale'))
            w._worker_ready('review', old_review, object())
            load_gt.assert_not_called()
        self.assertNotEqual(w._generation['review'], old_review)
        self.assertEqual(w._reference_note, '')

    def test_playback_schedules_one_step_after_render_finishes(self):
        self.open_trace()
        w = self.window
        w.toggle_play()
        w.timer.stop()  # Simulate delivery of a single-shot timeout.
        with patch.object(w, 'render_event', wraps=w.render_event) as render:
            w._tick()
        self.assertEqual(render.call_count, 1)
        self.assertTrue(w.timer.isSingleShot())
        self.assertTrue(w.timer.isActive())
        w.pause()
        self.assertFalse(w.timer.isActive())

    def test_final_review_hides_trials_until_explicitly_requested(self):
        self.reviewed_trace()
        w = self.window
        w.show_final_review.setChecked(True)
        for name in ('previous', 'proposed', 'accepted', 'centers'):
            if name in w.layers:
                self.assertFalse(w.layers[name].visible, name)
        w.show_trial_overlay.setChecked(True)
        self.assertTrue(w.layers['centers'].visible)
        self.assertIn('Final output', w.event_summary.text())
