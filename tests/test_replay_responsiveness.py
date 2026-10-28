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
