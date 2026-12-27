from __future__ import annotations

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtWidgets
from vispy.util.event import EventEmitter
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
from celluniverse_napari_app.ui.native_glass import apply_macos_vibrancy
from celluniverse_napari_app.runtime.render_diagnostics import RenderDiagnostics


class FakeCanvasWidget(QtWidgets.QWidget):
    frameSwapped = QtCore.pyqtSignal()


class RenderDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_overlay_refresh_never_creates_native_surfaces(self):
        with tempfile.TemporaryDirectory() as folder:
            editor = InitialStateBuilder(settings=QtCore.QSettings(folder + "/settings.ini", QtCore.QSettings.IniFormat))
            editor._close_approved = True
            editor._recovery_prompt_handled = True
            try:
                # Recent files and transport controls retain their own style.
                # This guard covers surfaces over the scientific canvas only.
                panels = [editor.voxel_display_panel,
                          editor.dataset_display_panel, editor.sequence_controls]
                with patch("celluniverse_napari_app.ui.native_glass._load_bridge") as bridge:
                    for panel in panels:
                        self.assertTrue(panel.property("qtCanvasOverlay"))
                        self.assertFalse(panel.testAttribute(QtCore.Qt.WA_NativeWindow))
                        self.assertFalse(panel.testAttribute(QtCore.Qt.WA_TranslucentBackground))
                        self.assertEqual(apply_macos_vibrancy(panel), 0)
                    for _ in range(3):
                        editor.prepare_native_glass_before_show()
                        editor.refresh_native_glass_materials()
                        editor.synchronize_native_glass_after_show()
                        self.app.processEvents()
                    bridge.assert_not_called()
                for panel in panels:
                    self.assertFalse(panel.testAttribute(QtCore.Qt.WA_NativeWindow))
                self.assertFalse(editor.viewer_host.testAttribute(QtCore.Qt.WA_NativeWindow))
                if os.sys.platform == "darwin":
                    self.assertIsNone(editor.dataset_display_panel.graphicsEffect())
                    self.assertIsNone(editor.voxel_display_panel.graphicsEffect())
            finally:
                editor.close()
                editor.deleteLater()

    def test_probe_distinguishes_paint_draw_swap_and_does_not_force_native_handle(self):
        native = FakeCanvasWidget()
        draw = EventEmitter(type="draw")
        messages = []
        state = {"requested": 7, "loaded": 6, "step": [6, 0, 0, 0]}
        probe = RenderDiagnostics(native, lambda: dict(state), messages.append)
        canvas = SimpleNamespace(native=native, events=SimpleNamespace(draw=draw))
        try:
            probe.bind(canvas)
            probe.bind(canvas)  # Must not count each draw twice.
            probe.request("frame-request")
            probe.eventFilter(native, QtCore.QEvent(QtCore.QEvent.Paint))
            probe.report()
            stalled = json.loads(messages[-1].split(" ", 1)[1])
            self.assertEqual(stalled["since_request"], dict(paint=1, resize=0, draw=0, swap=0))
            self.assertEqual(stalled["loaded"], 6)
            probe.request("frame-loaded")
            state["loaded"] = 7
            draw()
            native.frameSwapped.emit()
            probe.report()
            rendered = json.loads(messages[-1].split(" ", 1)[1])
            self.assertEqual(rendered["since_request"]["draw"], 1)
            self.assertEqual(rendered["since_request"]["swap"], 1)
            self.assertFalse(native.testAttribute(QtCore.Qt.WA_NativeWindow))
            probe.unbind()
            draw()
            native.frameSwapped.emit()
            self.assertEqual(probe._counts["draw"], 1)
            self.assertEqual(probe._counts["swap"], 1)
            self.assertFalse(probe._timer.isActive())
        finally:
            probe.unbind()
            native.deleteLater()

    def test_frame_bursts_coalesce_without_polling(self):
        owner = QtCore.QObject()
        messages = []
        probe = RenderDiagnostics(owner, lambda: {}, messages.append)
        for _ in range(100):
            probe.request("frame-request")
        self.assertTrue(probe._timer.isSingleShot())
        self.assertEqual(messages, [])
        probe.report()
        self.assertEqual(len(messages), 1)
        self.assertFalse(probe._timer.isActive())
        owner.deleteLater()

    def test_render_burst_times_first_events_from_first_request_and_resets(self):
        owner = QtCore.QObject()
        messages = []
        probe = RenderDiagnostics(owner, lambda: {}, messages.append)
        with patch('celluniverse_napari_app.runtime.render_diagnostics.time.perf_counter',
                   side_effect=[1., 1.04, 1.05, 1.07, 2.]):
            probe.request('canvas-exposed')
            probe.request('frame-loaded')
            probe._drawn()
            probe._swapped()
            probe._drawn()
            probe.report()
            probe.request('frame-request')
            probe.report()
        state, pending = [json.loads(message.split(' ', 1)[1]) for message in messages]
        self.assertEqual(state['instance'], hex(id(owner)))
        self.assertEqual(state['first_request'], 'canvas-exposed')
        self.assertEqual(state['reason'], 'frame-loaded')
        self.assertAlmostEqual(state['first_draw_ms'], 40.)
        self.assertAlmostEqual(state['first_swap_ms'], 50.)
        self.assertIsNone(pending['first_draw_ms'])
        self.assertIsNone(pending['first_swap_ms'])
        owner.deleteLater()

    def test_napari_scene_events_and_default_sink_reach_session_log(self):
        native = FakeCanvasWidget()
        draw = EventEmitter(type="draw")
        scene = SimpleNamespace(events=SimpleNamespace(draw=draw), _update_pending=True)
        wrapper = SimpleNamespace(native=native, _scene_canvas=scene)
        probe = RenderDiagnostics(native, lambda: {"loaded": 81})
        try:
            with patch("celluniverse_napari_app.runtime.render_diagnostics.record_event") as record:
                probe.bind(wrapper)
                probe.request("canvas-exposed")
                draw()
                native.frameSwapped.emit()
                probe.report()
                event, = record.call_args.args
                self.assertEqual(event, "render_state")
                state = record.call_args.kwargs
                self.assertEqual(state["loaded"], 81)
                self.assertEqual(state["since_request"]["draw"], 1)
                self.assertEqual(state["since_request"]["swap"], 1)
                self.assertTrue(state["scene"]["draw_signal"])
        finally:
            probe.unbind()
            native.deleteLater()


class InteractionTimingTests(unittest.TestCase):
    def test_idle_intervals_are_excluded_and_slow_input_wait_is_retained(self):
        from celluniverse_napari_app.runtime.render_diagnostics import InteractionTimings
        metric = InteractionTimings()
        metric.presented(10., 'draw', .01)
        self.assertFalse(metric.take(10.)['operations'])
        metric.input(20., 'pointer_gesture')
        metric.presented(20.1, 'draw', .08)
        metric.presented(20.12, 'swap')
        metric.input(20.13, 'pointer_gesture')
        metric.presented(20.2, 'draw', .02)
        first = metric.take(20.3)
        self.assertAlmostEqual(first['input_to_next_draw_ms']['max'], 100.)
        self.assertAlmostEqual(first['input_to_next_swap_ms']['max'], 120.)
        self.assertAlmostEqual(first['draw_interval_ms']['max'], 100.)
        # A delayed draw still diagnoses a stalled gesture even after input ends.
        metric.input(30., 'ellipsoid_edit')
        metric.presented(31., 'draw', .7)
        last = metric.take(31.1)
        self.assertNotIn('draw_interval_ms', last)
        self.assertAlmostEqual(last['input_to_next_draw_ms']['max'], 1000.)
        self.assertAlmostEqual(last['draw_ms']['max'], 700.)

    def test_samples_are_bounded_and_report_flushes_without_polling_idle(self):
        from celluniverse_napari_app.runtime.render_diagnostics import InteractionTimings
        metric = InteractionTimings()
        for i in range(1000):
            now = i * .01
            metric.input(now, 'ellipsoid_edit')
            metric.presented(now + .005, 'draw', .004)
        self.assertEqual(len(metric.samples['draw_ms']), 256)
        self.assertEqual(metric.take(10.)['draw_ms']['samples'], 256)
        self.assertNotIn('draw_ms', metric.take(10.1))
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        owner = QtCore.QObject()
        probe = RenderDiagnostics(owner, lambda: {})
        try:
            with patch('celluniverse_napari_app.runtime.render_diagnostics.time.perf_counter', return_value=0.):
                probe.note_interaction('pointer_gesture')
            with patch('celluniverse_napari_app.runtime.render_diagnostics.time.perf_counter', return_value=2.), \
                    patch('celluniverse_napari_app.runtime.render_diagnostics.record_event') as record, \
                    patch('celluniverse_napari_app.runtime.runtime_diagnostics.resource_snapshot', return_value={'age_seconds': 1.}):
                probe._interaction_timer.stop()
                probe.report_interaction()
                self.assertEqual(record.call_args.args, ('interaction_render_timing',))
                self.assertEqual(record.call_args.kwargs['resources']['age_seconds'], 1.)
                self.assertEqual(record.call_args.kwargs['summary']['awaiting_draw_ms'], 2000.)
                self.assertFalse(probe._interaction_timer.isActive())
        finally:
            probe.unbind()
            owner.deleteLater()
