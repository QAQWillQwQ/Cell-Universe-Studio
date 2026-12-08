import os
from unittest.mock import Mock
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtWidgets, sip
# Prepare the same isolated Napari theme cache as the editor regression tests.
# Napari otherwise writes its imported SVG themes into the user's cache.
from celluniverse_napari_app.editor import initial_state_tool as _editor_runtime
from napari._vispy.canvas import VispyCanvas
from vispy.scene import SceneCanvas

from celluniverse_napari_app.runtime.canvas_refresh import (
    request_canvas_redraw,
    resolve_scene_canvas,
)


class CountingWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.updates = 0

    def update(self):
        self.updates += 1


class CanvasRefreshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.native = CountingWidget()
        # Use installed SceneCanvas.update itself, with no GL context, scene
        # construction, shader, or actual painting involved.
        self.scene = object.__new__(SceneCanvas)
        self.backend_calls = 0

        def backend_update():
            self.backend_calls += 1

        self.backend = SimpleNamespace(
            _vispy_canvas=self.scene,
            _vispy_update=backend_update,
            _vispy_get_native_canvas=lambda: self.native,
        )
        self.scene._backend = self.backend
        self.scene._drawing = False
        self.scene._update_pending = False
        self.scene._closed = False
        self.wrapper = object.__new__(VispyCanvas)
        self.wrapper._scene_canvas = self.scene

    def tearDown(self):
        self.scene._closed = True
        if not sip.isdeleted(self.native):
            self.native.close()
            self.native.deleteLater()

    def test_reexposing_tab_invalidates_only_visible_canvas_and_restores_size(self):
        from PyQt5 import QtCore
        canvas = Mock(spec=QtWidgets.QOpenGLWidget)
        size = QtCore.QSize(1200, 800)
        canvas.size.return_value = size
        editor = Mock()
        editor._canvas_refresh_closed = False
        editor._live_napari_canvas.return_value = canvas
        restore = _editor_runtime.InitialStateBuilder._restore_tab_canvas
        editor.isVisible.return_value = False
        restore(editor)
        canvas.resize.assert_not_called()
        editor.isVisible.return_value = True
        canvas.isVisible.return_value = True
        restore(editor)
        self.assertEqual([call.args for call in canvas.resize.call_args_list],
                         [(1199, 800), (size,)])
        canvas.update.assert_called_once()
        editor.window().resize.assert_not_called()

    def test_real_napari_wrapper_resolves_and_schedules_real_scene(self):
        self.assertFalse(hasattr(self.wrapper, "update"))
        self.assertIs(resolve_scene_canvas(self.wrapper), self.scene)
        self.assertTrue(request_canvas_redraw(self.wrapper))
        self.assertEqual(self.backend_calls, 1)
        self.assertEqual(self.native.updates, 1)

    def test_legacy_canvas_keeps_ordinary_scene_coalescing(self):
        self.assertIs(resolve_scene_canvas(self.scene), self.scene)
        self.assertTrue(request_canvas_redraw(self.scene))
        self.assertTrue(self.scene._update_pending)
        self.assertTrue(request_canvas_redraw(self.scene))
        self.assertEqual(self.backend_calls, 1)
        self.assertEqual(self.native.updates, 2)

    def test_resume_reschedules_missed_paint_without_mutating_pending_flag(self):
        self.scene.update()
        self.assertEqual(self.backend_calls, 1)
        self.assertTrue(self.scene._update_pending)
        # Reproduce the installed scheduler's stuck state after a missed paint.
        self.scene.update()
        self.assertEqual(self.backend_calls, 1)
        self.assertTrue(request_canvas_redraw(self.wrapper, resume=True))
        self.assertEqual(self.backend_calls, 2)
        self.assertTrue(self.scene._update_pending)
        self.assertFalse(self.scene._drawing)
        self.assertEqual(self.native.updates, 1)

    def test_deleted_native_or_backend_cannot_schedule_a_redraw(self):
        sip.delete(self.native)
        self.assertFalse(request_canvas_redraw(self.wrapper))
        self.assertEqual(self.backend_calls, 0)
        self.native = CountingWidget()
        deleted_backend = QtWidgets.QWidget()
        sip.delete(deleted_backend)
        self.scene._backend = deleted_backend
        self.assertFalse(request_canvas_redraw(self.scene, self.native, resume=True))
        self.assertEqual(self.native.updates, 0)

    def test_closed_detached_and_update_disabled_canvases_are_rejected(self):
        self.scene._closed = True
        self.assertFalse(request_canvas_redraw(self.wrapper, resume=True))
        self.scene._closed = False
        self.backend._vispy_canvas = None
        self.assertFalse(request_canvas_redraw(self.wrapper, resume=True))
        self.backend._vispy_canvas = self.scene
        self.native.setUpdatesEnabled(False)
        self.assertFalse(request_canvas_redraw(self.wrapper, resume=True))
        self.assertEqual(self.backend_calls, 0)
        self.assertEqual(self.native.updates, 0)

    def test_resume_preserves_legacy_public_update_when_not_a_vispy_canvas(self):
        calls = []
        legacy = SimpleNamespace(update=lambda: calls.append("update"))
        self.assertTrue(request_canvas_redraw(legacy, self.native, resume=True))
        self.assertEqual(calls, ["update"])
        self.assertEqual(self.native.updates, 1)
        self.assertIsNone(resolve_scene_canvas(None))
        self.assertFalse(request_canvas_redraw(None))


if __name__ == "__main__":
    unittest.main()
