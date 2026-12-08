import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtTest, QtWidgets, sip
# Prepare the same isolated Napari theme cache as the editor regression tests.
# Napari otherwise writes its imported SVG themes into the user's cache.
from celluniverse_napari_app.editor import initial_state_tool as _editor_runtime
from napari._vispy.canvas import VispyCanvas
from vispy.scene import SceneCanvas

from celluniverse_napari_app.runtime.canvas_refresh import (
    _window_backing_store,
    request_canvas_redraw,
    resolve_scene_canvas,
    restore_tab_presentation,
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

    def make_window(self):
        window = QtWidgets.QStackedWidget()
        for color in ("red", "blue"):
            page = QtWidgets.QLabel()
            page.setStyleSheet(f"background-color: {color};")
            window.addWidget(page)
        window.resize(360, 240)
        window.show()
        self.app.processEvents()
        self.addCleanup(window.close)
        return window

    def test_switch_recomposes_window_and_preserves_later_user_resize(self):
        window = self.make_window()
        original = window.size()
        for index in (1, 0, 1):
            window.setCurrentIndex(index)
            self.assertEqual(restore_tab_presentation(window.currentWidget()), "window-resize")
            self.assertNotEqual(window.windowHandle().size(), original)
            self.assertEqual(restore_tab_presentation(window.widget(1 - index)), "inactive")
            QtTest.QTest.qWait(65)
            self.assertEqual(window.windowHandle().size(), original)
            if self.app.platformName() == "offscreen":
                # Read the composed test window without invoking QWidget.grab(),
                # which would trigger a new paint and hide a stale frame.
                image = window.screen().grabWindow(int(window.winId())).toImage()
                self.assertEqual(image.pixelColor(10, 10).name(), ("#ff0000", "#0000ff")[index])
        restore_tab_presentation(window.currentWidget())
        window.setCurrentIndex(1 - window.currentIndex())
        self.assertEqual(restore_tab_presentation(window.currentWidget()), "pending")
        user_size = QtCore.QSize(420, 280)
        window.resize(user_size)
        QtTest.QTest.qWait(65)
        self.assertEqual(window.size(), user_size)

    def test_return_updates_the_visible_datasets_existing_native_host(self):
        window = QtWidgets.QStackedWidget()
        pages = []
        for _ in range(2):
            page = QtWidgets.QWidget()
            layout = QtWidgets.QHBoxLayout(page)
            control = QtWidgets.QWidget()
            control.setAttribute(QtCore.Qt.WA_NativeWindow)
            layout.addWidget(control)
            workspace = QtWidgets.QWidget()
            layout.addWidget(workspace)
            canvas = QtWidgets.QWidget()
            QtWidgets.QVBoxLayout(workspace).addWidget(canvas)
            window.addWidget(page)
            pages.append((workspace, canvas))
        window.show()
        self.addCleanup(window.close)
        self.app.processEvents()
        for index in (1, 0, 1):
            window.setCurrentIndex(index)
            workspace, canvas = pages[index]
            self.assertIs(canvas.nativeParentWidget(), workspace)
            self.assertIsNone(canvas.windowHandle())
            handle = workspace.windowHandle()
            with patch.object(handle, "requestUpdate", wraps=handle.requestUpdate) as present:
                restore_tab_presentation(canvas)
                present.assert_called_once_with()
            self.assertIsNone(canvas.windowHandle())
        QtTest.QTest.qWait(65)

    @unittest.skipUnless(sys.platform == "darwin", "macOS Qt backing store")
    def test_fullscreen_and_maximized_recompose_without_changing_geometry(self):
        window = self.make_window()
        for show in (window.showFullScreen, window.showMaximized):
            show()
            self.app.processEvents()
            original, state = window.geometry(), window.windowState()
            window.setCurrentIndex(1 - window.currentIndex())
            store = _window_backing_store(window)
            self.assertEqual(restore_tab_presentation(window.currentWidget()), "backing-store")
            self.assertEqual(store.size(), QtCore.QSize(1, 1))
            self.app.processEvents()
            self.assertEqual(store.size(), window.size())
            self.assertEqual((window.geometry(), window.windowState()), (original, state))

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
