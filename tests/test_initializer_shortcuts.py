from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
import tifffile
from qtpy import QtCore, QtGui, QtTest, QtWidgets

from celluniverse_napari_app.editor.initial_state_tool import (
    InitialStateBuilder,
    NAPARI_CLIPBOARD_IMAGE_ACTION_ID,
)
from napari._qt.qt_viewer import QtViewer
from napari.components import ViewerModel
from napari.layers._source import layer_source


class InitializerShortcutTests(unittest.TestCase):
    def test_abnormal_shortcut_from_canvas_and_button_but_not_text_entry(self):
        from celluniverse_napari_app.editor.initial_state_tool import ManualCell
        self.editor.cells = [ManualCell('A', 1, 'mature', 1, 2, 3)]
        self.editor.selected_index = 0
        with patch.object(self.editor, 'label_review_objects') as label:
            for widget in (self.canvas, QtWidgets.QPushButton('Action', self.editor)):
                widget.show()
                widget.setFocus()
                self.app.processEvents()
                QtTest.QTest.keyClick(widget, QtCore.Qt.Key_Question, QtCore.Qt.ShiftModifier)
            self.assertEqual(label.call_count, 2)
            event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Slash, QtCore.Qt.ShiftModifier)
            self.assertTrue(self.editor.eventFilter(self.editor.windowHandle(), event))
            self.assertEqual(label.call_count, 3)
            field = QtWidgets.QLineEdit(self.editor)
            field.show()
            field.setFocus()
            self.app.processEvents()
            QtTest.QTest.keyClick(field, QtCore.Qt.Key_Question, QtCore.Qt.ShiftModifier)
            self.assertEqual(label.call_count, 3)

    def test_all_arrows_stay_on_frames_across_canvas_button_and_input_focus(self):
        self.editor.volume_paths = [Path("f1.tif"), Path("f2.tif")]
        with patch.object(self.editor, "step_sequence_forward") as forward, patch.object(self.editor, "step_sequence_backward") as backward:
            for widget in (self.canvas, QtWidgets.QPushButton("Link", self.editor),
                           QtWidgets.QLineEdit(self.editor), QtWidgets.QSpinBox(self.editor),
                           QtWidgets.QComboBox(self.editor)):
                widget.show()
                widget.setFocus()
                self.app.processEvents()
                for key in (QtCore.Qt.Key_Right, QtCore.Qt.Key_Left,
                            QtCore.Qt.Key_Down, QtCore.Qt.Key_Up):
                    QtTest.QTest.keyClick(widget, key)
            self.assertEqual(forward.call_count, 10)
            self.assertEqual(backward.call_count, 10)

    def test_macos_arrow_keypad_flag_does_not_disable_frame_navigation(self):
        self.editor.volume_paths = [Path("f1.tif"), Path("f2.tif")]
        button = QtWidgets.QPushButton("Link", self.editor)
        with patch.object(self.editor, "step_sequence_forward") as forward:
            QtTest.QTest.keyClick(button, QtCore.Qt.Key_Right, QtCore.Qt.KeypadModifier)
            self.assertEqual(forward.call_count, 1)

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="initializer_shortcut_test_")
        settings = QtCore.QSettings(
            str(Path(self.temporary.name) / "settings.ini"), QtCore.QSettings.IniFormat
        )
        self.editor = InitialStateBuilder(settings=settings)
        self.editor._close_approved = True
        self.editor._recovery_prompt_handled = True
        self.editor._initializer_recovery_path = lambda: Path(self.temporary.name) / "recovery.json"
        self.editor.volume = np.zeros((16, 32, 32), dtype=np.uint8)
        self.editor.volume_path = Path("/tmp/initializer_shortcut_test.tif")
        self.editor.napari_viewer = ViewerModel(ndisplay=3)
        self.editor._sync_napari_volume(force=False)
        self.canvas = QtWidgets.QWidget(self.editor)
        self.canvas.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.canvas.setGeometry(0, 0, 60, 60)
        self.editor.show()
        self.canvas.show()
        self.editor.activateWindow()
        self.canvas.setFocus()
        self.app.processEvents()
        self.actions: list[QtWidgets.QAction] = []

    def tearDown(self) -> None:
        for action in self.actions:
            self.canvas.removeAction(action)
            action.deleteLater()
        self.editor.close()
        self.editor.deleteLater()
        self.app.processEvents()
        self.temporary.cleanup()

    def clipboard_action(self) -> QtWidgets.QAction:
        # Actual app-model menu actions are application-owned singletons.
        action = QtWidgets.QAction(self.app)
        action.setObjectName(NAPARI_CLIPBOARD_IMAGE_ACTION_ID)
        action.setShortcuts([QtGui.QKeySequence("Ctrl+N"), QtGui.QKeySequence("Meta+N")])
        self.canvas.addAction(action)
        self.actions.append(action)
        return action

    def test_application_owned_clipboard_action_loses_every_shortcut(self) -> None:
        action = self.clipboard_action()
        unrelated = QtWidgets.QAction(self.app)
        unrelated.setShortcut(QtGui.QKeySequence("Ctrl+O"))
        self.actions.append(unrelated)
        self.assertNotIn(action, self.editor.findChildren(QtWidgets.QAction))

        self.editor._disable_napari_clipboard_image_shortcut()

        self.assertEqual(action.shortcuts(), [])
        self.assertFalse(unrelated.shortcut().isEmpty())

    def test_real_qt_dispatch_cannot_paste_clipboard_image_after_action_rebuild(self) -> None:
        image = QtGui.QImage(400, 250, QtGui.QImage.Format_RGB32)
        image.fill(QtCore.Qt.white)
        self.app.clipboard().setImage(image)
        action = self.clipboard_action()
        triggered: list[bool] = []

        def paste_real_napari_clipboard() -> None:
            triggered.append(True)
            QtViewer._image_from_clipboard(SimpleNamespace(viewer=self.editor.napari_viewer))

        action.triggered.connect(paste_real_napari_clipboard)
        # Reproduce the old failure through Qt's shortcut dispatcher, not by
        # calling the editor's KeyPress handler directly.
        self.app.removeEventFilter(self.editor)
        QtTest.QTest.keyClick(self.canvas, QtCore.Qt.Key_N, QtCore.Qt.ControlModifier)
        self.app.processEvents()
        self.assertEqual(len(triggered), 1)
        self.assertEqual(len(self.editor.cells), 0)
        self.assertEqual(sum(layer._type_string == "image" for layer in self.editor.napari_viewer.layers), 2)

        self.app.installEventFilter(self.editor)
        self.editor._embed_napari_window()
        self.assertEqual(sum(layer._type_string == "image" for layer in self.editor.napari_viewer.layers), 1)
        # Even an action recreated after embedding cannot beat ShortcutOverride.
        action.setShortcut(QtGui.QKeySequence("Ctrl+N"))
        QtTest.QTest.keyClick(self.canvas, QtCore.Qt.Key_N, QtCore.Qt.ControlModifier)
        self.app.processEvents()

        self.assertEqual(len(triggered), 1)
        self.assertEqual(len(self.editor.cells), 1)
        self.assertEqual(sum(layer._type_string == "image" for layer in self.editor.napari_viewer.layers), 1)
        self.assertFalse(self.editor.selected_cell.finalized)
        self.editor.delete_selected()
        self.assertEqual(len(self.editor.cells), 0)

    def test_override_does_not_create_cell_and_repeat_does_not_duplicate(self) -> None:
        for modifier in (QtCore.Qt.ControlModifier, QtCore.Qt.MetaModifier):
            before = len(self.editor.cells)
            override = QtGui.QKeyEvent(QtCore.QEvent.ShortcutOverride, QtCore.Qt.Key_N, modifier)
            override.ignore()
            self.app.sendEvent(self.canvas, override)
            self.assertTrue(override.isAccepted())
            self.assertEqual(len(self.editor.cells), before)
            self.app.sendEvent(self.canvas, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_N, modifier))
            self.app.sendEvent(self.canvas, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_N, modifier, "n", True, 2))
            self.assertEqual(len(self.editor.cells), before + 1)

    def test_new_cell_shortcut_does_not_claim_other_widgets_or_hidden_page(self) -> None:
        other = QtWidgets.QWidget()
        try:
            event = QtGui.QKeyEvent(QtCore.QEvent.ShortcutOverride, QtCore.Qt.Key_N, QtCore.Qt.ControlModifier)
            event.ignore()
            self.assertFalse(self.editor.eventFilter(other, event))
            self.assertFalse(event.isAccepted())
            self.editor.hide()
            self.assertFalse(self.editor.eventFilter(self.canvas, event))
            self.assertFalse(event.isAccepted())
            self.app.sendEvent(self.canvas, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_N, QtCore.Qt.ControlModifier))
            self.assertEqual(len(self.editor.cells), 0)
        finally:
            other.close()

    def test_embed_removes_old_screenshot_but_preserves_backed_and_3d_layers(self) -> None:
        viewer = self.editor.napari_viewer
        screenshot = viewer.add_image(np.full((80, 100, 3), 255, dtype=np.uint8), rgb=True, name="renamed screenshot")
        grayscale = viewer.add_image(np.ones((60, 90), dtype=np.uint8), name="Image")
        volume = viewer.add_image(np.ones((5, 6, 7), dtype=np.uint8), name="extra volume")
        with layer_source(path="/tmp/reference.png"):
            reference = viewer.add_image(np.zeros((60, 90), dtype=np.uint8), name="reference")
        points = viewer.add_points(np.array([[1.0, 2.0, 3.0]]))

        # Embedding runs whenever a new TIFF dataset replaces the volume.
        self.editor._embed_napari_window()

        self.assertNotIn(screenshot, viewer.layers)
        self.assertNotIn(grayscale, viewer.layers)
        self.assertIn(volume, viewer.layers)
        self.assertIn(reference, viewer.layers)
        self.assertIn(points, viewer.layers)
        self.assertIn(self.editor._napari_volume_layer_name, viewer.layers)

    def test_delayed_cleanup_does_not_delete_unrelated_new_volume(self) -> None:
        viewer = self.editor.napari_viewer
        earlier = viewer.add_image(np.zeros((6, 8), dtype=np.uint8), name="earlier")
        before = self.editor._napari_image_layer_ids()
        screenshot = viewer.add_image(np.zeros((8, 10), dtype=np.uint8), name="Image")
        volume = viewer.add_image(np.zeros((5, 6, 8), dtype=np.uint8), name="new volume")
        self.editor._remove_new_clipboard_image_layers(before)
        self.assertIn(earlier, viewer.layers)
        self.assertIn(volume, viewer.layers)
        self.assertNotIn(screenshot, viewer.layers)

    def test_dataset_switch_removes_plane_even_without_reembedding(self) -> None:
        self.editor.open_napari_adjuster = lambda: self.editor._sync_napari_volume(force=True)
        self.editor._save_current_recent_tiff_position = lambda: None
        self.editor._remember_recent_tiff_source = lambda: None
        for index in (1, 2):
            path = Path(self.temporary.name) / f"dataset_{index}.tif"
            tifffile.imwrite(path, np.zeros((5, 16, 16), dtype=np.uint8), photometric="minisblack")
            plane = self.editor.napari_viewer.add_image(np.ones((100, 200, 3), dtype=np.uint8), rgb=True)
            self.assertTrue(self.editor.load_tiff_paths([path], reset_voxel_calibration=True))
            self.assertNotIn(plane, self.editor.napari_viewer.layers)
            self.assertIn(self.editor._napari_volume_layer_name, self.editor.napari_viewer.layers)


if __name__ == "__main__":
    unittest.main()
