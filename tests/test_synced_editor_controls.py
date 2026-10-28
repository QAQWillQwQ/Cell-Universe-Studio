from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from qtpy import QtCore, QtGui, QtTest, QtWidgets

from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, NewViewerToolButton
from celluniverse_napari_app.tracking.manual_lineage import initialize_roots


class PlusButtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.interval = self.app.doubleClickInterval()
        self.app.setDoubleClickInterval(30)
        self.button = NewViewerToolButton()
        self.button.setMenu(QtWidgets.QMenu(self.button))
        self.button.menu().addAction("2 synchronized views")
        self.single = QtTest.QSignalSpy(self.button.clicked)
        self.double = QtTest.QSignalSpy(self.button.doubleClicked)

    def tearDown(self):
        self.button.menu().close()
        self.button.close()
        self.button.deleteLater()
        self.app.setDoubleClickInterval(self.interval)
        self.app.processEvents()

    def test_single_click_opens_choices_once_after_double_click_window(self):
        QtTest.QTest.mouseClick(self.button, QtCore.Qt.LeftButton)
        self.assertEqual(len(self.single), 0)
        QtTest.QTest.qWait(60)
        self.assertEqual((len(self.single), len(self.double)), (1, 0))
        self.assertTrue(self.button.menu().isVisible())

    def test_double_click_only_opens_independent_window(self):
        QtTest.QTest.mouseClick(self.button, QtCore.Qt.LeftButton)
        QtTest.QTest.mouseDClick(self.button, QtCore.Qt.LeftButton)
        QtTest.QTest.mouseRelease(self.button, QtCore.Qt.LeftButton)
        QtTest.QTest.qWait(60)
        self.assertEqual((len(self.single), len(self.double)), (0, 1))
        self.assertFalse(self.button.menu().isVisible())

    def test_keyboard_activation_opens_menu_without_new_window(self):
        self.button.click()
        self.assertEqual((len(self.single), len(self.double)), (1, 0))
        self.assertTrue(self.button.menu().isVisible())


class SyncedEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.env = patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")})
        self.env.start()
        self.editor = InitialStateBuilder(settings=QtCore.QSettings(str(self.root / "ui.ini"), QtCore.QSettings.IniFormat))
        self.editor.volume_paths = [Path("SPIMA_t001.tif"), Path("SPIMA_t001_left_half.tif"), Path("SPIMA_t002.tif"), Path("SPIMA_t004.tif")]
        self.editor.volume = np.zeros((12, 16, 16), dtype=np.uint8)
        self.editor._sequence_shape = self.editor.volume.shape
        self.source = self.root / "cells.csv"
        self.source.write_text("file,name,x,y,z,aRadius,bRadius,cRadius\n"
                               "t001.tif,SPIMA_t001_cell_001,4,5,3,2,2,1\n"
                               "t002.tif,SPIMA_t002_cell_001,4,5,3,2,2,1\n"
                               "t002.tif,SPIMA_t002_cell_002,7,5,3,2,2,1\n"
                               "t004.tif,SPIMA_t004_cell_001,4,5,3,2,2,1\n", encoding="utf-8")
        self.editor.load_gallery_result_cells_csv(self.source)
        initialize_roots(self.editor._sequence_editable_cells_by_index)

    def tearDown(self):
        self.editor._close_approved = True
        self.editor.close()
        self.editor.deleteLater()
        self.app.processEvents()
        self.env.stop()
        self.temp.cleanup()

    def test_adjacent_complete_frames_ignore_auxiliary_crop_and_undo(self):
        before = self.editor._sequence_editable_cells_by_index[2][0].name
        result = self.editor.synced_review_link(0, 0, 2, [0, 1])
        self.assertTrue(result.changed)
        mother = self.editor._sequence_editable_cells_by_index[0][0]
        children = self.editor._sequence_editable_cells_by_index[2]
        self.assertEqual([cell.name for cell in children], [mother.name + "0", mother.name + "1"])
        self.assertTrue(all(cell.manual_lineage_linked for cell in [mother] + children))
        self.assertEqual({index for index, _ in result.changed_cells}, {0, 2})
        self.editor.undo_synced_review_link()
        self.assertEqual(self.editor._sequence_editable_cells_by_index[2][0].name, before)

    def test_missing_numeric_frame_rejected_without_changes_or_undo_entry(self):
        before = self.editor._initializer_recovery_payload()
        with self.assertRaisesRegex(ValueError, "adjacent TIFF"):
            self.editor.synced_review_link(2, 0, 3, [0])
        self.assertEqual(self.editor._initializer_recovery_payload(), before)

    def test_continuation_age_uses_tiff_frame_not_crop_index(self):
        self.editor.synced_review_link(0, 0, 2, [0])
        mother = self.editor._sequence_editable_cells_by_index[0][0]
        child = self.editor._sequence_editable_cells_by_index[2][0]
        self.assertEqual((mother.lineage_age, child.lineage_age), (1, 2))
        self.assertEqual((mother.lineage_cell_type, child.lineage_cell_type), ("Mature cell", "Mature cell"))

    def test_review_escape_and_ctrl_n_never_reach_hidden_editor(self):
        window = QtWidgets.QWidget()
        self.editor._synced_review_window = window
        self.editor._workspace_fullscreen = True
        child = QtWidgets.QWidget(window)
        with patch.object(self.editor, "set_workspace_fullscreen") as fullscreen, patch.object(self.editor, "_handle_edit_key") as edit:
            for key, modifier in ((QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier), (QtCore.Qt.Key_N, QtCore.Qt.ControlModifier)):
                self.editor.eventFilter(child, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, modifier))
            fullscreen.assert_not_called()
            edit.assert_not_called()
        self.editor._workspace_fullscreen = False
        self.editor._synced_review_window = None
        window.close()

    def test_deleting_last_cells_can_save_empty_merged_file(self):
        original = self.source.read_bytes()
        for cells in self.editor._sequence_editable_cells_by_index.values():
            self.editor._gallery_deleted_source_rows.update(cell.source_csv_row for cell in cells)
            cells.clear()
        self.editor.cells = []
        target = self.root / "empty.csv"
        self.editor._manual_lineage_mode = True
        with patch.object(self.editor, "_ask_csv_save_action", side_effect=[QtWidgets.QMessageBox.Yes, QtWidgets.QMessageBox.No]), patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "critical") as error, patch("celluniverse_napari_app.editor.initial_state_tool.choose_save_file", return_value=str(target)):
            self.editor.save_synced_review_csv()
            error.assert_not_called()
        self.assertTrue(target.exists())
        # A source with disconnected frame runs cannot be partially adopted:
        # export remains safe while the full editing session stays open.
        self.assertEqual(list(self.editor._gallery_csv_sources), [self.source])
        self.assertEqual(self.source.read_bytes(), original)
        self.assertTrue(self.editor._gallery_deleted_source_rows)
        self.assertFalse(self.editor.cells)


if __name__ == "__main__":
    unittest.main()
