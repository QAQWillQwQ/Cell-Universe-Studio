"""Targeted UI checks: asynchronous candidate generation is not a GT mutation."""
import csv
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtTest, QtWidgets
from celluniverse_napari_app.tracking.auto_lineage_dialog import AutoLineageDialog
from celluniverse_napari_app.ui.theme import apply_theme
from celluniverse_napari_app.ui.visual_style import apply_visual_style


class EditorStub(QtWidgets.QWidget):
    lineageCreatorRequested = QtCore.pyqtSignal()

    def __init__(self, root):
        super().__init__()
        self.volume_paths = [root / f"t{i:03d}.tif" for i in range(1, 5)]
        self.output_dir = QtWidgets.QLineEdit(str(root))
        self.dirty = False
        self.loaded = []
        self.opened = []
        self._gallery_csv_sources = {}

    def _layer_scale(self):
        return (1., 1., 1.)

    def z_display_scale(self):
        return 1.

    def _output_dataset_short_name(self):
        return "test dataset"

    def _has_unsaved_initializer_changes(self):
        return self.dirty

    def load_gallery_result_cells_csv(self, path):
        self.loaded.append(path)
        self._gallery_csv_sources = {path: None}

    def set_sequence_index(self, index):
        self.index = index

    def open_synced_review(self, count):
        self.opened.append((self.index, count))


class AutoLineageDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.editor = EditorStub(self.root)
        self.dialog = AutoLineageDialog(self.editor)
        self.seed = self.write("seed.csv", [1, 2], "founder")
        self.later = self.write("later.csv", [3, 4], "detection")
        self.original = {p: p.read_bytes() for p in (self.seed, self.later)}

    def tearDown(self):
        if self.dialog.running:
            self.dialog._thread.requestInterruption()
            self.wait()
        self.dialog.close()
        self.dialog.deleteLater()
        self.editor.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.temp.cleanup()

    def write(self, name, frames, cell_name):
        target = self.root / name
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("file", "name", "x", "y", "z", "majorRadius", "bRadius", "minorRadius",
                                                       "nodeId", "parentId", "lineageRoot", "manualLineageLinked", "cellLabels"))
            writer.writeheader()
            for frame in frames:
                writer.writerow(dict(file=f"t{frame:03d}.tif", name=cell_name, x=10+frame*.1, y=10, z=3,
                                     majorRadius=4, bRadius=3, minorRadius=2, nodeId=cell_name,
                                     parentId="", lineageRoot=cell_name, manualLineageLinked=1 if frame < 3 else 0,
                                     cellLabels='["founder label"]' if frame < 3 else "[]"))
        return target

    def wait(self):
        deadline = time.monotonic() + 8
        while self.dialog.running and time.monotonic() < deadline:
            self.app.processEvents()
            QtTest.QTest.qWait(10)
        self.assertFalse(self.dialog.running)
        self.app.processEvents()

    def inspect(self, later=None):
        self.dialog.seed_path.setText(str(self.seed))
        item = QtWidgets.QListWidgetItem((later or self.later).name)
        item.setData(QtCore.Qt.UserRole, str(later or self.later))
        self.dialog.later_files.addItem(item)
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            self.dialog.inspect_inputs()
            self.wait()
            warning.assert_not_called()

    def candidate(self):
        self.inspect()
        # This fixture deliberately has CSVs but no image files. The real
        # Creator uses matched TIFFs and enables image evidence by default.
        self.dialog.use_images.setChecked(False)
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            self.dialog.generate()
            self.wait()
            warning.assert_not_called()
        self.assertIsNotNone(self.dialog.proposal)

    def test_async_pipeline_keeps_originals_and_editor_unchanged(self):
        self.candidate()
        self.assertEqual(self.dialog.anchor.value(), 2)
        self.assertEqual(self.dialog.review_tree.topLevelItemCount(), 2)
        self.assertTrue(self.dialog.export_button.isEnabled())
        self.assertEqual(self.editor.loaded, [])
        for path, before in self.original.items():
            self.assertEqual(path.read_bytes(), before)
        self.assertEqual(set(self.root.glob("*.csv")), set(self.original))
        self.assertIn("f2 -> f3", self.dialog.log.toPlainText())
        self.assertIn("Elapsed:", self.dialog.elapsed.text())

    def test_gap_blocks_generation_without_bridging(self):
        gap = self.write("gap.csv", [4], "detection")
        self.inspect(gap)
        self.assertEqual(self.dialog.prepared.gaps, (3,))
        self.assertFalse(self.dialog.generate_button.isEnabled())
        self.assertIn("Missing", self.dialog.status.text())

    def test_export_and_review_protect_unsaved_cells_and_require_viewing(self):
        self.candidate()
        with patch("celluniverse_napari_app.tracking.auto_lineage_dialog.choose_directory", return_value=str(self.root)):
            self.dialog.export_candidate()
        self.assertTrue(self.dialog.exported[0].is_file())
        self.assertFalse(self.dialog.export_button.isEnabled())
        row = self.dialog.review_tree.topLevelItem(0)
        row.setCheckState(0, QtCore.Qt.Checked)
        self.assertEqual(row.checkState(0), QtCore.Qt.Unchecked)
        self.editor.dirty = True
        with patch.object(QtWidgets.QMessageBox, "information"):
            self.dialog.open_selected_review()
        self.assertEqual(self.editor.loaded, [])
        self.editor.dirty = False
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            self.dialog.open_selected_review()
        self.assertEqual(self.editor.opened, [(1, 2)])
        row.setCheckState(0, QtCore.Qt.Checked)
        self.assertEqual(self.dialog.reviewed_frames, {3})
        self.dialog.save_review_checklist()
        self.assertTrue(list(self.root.glob("*.review_*.json")))

    def test_both_visual_styles_and_colors_preserve_parameters(self):
        original = self.dialog.option_widgets["solver_time_limit"].value()
        for color in ("dark", "light"):
            apply_theme(self.app, color)
            for style in ("minimal", "fancy"):
                apply_visual_style(self.app, style)
                self.assertEqual(self.dialog.option_widgets["solver_time_limit"].value(), original)
                self.assertFalse(self.dialog.grab().isNull())

    def test_main_linker_is_default_without_legacy_biological_gates(self):
        self.assertTrue(self.dialog.use_images.isChecked())
        self.assertNotIn("max_candidates_per_cell", self.dialog.option_widgets)
        self.assertNotIn("max_displacement_radii", self.dialog.option_widgets)
        self.assertNotIn("max_daughter_volume_ratio", self.dialog.option_widgets)
        self.candidate()
        self.assertEqual(self.dialog.proposal.summary["algorithm_id"], "fixed_geometry_main_v1")
        self.assertTrue(all(not cell.manual_lineage_linked
                            for frame, cells in self.dialog.proposal.cells_by_frame.items()
                            if frame > 2 for cell in cells))

    def test_finished_worker_slot_stays_owned_until_queued_cleanup(self):
        stopped = QtCore.QThread(self.dialog)
        self.dialog._thread = stopped
        self.assertFalse(stopped.isRunning())
        self.assertTrue(self.dialog.running)
        with patch.object(self.dialog, "_set_busy") as busy:
            self.dialog._start_job(lambda job: None, lambda result: None)
            busy.assert_not_called()
        self.assertIs(self.dialog._thread, stopped)
        self.dialog._finish_job_thread(stopped)
        self.assertFalse(self.dialog.running)

    def test_cancel_does_not_close_worker_or_write_results(self):
        def action(job):
            while not job.cancelled():
                time.sleep(.005)
            raise RuntimeError("Lineage cancelled")
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            self.dialog._start_job(action, lambda _result: None)
            self.dialog._cancel_or_close()
            self.wait()
            warning.assert_not_called()
        self.assertIsNone(self.dialog.proposal)
        self.assertFalse(self.dialog.running)

    def test_reopening_after_dataset_change_replaces_idle_snapshot(self):
        from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
        self.editor._auto_lineage_dialog = self.dialog
        self.editor.volume_paths = [self.root / "other" / f"t{i:03d}.tif" for i in range(1, 5)]
        old = self.dialog
        InitialStateBuilder.open_auto_lineage(self.editor)
        self.dialog = self.editor._auto_lineage_dialog
        self.assertIsNot(self.dialog, old)
        self.assertEqual(self.dialog.volume_paths, tuple(self.editor.volume_paths))

    def test_review_receipt_uses_explicitly_selected_save_as_csv(self):
        self.candidate()
        with patch("celluniverse_napari_app.tracking.auto_lineage_dialog.choose_directory", return_value=str(self.root)):
            self.dialog.export_candidate()
        corrected = self.root / "saved corrections.csv"
        corrected.write_bytes(self.dialog.exported[0].read_bytes())
        self.dialog._opened_review = True
        self.editor._gallery_csv_sources = {corrected: None}
        with patch("celluniverse_napari_app.tracking.auto_lineage_dialog.choose_open_file", return_value=str(corrected)):
            self.dialog.save_review_checklist()
        self.assertEqual(Path(self.dialog.exported[0]).resolve(), corrected.resolve())
        self.assertTrue(list(self.root.glob("saved corrections.review_*.json")))
