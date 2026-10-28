"""Generated lineages save the complete reviewed range under its dataset name."""
import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")
os.environ.setdefault("CELL_GENESIS_DISABLE_GLASS", "1")

import numpy as np
import tifffile
from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.tracking.lineage_creator import LineageWorkspaceEditor
from celluniverse_napari_app.tracking.auto_lineage import propose_lineage
from celluniverse_napari_app.tracking.auto_lineage_io import export_proposal, load_selection
from celluniverse_napari_app.annotations.csv_save_confirmation import CsvSaveConfirmation


class LineageCreatorSaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("CELL_GENESIS_TEST_ROOT"))
        self.root = Path(self.temp.name).resolve()
        self.env = patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")})
        self.env.start()
        self.editor = LineageWorkspaceEditor(settings=QtCore.QSettings(str(self.root / "settings.ini"), QtCore.QSettings.IniFormat))
        self.editor.volume_source_path = self.root / "pos1"
        self.editor.volume_paths = [self.root / f"t{i:03d}.tif" for i in range(1, 32)]
        self.editor.volume = np.zeros((8, 32, 32), dtype=np.uint16)
        self.editor._sequence_shape = self.editor.volume.shape
        for control in (self.editor.voxel_z, self.editor.voxel_y, self.editor.voxel_x):
            with QtCore.QSignalBlocker(control):
                control.setValue(1)
        self.sheet = None

    def tearDown(self):
        if self.sheet is not None:
            self.sheet.reject()
            self.sheet.deleteLater()
        self.editor._close_approved = True
        self.editor._recovery_autosave_timer.stop()
        inventory = getattr(self.editor, "_gt_inventory", None)
        if inventory:
            inventory.timer.stop()
            inventory.watcher.blockSignals(True)
        self.editor.close()
        self.app.processEvents()
        self.editor.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.env.stop()
        self.temp.cleanup()

    def test_dataset_name_override_is_safe_and_does_not_change_other_workspaces(self):
        self.assertEqual(self.editor._output_dataset_short_name(), "pos1")
        self.editor._lineage_dataset_name = "Pos1"
        self.assertEqual(self.editor._output_dataset_short_name(), "Pos1")
        self.editor._lineage_dataset_name = "Pos1/../bad:name\n"
        self.assertEqual(self.editor._output_dataset_short_name(), "Pos1_.._bad_name_")
        self.editor._lineage_dataset_name = ""
        self.assertEqual(self.editor._output_dataset_short_name(), "pos1")

    def test_review_save_contains_seed_and_all_later_frames_without_changing_sources(self):
        for path in self.editor.volume_paths:
            tifffile.imwrite(path, self.editor.volume, photometric="minisblack")
        paths = []
        for frames in (range(1, 16), *(range(i, i + 1) for i in range(16, 32))):
            target = self.root / f"pos1_f{frames.start}.csv"
            rows = []
            for frame in frames:
                for serial in range(2):
                    node = f"founder{serial}" if frame <= 15 else f"detection{frame}_{serial}"
                    rows.append(dict(file=f"t{frame:03d}.tif", name=node, x=6 + serial*12 + frame*.01,
                        y=8 + serial*8, z=4, aRadius=3, bRadius=2, cRadius=2,
                        nodeId=node, parentId="", lineageRoot=node,
                        lineageColor=("#ff4020" if serial == 0 else "#20b8ff") if frame <= 15 else "",
                        manualLineageLinked=int(frame <= 15)))
            with target.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            paths.append(target)
        originals = {path: path.read_bytes() for path in paths}
        prepared = load_selection(paths, self.editor.volume_paths, 1, (1, 1, 1), "Pos1")
        proposal = propose_lineage(prepared.cells_by_frame, anchor_frame=15)
        private = self.root / "candidate"
        private.mkdir()
        baseline, _report = export_proposal(prepared, proposal, private)
        baseline_bytes = baseline.read_bytes()
        self.editor.private_root = private
        self.editor._lineage_dataset_name = "Pos1"
        self.editor.load_gallery_result_cells_csv(baseline)
        self.editor._manual_lineage_mode = self.editor._gallery_lineage_editable = True
        self.editor.set_sequence_index(15)
        self.editor.output_dir.setText(str(self.root / "saved"))
        with patch.object(self.editor, "_multi_frame_save_timestamp", return_value="20261024_101112"):
            self.sheet = CsvSaveConfirmation(self.editor)
        self.assertEqual(self.sheet.indices, set(range(31)))
        self.assertEqual(self.sheet.filename_edit.text(), "🎞️f1~31✅Pos1_Lineage_20261024_101112.csv")
        self.assertTrue(self.sheet.read_only)
        target = self.sheet._target()
        with patch.object(QtWidgets.QMessageBox, "information"), patch.object(QtWidgets.QMessageBox, "warning") as warning:
            self.sheet.save_button.click()
            warning.assert_not_called()
        with target.open(newline="", encoding="utf-8-sig") as handle:
            saved = list(csv.DictReader(handle))
        self.assertEqual(len(saved), 62)
        self.assertEqual({row["file"] for row in saved}, {path.name for path in self.editor.volume_paths})
        self.assertEqual(baseline.read_bytes(), baseline_bytes)
        for source, original in originals.items():
            self.assertEqual(source.read_bytes(), original)
        self.assertFalse(self.editor._has_unsaved_initializer_changes())


if __name__ == "__main__":
    unittest.main()
