"""CSV-first workflow through generation and the existing synchronized review."""
import csv
import time
import unittest
from unittest.mock import patch

from PyQt5 import QtTest, QtWidgets

import test_lineage_creator as fixtures


class LineageCreatorWorkflowTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.LineageCreatorTests.setUpClass.__func__)
    setUp = fixtures.LineageCreatorTests.setUp
    tearDown = fixtures.LineageCreatorTests.tearDown
    csv = fixtures.LineageCreatorTests.csv

    def wait_until(self, predicate, description):
        deadline = time.monotonic() + 20
        while not predicate() and time.monotonic() < deadline:
            QtTest.QTest.qWait(20)
        self.assertTrue(predicate(), description)

    def selected_csv(self, name, frames, *, trusted=False):
        target = self.csv(name, frames)
        with target.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = list(reader)
        for row in rows:
            frame = int(row["file"][1:4])
            serial = int(row["nodeId"][-1])
            row["file"] = str(self.files[frame - 1])
            row["manualLineageLinked"] = str(int(trusted))
            if trusted:
                row["name"] = row["nodeId"] = row["lineageRoot"] = f"founder{serial}"
                row["lineageColor"] = "#ff4020" if serial == 0 else "#20b8ff"
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return target

    def select_continuous(self):
        paths = (self.selected_csv("Pos1_trusted.csv", (1, 2), trusted=True),
                 self.selected_csv("Pos1_f3.csv", (3,)))
        self.page.select_files(paths)
        self.wait_until(lambda: self.page.generate_button.isEnabled(), "Continuous CSV selection did not become ready")
        return paths

    def generate_and_wait(self):
        with patch.object(QtWidgets.QMessageBox, "warning") as warning, \
                patch.object(QtWidgets.QMessageBox, "information"):
            self.page.generate_lineage()
            self.assertIsNotNone(self.page._progress_dialog)
            self.assertTrue(self.page._progress_dialog.isVisible())
            self.wait_until(lambda: self.page.editor._synced_review_window is not None
                            and self.page.flow is not None and not self.page.flow.running,
                            "Generation did not open synchronized review")
            review = self.page.editor._synced_review_window
            self.wait_until(lambda: all(pane.centers is not None for pane in review.panes),
                            "Both panes did not receive image and cell layers")
            warning.assert_not_called()
        return review

    def test_csv_selection_then_generate_automatically_opens_adjacent_real_tiff_views(self):
        editor = self.page.editor
        with patch.object(editor, "load_tiff_paths", wraps=editor.load_tiff_paths) as load:
            paths = self.select_continuous()
            load.assert_not_called()
            self.assertFalse(editor.volume_paths)
            self.assertEqual(self.page._selection.anchor_frame, 2)
            self.assertEqual(self.page._selection.frames, (1, 2, 3))
            self.assertEqual(len(self.page._matches), 1)
            self.assertEqual(self.page.file_list.topLevelItemCount(), 2)
        originals = {path: path.read_bytes() for path in paths}
        review = self.generate_and_wait()
        self.assertEqual([pane.frame_index for pane in review.panes], [1, 2])
        self.assertEqual(len(review.panes), 2)
        self.assertTrue(all(pane.image is not None for pane in review.panes))
        self.assertTrue(all(pane.viewer.dims.ndisplay == 3 for pane in review.panes))
        self.assertTrue(review.move_mode.isChecked())
        self.assertTrue(self.page._baseline.is_file())
        self.assertTrue(self.page._manifest.is_file())
        self.assertEqual(editor._output_dataset_short_name(), "Pos1")
        for path, original in originals.items():
            self.assertEqual(path.read_bytes(), original)

    def test_missing_gt_frame_is_reported_without_opening_images_or_enabling_generation(self):
        paths = (self.selected_csv("Pos1_f1.csv", (1,), trusted=True),
                 self.selected_csv("Pos1_f3.csv", (3,)))
        with patch.object(self.page.editor, "load_tiff_paths") as load, \
                patch.object(QtWidgets.QMessageBox, "warning"):
            self.page.select_files(paths)
            self.wait_until(lambda: self.page._selection is not None and self.page.choose_button.isEnabled(),
                            "CSV gap was not inspected")
            self.assertEqual(self.page._selection.gaps, (2,))
            self.assertFalse(self.page.generate_button.isEnabled())
            self.assertIn("Missing GT frames: 2", self.page.ready_hint.text())
            self.page.generate_lineage()
            load.assert_not_called()
        self.assertIsNone(self.page.editor._synced_review_window)

    def test_new_gapped_selection_preserves_previous_candidate_recovery(self):
        self.select_continuous()
        self.generate_and_wait()
        baseline = self.page._baseline
        original = baseline.read_bytes()
        manifest = self.page._manifest.read_bytes()
        paths = (self.selected_csv("replacement_Pos1_f1.csv", (1,), trusted=True),
                 self.selected_csv("replacement_Pos1_f3.csv", (3,)))
        with patch.object(QtWidgets.QMessageBox, "warning"):
            self.page.select_files(paths)
            self.wait_until(lambda: self.page._selection is not None and self.page._selection.gaps == (2,)
                            and self.page.choose_button.isEnabled(),
                            "New CSV selection was not checked")
        self.assertEqual(self.page._baseline, baseline)
        self.assertEqual(self.page.editor._gallery_result_source, baseline)
        self.assertEqual(baseline.read_bytes(), original)
        self.assertEqual(self.page._manifest.read_bytes(), manifest)

    def test_cancel_rejects_candidate_callback_queued_after_worker_has_finished(self):
        self.select_continuous()
        self.generate_and_wait()
        self.wait_until(lambda: not self.page._building, "Previous generation did not finish")
        baseline = self.page._baseline
        original = baseline.read_bytes()
        manifest = self.page._manifest.read_bytes()
        proposal = self.page.flow.proposal
        # Reproduce the event-loop ordering where computation has ended, but
        # its queued result slot has not run when the user presses Cancel.
        self.page._building = True
        self.page._cancelled = False
        self.page.cancel_generation()
        self.page.flow._candidate_ready(proposal)
        self.assertEqual(self.page._baseline, baseline)
        self.assertEqual(self.page.editor._gallery_result_source, baseline)
        self.assertEqual(baseline.read_bytes(), original)
        self.assertEqual(self.page._manifest.read_bytes(), manifest)

    def test_changed_csv_after_selection_stops_before_tiff_read(self):
        paths = self.select_continuous()
        source = paths[0]
        with source.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields, rows = reader.fieldnames, list(reader)
        rows[0]["x"] = str(float(rows[0]["x"]) + 1)
        with source.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with patch("celluniverse_napari_app.initial_state_tool.read_volume") as read, \
                patch.object(QtWidgets.QMessageBox, "warning"):
            self.page.generate_lineage()
            self.wait_until(lambda: not self.page._building and not self.page.flow.running
                            and self.page.choose_button.isEnabled(), "Changed CSV was not rejected")
            read.assert_not_called()
        self.assertIn("changed", self.page.selection_summary.text().casefold())
        self.assertFalse(self.page.editor.volume_paths)
        self.assertIsNone(self.page._baseline)
        self.assertFalse(self.page._manifest.exists())


if __name__ == "__main__":
    unittest.main()
