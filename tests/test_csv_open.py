from __future__ import annotations

import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from celluniverse_napari_app.datasets.dataset_gallery import DATASET_SETTINGS_KEY, DatasetRecord
from celluniverse_napari_app.editor.csv_open import (
    RECENT_CSV_SETTINGS_KEY, _manual_tiff_match, csv_inputs_from_mime,
    open_csv_annotation, recent_csv_entries, remember_csv_annotation,
    resolve_csv_dataset,
)
from celluniverse_napari_app.tracking.lineage_selection import inspect_csv_selection


class Settings:
    def __init__(self, records=()):
        self.data = {DATASET_SETTINGS_KEY: json.dumps([asdict(record) for record in records])}

    def value(self, key, default=None):
        return self.data.get(key, default)

    def setValue(self, key, value):
        self.data[key] = value

    def sync(self):
        pass


class Editor:
    def __init__(self, settings=None):
        self.settings = settings or Settings()
        self.volume_paths = ()
        self.volume_source_path = None
        self.current_volume_index = 0
        self._gallery_csv_sources = {}
        self.calls = []
        self.allow_replace = True
        self.import_count = None
        self.scale = 12.0

    def z_display_scale(self):
        return self.scale

    def load_tiff_paths(self, paths, *, source_path, reset_voxel_calibration, background_io=False, load_progress=None):
        self.calls.append(("images", reset_voxel_calibration))
        if not self.allow_replace:
            return False
        self.volume_paths = list(paths)
        self.volume_source_path = source_path
        self.current_volume_index = 0
        self.scale = 4.0
        return True

    def load_gallery_result_cells_csv(self, path):
        from celluniverse_napari_app.editor.initial_state_tool import result_cells_from_csv_for_sequence
        self.calls.append(("annotation", path))
        if self.import_count == 0:
            return 0
        self.parsed_cells = result_cells_from_csv_for_sequence(path, self.volume_paths, self.scale)
        self._gallery_csv_sources[path] = "in memory edits"
        # The real importer also records history. Restore must retain the
        # previous saved frame even though this hook runs before the seek.
        remember_csv_annotation(self, path)
        return len(self.parsed_cells)

    def set_sequence_index(self, index):
        self.calls.append(("seek", index))
        self.current_volume_index = index


class CsvOpenTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("CELL_GENESIS_TEST_ROOT"))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        patcher = patch("celluniverse_napari_app.datasets.dataset_gallery.default_dataset_records", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)

    def images(self, name, frames=(1, 2, 3, 4)):
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True)
        for frame in frames:
            (folder / f"t{frame:03}.tif").touch()
        return folder

    def source(self, name="gt/annotation.csv", frames=(2, 3), image_folder=None, **changes):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for frame in frames:
            row = dict(file=str(image_folder / f"t{frame:03}.tif") if image_folder else f"t{frame:03}.tif",
                       name=f"cell{frame}", x="4", y="5", z="8", aRadius="2", bRadius="2", cRadius="3")
            row.update(changes)
            rows.append(row)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_drop_accepts_existing_local_csv_once(self):
        from PyQt5.QtCore import QMimeData, QUrl
        source = self.source()
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(source)), QUrl("https://example.com/annotation.csv")])
        mime.setText(f'"{source}"\n{self.root / "absent.csv"}\n{self.root / "image.tif"}')
        self.assertEqual(csv_inputs_from_mime(mime), [source])

    def test_explicit_images_open_gt_and_first_annotated_frame(self):
        folder = self.images("Acquisition")
        source = self.source(image_folder=folder)
        editor = Editor()
        self.assertTrue(open_csv_annotation(editor, source))
        self.assertEqual([call[0] for call in editor.calls], ["images", "annotation", "seek"])
        self.assertEqual(editor.current_volume_index, 1)
        self.assertEqual(len(editor.parsed_cells), 2)
        self.assertEqual(recent_csv_entries(editor.settings)[0], dict(
            path=str(source), kind="csv", tiff_source=str(folder), index=1, frame=2, count=4))

    def test_annotation_reparses_after_target_tiff_calibration(self):
        folder = self.images("Acquisition")
        source = self.source(image_folder=folder, z="", z_scaled_for_celluniverse="20")
        editor = Editor()
        self.assertTrue(open_csv_annotation(editor, source))
        self.assertEqual(editor.scale, 4.0)
        self.assertEqual(editor.parsed_cells[0][1].z, 5.0)

    def test_cancelled_workspace_replacement_and_failed_import_do_not_record_csv(self):
        folder = self.images("Acquisition")
        source = self.source(image_folder=folder)
        cancelled = Editor()
        cancelled.allow_replace = False
        self.assertFalse(open_csv_annotation(cancelled, source))
        self.assertEqual(cancelled.calls, [("images", True)])
        self.assertEqual(recent_csv_entries(cancelled.settings), [])
        failed = Editor()
        failed.import_count = 0
        self.assertFalse(open_csv_annotation(failed, source))
        self.assertEqual(recent_csv_entries(failed.settings), [])

    def test_ambiguous_acquisitions_require_a_choice_before_replacement(self):
        first = self.images("PAVAK_2026/Pos1/CleanData_pos1")
        second = self.images("PAVAK_2026/Pos1/SPIMA")
        source = self.source("Pavac/Pos1/annotation.csv")
        editor = Editor(Settings([DatasetRecord("a", "Clean", str(first)), DatasetRecord("b", "SPIMA", str(second))]))
        self.assertEqual(len(resolve_csv_dataset(editor, source)[1]), 2)
        self.assertFalse(open_csv_annotation(editor, source, choose_match=lambda _editor, _selection, _matches: None))
        self.assertEqual(editor.calls, [])

    def test_saved_association_restores_generic_csv_last_frame_before_import_hook(self):
        first = self.images("Unnamed sequence")
        second = self.images("Other sequence")
        source = self.source()
        settings = Settings([DatasetRecord("other", "Other", str(second))])
        settings.setValue(RECENT_CSV_SETTINGS_KEY, json.dumps([dict(
            path=str(source), tiff_source=str(first), index=2, frame=3, count=4)]))
        editor = Editor(settings)
        self.assertTrue(open_csv_annotation(editor, source))
        self.assertEqual(editor.volume_source_path, first)
        self.assertEqual(editor.current_volume_index, 2)
        self.assertEqual(recent_csv_entries(settings)[0]["frame"], 3)

    def test_moved_csv_retains_declared_dataset_and_wrong_saved_identity_is_rejected(self):
        first = self.images("Custom acquisition")
        second = self.images("Different acquisition")
        source = self.source("Elsewhere/renamed.csv", datasetName="Custom acquisition")
        editor = Editor(Settings([DatasetRecord("a", "Custom", str(first)), DatasetRecord("b", "Different", str(second))]))
        self.assertEqual(resolve_csv_dataset(editor, source)[1][0].source_path, first)
        identified = self.source("GT/Pos1/annotation.csv")
        wrong = self.images("PAVAK_2026/Pos2/CleanData_pos2")
        editor = Editor()
        editor.settings.setValue(RECENT_CSV_SETTINGS_KEY, json.dumps([dict(path=str(identified), tiff_source=str(wrong))]))
        self.assertEqual(resolve_csv_dataset(editor, identified)[1], ())

    def test_centroid_gt_visualizes_but_lineage_generation_still_requires_shape(self):
        folder = self.images("Acquisition")
        source = self.source(image_folder=folder, aRadius="", bRadius="", cRadius="")
        self.assertTrue(open_csv_annotation(Editor(), source))
        with self.assertRaisesRegex(ValueError, "3D shape is required"):
            inspect_csv_selection([source], for_generation=True)

    def test_invalid_csv_and_wrong_manual_folder_fail_before_editor_mutation(self):
        folder = self.images("Acquisition")
        source = self.source(image_folder=folder, x="not a number")
        editor = Editor()
        with self.assertRaisesRegex(ValueError, "Invalid x"):
            open_csv_annotation(editor, source)
        self.assertEqual(editor.calls, [])
        source = self.source("GT/Pos1/annotation.csv")
        wrong = self.images("PAVAK_2026/Pos2/CleanData_pos2")
        with self.assertRaisesRegex(ValueError, "different dataset"):
            _manual_tiff_match(inspect_csv_selection([source], for_generation=False), wrong)

    def test_reopening_loaded_source_preserves_in_memory_edits_and_history_is_robust(self):
        folder = self.images("Acquisition")
        source = self.source(image_folder=folder)
        editor = Editor()
        editor.volume_paths = sorted(folder.glob("*.tif"))
        editor.volume_source_path = folder
        editor._gallery_csv_sources[source] = "unsaved geometry"
        self.assertTrue(open_csv_annotation(editor, source))
        self.assertEqual(editor.calls, [])
        self.assertEqual(editor._gallery_csv_sources[source], "unsaved geometry")
        editor.settings.setValue(RECENT_CSV_SETTINGS_KEY, json.dumps([
            dict(path=str(source), index="invalid"), dict(path="wrong.tif"),
            dict(path=str(source), frame=3), dict(path=str(source), frame=2)]))
        self.assertEqual(len(recent_csv_entries(editor.settings)), 1)
        self.assertEqual(recent_csv_entries(editor.settings)[0]["frame"], 3)

    def test_csv_discovery_keeps_gui_responsive_without_loading_the_algorithm_controller(self):
        import builtins
        import threading
        from PyQt5 import QtCore, QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        source = self.source(image_folder=self.images("Acquisition"))
        editor = Editor()
        started, gui_ticked = threading.Event(), threading.Event()
        timer = QtCore.QTimer(app)
        timer.timeout.connect(lambda: gui_ticked.set() if started.is_set() else None)
        timer.start(10)
        original_import = builtins.__import__

        def guard(name, *args, **kwargs):
            if threading.current_thread() is threading.main_thread():
                self.assertNotIn(name.split(".")[-1], {"assisted_csv_start", "assisted_run_controller", "tifffile"})
            return original_import(name, *args, **kwargs)

        def resolve(snapshot, path, **kwargs):
            self.assertIsNot(threading.current_thread(), threading.main_thread())
            started.set()
            self.assertTrue(gui_ticked.wait(2), "GUI stopped processing events during discovery")
            return resolve_csv_dataset(snapshot, path, **kwargs)

        try:
            with patch("builtins.__import__", side_effect=guard), patch(
                "celluniverse_napari_app.editor.csv_open.resolve_csv_dataset", side_effect=resolve
            ):
                self.assertFalse(open_csv_annotation(editor, source, background=True, choose_match=lambda *_: None))
            self.assertTrue(gui_ticked.is_set())
            self.assertFalse(editor.calls)
        finally:
            timer.stop()
            timer.deleteLater()

    def test_known_acquisition_opens_without_scanning_catalog(self):
        first = self.images("Acquisition")
        source = self.source(image_folder=first)
        with patch("celluniverse_napari_app.datasets.dataset_gallery.default_dataset_records",
                   side_effect=AssertionError("unexpected gallery scan")):
            matches = resolve_csv_dataset(Editor(), source)[1]
        self.assertEqual([match.source_path for match in matches], [first])

    def test_slow_search_can_be_replaced_by_manual_choice(self):
        import threading
        from PyQt5 import QtWidgets
        from celluniverse_napari_app.editor import csv_open

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        folder = self.images("Acquisition")
        source = self.source(image_folder=folder)
        release, finished = threading.Event(), threading.Event()
        editor = Editor()
        stages = []
        def slow(*args, check_cancelled, report, **kwargs):
            report("Checking the saved TIFF folder", Path("/Volumes/T9/Pos3/SPIMA"))
            try:
                release.wait(5)
                check_cancelled()
                self.fail("A search that timed out kept going")
            finally:
                finished.set()

        try:
            with patch.object(csv_open, "_LOOKUP_SECONDS", .25), patch(
                "celluniverse_napari_app.tracking.lineage_selection.resolve_tiffs", side_effect=slow
            ), patch("celluniverse_napari_app.runtime.file_dialog_history.choose_directory",
                     return_value=str(folder)) as choose:
                self.assertTrue(open_csv_annotation(editor, source, background=True, progress=stages.append))
                self.assertTrue(any("Checking the saved TIFF folder" in text and "Elapsed:" in text
                                    and "Volume T9 · Pos3/SPIMA" in text for text in stages))
                self.assertIn("timed out", choose.call_args.args[1])
                self.assertFalse(finished.is_set())
        finally:
            release.set()
        self.assertTrue(finished.wait(2))
        self.assertEqual(editor.volume_source_path, folder)

    def test_cancel_pending_read_returns_before_drive_responds(self):
        import threading
        from concurrent.futures import CancelledError
        from PyQt5 import QtCore, QtWidgets
        from celluniverse_napari_app.editor.csv_open import _bounded_lookup
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        dialog = QtWidgets.QProgressDialog()
        release = threading.Event()
        try:
            QtCore.QTimer.singleShot(50, dialog.canceled.emit)
            with self.assertRaises(CancelledError):
                _bounded_lookup(lambda check: release.wait(3), dialog)
        finally:
            release.set()
            dialog.deleteLater()

    def test_actual_editor_loads_tiff_pixels_and_visible_gt_from_csv(self):
        import numpy as np
        import tifffile
        from PyQt5 import QtCore, QtWidgets
        from test_synced_workspace_parity import ModelViewer
        from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, MANUAL_CENTER_LAYER_NAME
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        folder = self.images("Actual acquisition", frames=(1, 2, 3))
        for frame, image in enumerate(sorted(folder.glob("*.tif")), start=1):
            tifffile.imwrite(image, np.full((8, 12, 14), frame, dtype=np.uint16), photometric="minisblack")
        source = self.source(image_folder=folder, z="4")
        settings = QtCore.QSettings(str(self.root / "actual_editor.ini"), QtCore.QSettings.IniFormat)
        with patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")}), \
                patch("napari.Viewer", ModelViewer):
            editor = InitialStateBuilder(settings=settings)
            editor._recovery_prompt_handled = True
            try:
                self.assertTrue(open_csv_annotation(editor, source, background=True))
                app.processEvents()
                self.assertEqual(editor.volume_source_path, folder)
                self.assertEqual(len(editor.volume_paths), 3)
                self.assertEqual(tuple(editor.volume.shape), (8, 12, 14))
                self.assertEqual(editor.current_volume_index, 1)
                self.assertEqual(editor._gallery_result_source, source)
                self.assertEqual(len(editor._gallery_result_cells), 2)
                self.assertTrue(editor._gt_annotation_visible)
                self.assertTrue(editor._editing_annotations())
                self.assertEqual([cell.name for cell in editor.cells], ["cell2"])
                centers = editor.napari_viewer.layers[MANUAL_CENTER_LAYER_NAME]
                self.assertTrue(centers.visible)
                np.testing.assert_allclose(centers.data, [[4., 5., 4.]])
                entry = recent_csv_entries(settings)[0]
                self.assertEqual((entry["path"], entry["tiff_source"], entry["frame"]),
                                 (str(source), str(folder), 2))
            finally:
                editor._close_approved = True
                editor.close()
                editor.deleteLater()
                app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


if __name__ == "__main__":
    unittest.main()
