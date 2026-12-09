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
    @classmethod
    def setUpClass(cls):
        from PyQt5 import QtWidgets
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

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

    def test_embedded_dataset_survives_rename_and_selects_the_exact_acquisition(self):
        folder = self.images("PAVAK_2026/Pos4/SPIMA")
        other = self.images("PAVAK_2026/Pos4/Processed")
        editor = Editor(Settings([DatasetRecord("other", "Pos4", str(other))]))
        source = self.source("Pos3/moved.csv", datasetName="Pos4", datasetTiffFolder=str(folder),
                             reviewSourceCsv="/runs/checkpoint.csv")
        selection, matches = resolve_csv_dataset(editor, source)
        self.assertEqual(selection.dataset_name, "Pos4")
        self.assertEqual(selection.review_source_csv, "/runs/checkpoint.csv")
        self.assertEqual([m.source_path for m in matches], [folder])
        from celluniverse_napari_app.editor.initial_state_tool import result_cells_from_csv_for_sequence
        with self.assertRaisesRegex(ValueError, "belongs to the TIFF acquisition"):
            result_cells_from_csv_for_sequence(source, sorted(other.glob("*.tif")), 1)
        folder.rename(folder.with_name("unplugged"))
        self.assertEqual(resolve_csv_dataset(editor, source)[1], ())

    def test_legacy_checkpoint_uses_run_setup_and_opens_latest_frame(self):
        from celluniverse_napari_app.runtime.csv_dataset import managed_csv
        folder = self.images("PAVAK_2026/Pos4/SPIMA")
        source = self.source("session/accepted/f0003_0018_xyz.csv")
        marker = source.parent.parent / "studio_session_input.json"
        marker.write_text(json.dumps(dict(schema="cell_universe_assisted_v1", dataset="Pos4",
                                          input_dir=str(folder))))
        editor = Editor()
        self.assertTrue(managed_csv(source))
        self.assertTrue(open_csv_annotation(editor, source))
        self.assertEqual(editor.volume_source_path, folder)
        self.assertEqual(editor.current_volume_index, 2)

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
        with self.assertRaisesRegex(ValueError, "could not display any annotation"):
            open_csv_annotation(failed, source)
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

    def test_monitor_opens_the_requested_start_tiff_for_initial_csv(self):
        import numpy as np
        import tifffile
        from PyQt5 import QtWidgets
        from test_synced_workspace_parity import ModelViewer
        from celluniverse_napari_app.app.local_app import CellUniverseLocalApp
        from celluniverse_napari_app.editor.initial_state_tool import ManualCell

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        folder = self.images("UCLA acquisition", frames=(11, 12))
        for image in folder.glob("*.tif"):
            tifffile.imwrite(image, np.ones((8, 12, 14), np.uint16), photometric="minisblack",
                             ome=True, metadata=dict(axes="ZYX", PhysicalSizeX=0.2, PhysicalSizeY=0.2,
                                                     PhysicalSizeZ=0.8))
        with patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")}), \
                patch("napari.Viewer", ModelViewer):
            window = CellUniverseLocalApp()
            try:
                tabs = window.open_page("monitor")
                monitor = tabs.currentWidget()
                monitor.initializer_frame_requested.emit(str(folder), 12)
                editor = window.pages.currentWidget()
                self.assertEqual(editor.volume_paths[editor.current_volume_index], folder / "t012.tif")
                window.open_page("monitor")
                monitor.initializer_frame_requested.emit(str(folder), 11)
                self.assertIs(window.pages.currentWidget(), editor)
                self.assertEqual(editor.volume_paths[editor.current_volume_index], folder / "t011.tif")
                seed = self.root / "initial.csv"
                editor.cells.append(ManualCell("founder", 11, "mature", 5, 4, 3, a=2, b=2, c=1))
                with patch.object(editor, "_gt_sync_roots", return_value=[]), \
                        patch.object(QtWidgets.QMessageBox, "information"):
                    editor._save_working_csv(target=seed)
                with seed.open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([(r["file"], r["name"], r["datasetTiffFolder"]) for r in rows],
                                 [("t011.tif", "founder", str(folder))])
                self.assertEqual([float(rows[0]["voxel_size_" + axis]) for axis in "xyz"], [0.2, 0.2, 0.8])
                self.assertEqual(float(rows[0]["z"]), 4 * float(rows[0]["displayZ"]))
                self.assertIs(window.open_page("monitor").currentWidget(), monitor)
                with patch.object(QtWidgets.QMessageBox, "warning") as warning:
                    monitor.initializer_frame_requested.emit(str(folder), 99)
                self.assertIn("99", warning.call_args.args[2])
                self.assertIs(window.pages.currentWidget(), tabs)
            finally:
                window.close()
                window.deleteLater()
                app.processEvents()

    def test_studio_keeps_distinct_dataset_tabs_and_restores_the_same_viewer(self):
        import numpy as np
        import tifffile
        from PyQt5 import QtCore, QtWidgets
        from test_synced_workspace_parity import ModelViewer
        from celluniverse_napari_app.app.local_app import CellUniverseLocalApp
        from celluniverse_napari_app.editor.csv_open import open_csv_with_error_dialog
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        folders = [self.images(f"Pos{pos}/SPIMA", frames=(1, 2, 3)) for pos in (1, 2)]
        for value, folder in enumerate(folders, start=1):
            for image in folder.glob("*.tif"):
                tifffile.imwrite(image, np.full((8, 12, 14), value, np.uint16), photometric="minisblack")
        annotation = self.source(image_folder=folders[1], z="4")
        with patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")}), \
                patch("napari.Viewer", ModelViewer):
            window = CellUniverseLocalApp()
            try:
                one = window.open_page("initializer")
                self.assertFalse(window.initializer_tabs.entries)
                with patch("celluniverse_napari_app.editor.initial_state_tool.choose_directory",
                           return_value=str(folders[0])):
                    one.choose_tiff_folder()
                self.assertEqual(one.volume_source_path, folders[0])
                one.set_sequence_index(2)
                first_key = window._active_initializer_id
                first_viewer = one.napari_viewer
                first_viewer.camera.zoom = 2.5
                self.assertTrue(open_csv_with_error_dialog(one, annotation, progress=lambda _: None))
                two = window._existing_initializer()
                self.assertIsNot(one, two)
                self.assertNotEqual(one._workspace_id, two._workspace_id)
                self.assertIsNot(first_viewer, two.napari_viewer)
                self.assertEqual(two._gallery_result_source, annotation)
                self.assertEqual([cell.name for cell in two.cells], ["cell2"])
                self.assertEqual([title for _, title, _ in window.initializer_tabs.entries], ["Pos1", "Pos2"])
                second_key = window._active_initializer_id
                two.cells[0].name = "unsaved edit"
                two._mark_initializer_dirty()
                self.assertTrue(two._open_recent_tiff_loaded({"kind": "folder", "path": str(folders[0]), "index": 0}))
                self.assertIs(window.pages.currentWidget(), one)
                self.assertIs(one.napari_viewer, first_viewer)
                self.assertEqual(one.current_volume_index, 2)
                self.assertEqual(first_viewer.camera.zoom, 2.5)
                blank = window._new_initializer_tab()
                blank._open_recent_tiff_loaded({"kind": "csv", "path": str(annotation)}, progress=lambda _: None)
                self.assertEqual(window._active_initializer_id, second_key)
                self.assertEqual(two.cells[0].name, "unsaved edit")
                self.assertTrue(two._has_unsaved_initializer_changes())
                self.assertIsNot(window._new_initializer_tab(), blank)
                self.assertTrue(window._close_initializer_tab(window._active_initializer_id))
                self.assertTrue(window._close_initializer_tab(blank._workspace_id))
                two.edit_synced_review_frame(two.current_volume_index)
                self.assertEqual(window._active_initializer_id, second_key)
                tree = two.open_lineage_tree()
                self.assertTrue(tree.isVisible())
                with patch.object(two, "prepare_for_application_close", return_value=False):
                    self.assertFalse(window._close_initializer_tab(second_key))
                    self.assertFalse(window.close())
                    self.assertFalse(one._close_approved)
                two._close_approved = True
                self.assertTrue(window._close_initializer_tab(second_key))
                self.assertFalse(tree.isVisible())
                self.assertIsNone(two.napari_viewer)
                self.assertIs(one.napari_viewer, first_viewer)
                self.assertEqual(window._active_initializer_id, first_key)
                self.assertTrue(window._close_initializer_tab(first_key))
                self.assertFalse(window.initializer_tabs.entries)
                self.assertFalse(window._existing_initializer().volume_paths)
                self.assertNotIn(window._active_initializer_id, (first_key, second_key))
            finally:
                for editor in window._initializer_editors.values():
                    editor._close_approved = True
                window.close()
                window.deleteLater()
                app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def test_plus_creates_multiple_empty_tabs_and_loads_the_selected_one(self):
        import numpy as np
        import tifffile
        from PyQt5 import QtCore
        from tests.test_synced_workspace_parity import ModelViewer
        from celluniverse_napari_app.app.local_app import CellUniverseLocalApp

        images = []
        for number in range(1, 6):
            folder = self.root / f"Pos{number}"
            folder.mkdir()
            image = folder / "t001.tif"
            tifffile.imwrite(image, np.full((8, 12, 14), number, np.uint8), photometric="minisblack")
            images.append(image)
        with patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")}), \
                patch("napari.Viewer", ModelViewer):
            window = CellUniverseLocalApp()
            try:
                first = window.open_page("initializer")
                self.assertTrue(first._load_tiff_with_error_dialog(images[0]))
                blanks = []
                for _ in range(4):
                    window.initializer_tabs.add_button.click()
                    blanks.append(window._existing_initializer())
                self.assertEqual(len(set(blanks)), 4)
                self.assertEqual(len(window.initializer_tabs.entries), 5)

                # Fill an earlier blank while other empty pages still exist.
                for slot in (2, 0, 3, 1):
                    editor = blanks[slot]
                    window._select_initializer_tab(editor._workspace_id)
                    self.assertTrue(editor._load_tiff_with_error_dialog(images[slot + 1]))
                    self.assertIs(window.pages.currentWidget(), editor)
                    self.assertEqual(int(editor.volume[0, 0, 0]), slot + 2)
                self.assertEqual([name for _, name, _ in window.initializer_tabs.entries],
                                 [f"Pos{i}" for i in range(1, 6)])
                self.assertEqual(len({id(e.napari_viewer) for e in [first, *blanks]}), 5)
                self.assertTrue(blanks[1]._load_tiff_with_error_dialog(images[0]))
                self.assertIs(window.pages.currentWidget(), first)
                self.assertEqual(len(window.initializer_tabs.entries), 5)
                for _ in range(2):
                    window.initializer_tabs.add_button.click()
                for editor in [first, *blanks]:
                    self.assertTrue(window._close_initializer_tab(editor._workspace_id))
                self.assertEqual([name for _, name, _ in window.initializer_tabs.entries],
                                 ["New dataset", "New dataset"])
            finally:
                for editor in window._initializer_editors.values():
                    editor._close_approved = True
                window.close()
                window.deleteLater()
                self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def test_kept_tab_draft_survives_new_edits_and_deferred_recovery_after_restart(self):
        import numpy as np
        import tifffile
        from PyQt5 import QtCore, QtWidgets
        from celluniverse_napari_app.app.local_app import CellUniverseLocalApp
        from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, ManualCell

        image = self.root / "t001.tif"
        tifffile.imwrite(image, np.ones((8, 12, 14), np.uint8), photometric="minisblack")

        def write_edit(editor, name):
            self.assertTrue(editor._load_tiff_with_error_dialog(image))
            editor.cells = [ManualCell(name, 1, "mature", 4, 5, 3)]
            editor._mark_initializer_dirty(immediate=True)
            draft = editor._initializer_recovery_path()
            self.assertEqual(json.loads(draft.read_text())["cells"][0]["name"], name)
            return draft

        def click(text):
            def choose(box):
                next(button for button in box.buttons() if button.text() == text).click()
            return patch.object(QtWidgets.QMessageBox, "exec_", choose)

        with patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "drafts")}), \
                patch.object(InitialStateBuilder, "open_napari_adjuster"):
            window = CellUniverseLocalApp()
            window.show()
            first = window.open_page("initializer")
            self.app.processEvents()
            old = write_edit(first, "before closing tab")
            with patch.object(QtWidgets.QMessageBox, "exec_") as prompt:
                first._offer_initializer_recovery()
                prompt.assert_not_called()
            with click("Quit and Keep Recovery Copy"):
                self.assertTrue(window._close_initializer_tab(window._active_initializer_id))
            kept = old.read_bytes()
            second = write_edit(window._existing_initializer(), "after closing tab")
            self.assertNotEqual(old, second)
            self.assertEqual(old.read_bytes(), kept)
            with click("Quit and Keep Recovery Copy"):
                self.assertTrue(window.close())
            window.deleteLater()
            self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
            second_kept = second.read_bytes()

            restarted = CellUniverseLocalApp()
            try:
                restarted.show()
                editor = restarted.open_page("initializer")
                self.assertEqual(editor._initializer_recovery_path(), old)
                with click("Not now"):
                    editor._offer_initializer_recovery()
                third = write_edit(editor, "after restarting")
                self.assertNotIn(third, (old, second))
                self.assertEqual(old.read_bytes(), kept)
                self.assertEqual(second.read_bytes(), second_kept)
            finally:
                restarted._existing_initializer()._close_approved = True
                restarted.close()
                restarted.deleteLater()
                self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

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
