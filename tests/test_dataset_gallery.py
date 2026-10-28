from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")

import numpy as np
import tifffile
import imagecodecs
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from celluniverse_napari_app.datasets.biohub_data import (
    biohub_zarr_shape,
    ensure_biohub_tiff_sequence,
    read_biohub_zarr_frame,
    read_geff_points,
)
from celluniverse_napari_app.datasets.dataset_gallery import (
    DATASET_SETTINGS_KEY,
    CreateDatasetCard,
    DatasetCard,
    DatasetGalleryPage,
    DatasetGlassTitle,
    DatasetGroupCard,
    NativeGlassDatasetCard,
    DatasetPreparationTask,
    DatasetRecord,
    DatasetRegistry,
    PreviewGenerationTask,
    _cancel_preview_task,
    existing_preview_path,
    dataset_sequence_records,
    tiff_files,
    default_dataset_records,
)
from celluniverse_napari_app.datasets.dataset_ground_truth import (
    discover_local_dataset,
    read_label_ground_truth,
)


def write_v3_array(
    path: Path,
    values: np.ndarray,
    *,
    codec: str = "zstd",
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    values = np.ascontiguousarray(values)
    if codec == "zstd":
        encoded = imagecodecs.zstd_encode(values.tobytes(), level=1)
        codec_metadata = {
            "name": "zstd",
            "configuration": {"level": 1, "checksum": False},
        }
    else:
        encoded = imagecodecs.blosc_encode(values.tobytes(), level=1, compressor="zstd",
                                          shuffle=2, typesize=values.dtype.itemsize)
        codec_metadata = {
            "name": "blosc",
            "configuration": {
                "typesize": values.dtype.itemsize,
                "cname": "zstd",
                "clevel": 1,
                "shuffle": "bitshuffle",
                "blocksize": 0,
            },
        }
    metadata = {
        "shape": list(values.shape),
        "data_type": values.dtype.name,
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": list(values.shape)},
        },
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            codec_metadata,
        ],
        "attributes": {},
        "zarr_format": 3,
        "node_type": "array",
        "storage_transformers": [],
    }
    (path / "zarr.json").write_text(json.dumps(metadata), encoding="utf-8")
    chunk = path / "c" / Path(*(str(0) for _ in values.shape))
    chunk.parent.mkdir(parents=True, exist_ok=True)
    chunk.write_bytes(encoded)


class DatasetGalleryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.settings = QtCore.QSettings(
            str(self.root / "settings.ini"),
            QtCore.QSettings.IniFormat,
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_registry_keeps_a_missing_path_and_restores_a_new_path(self) -> None:
        registry = DatasetRegistry(self.settings)
        records = registry.records()
        self.assertEqual(len(records), 4)
        missing = records[0]

        replacement = self.root / "replacement"
        replacement.mkdir()
        tifffile.imwrite(
            replacement / "t000.tif",
            np.zeros((3, 8, 9), dtype=np.uint16),
            photometric="minisblack",
        )
        updated = registry.update_tiff_directory(missing.dataset_id, replacement)

        self.assertEqual(updated.tiff_path, replacement)
        restored = DatasetRegistry(self.settings).records()[0]
        self.assertEqual(restored.tiff_path, replacement)
        self.assertTrue(str(self.settings.value(DATASET_SETTINGS_KEY, "")))

    def test_dataset_preparation_can_cancel_before_disk_read(self) -> None:
        record = DatasetRecord("cancel", "Large sample", str(self.root / "large"))
        task = DatasetPreparationTask(record)
        cancelled: list[DatasetRecord] = []
        failed: list[str] = []
        task.signals.cancelled.connect(cancelled.append)
        task.signals.failed.connect(lambda _record, details: failed.append(details))

        task.cancel()
        task.run()

        self.assertEqual(cancelled, [record])
        self.assertEqual(failed, [])

    def test_replacing_sample_folder_drops_machine_specific_extras_and_frame_limit(self) -> None:
        registry = DatasetRegistry(self.settings)
        sample = next(record for record in default_dataset_records() if record.dataset_id == "zebrafish_embryo")
        self.assertEqual(sample.expected_frames, 100)
        selected = self.root / "my_fish"
        selected.mkdir()
        tifffile.imwrite(selected / "t001.tif", np.zeros((3, 8, 9), dtype=np.uint16))

        updated = registry.update_tiff_directory(sample.dataset_id, selected)
        restored = next(record for record in DatasetRegistry(self.settings).records() if record.dataset_id == sample.dataset_id)

        for record in (updated, restored):
            self.assertEqual(record.tiff_path, selected)
            self.assertEqual(record.expected_frames, 0)
            self.assertEqual(record.geff_path, "")
            self.assertEqual(record.source_zarr, "")
            self.assertEqual(record.ground_truth_path, "")
        task = DatasetPreparationTask(restored)
        finished, failed = [], []
        task.signals.finished.connect(finished.append)
        task.signals.failed.connect(lambda _record, detail: failed.append(detail))
        task.run()
        self.assertEqual(len(finished), 1)
        self.assertEqual(failed, [])

    def test_remapped_card_can_switch_to_multiple_sequences_and_back(self) -> None:
        registry = DatasetRegistry(self.settings)
        sample = registry.records()[0]
        group = self.root / "Experiment"
        for sequence in ("Pos1", "Pos2"):
            folder = group / sequence / "images"
            folder.mkdir(parents=True)
            tifffile.imwrite(folder / "t001.tif", np.zeros((3, 8, 9), dtype=np.uint16))
        updated = registry.update_tiff_directory(sample.dataset_id, group)
        self.assertEqual(updated.source_root, str(group))
        self.assertEqual(len(dataset_sequence_records(updated)), 2)
        single = registry.update_tiff_directory(sample.dataset_id, group / "Pos2/images")
        self.assertEqual(single.source_root, "")
        self.assertEqual(single.tiff_path, group / "Pos2/images")
        self.assertEqual(len(dataset_sequence_records(single)), 1)

    def test_folder_change_replaces_previous_ctc_ground_truth_not_only_tiffs(self) -> None:
        registry = DatasetRegistry(self.settings)
        sample = registry.records()[0]
        for name in ("old", "new"):
            frames = self.root / name / "01"
            gt = self.root / name / "01_GT/TRA"
            frames.mkdir(parents=True)
            gt.mkdir(parents=True)
            tifffile.imwrite(frames / "t001.tif", np.zeros((3, 8, 9), dtype=np.uint16))
            tifffile.imwrite(gt / "man_track001.tif", np.ones((3, 8, 9), dtype=np.uint16))
        registry.update_tiff_directory(sample.dataset_id, self.root / "old")
        changed = registry.update_tiff_directory(sample.dataset_id, self.root / "new")
        self.assertEqual(changed.ground_truth, self.root / "new/01_GT")

    def test_empty_folder_selection_preserves_saved_card(self) -> None:
        registry = DatasetRegistry(self.settings)
        original = registry.records()[0]
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            registry.update_tiff_directory(original.dataset_id, empty)
        restored = next(record for record in registry.records() if record.dataset_id == original.dataset_id)
        self.assertEqual(restored, original)

    def test_available_card_has_context_action_to_reconnect_its_folder(self) -> None:
        card = DatasetCard(DatasetRecord("choose", "Choose", str(self.root)))
        chosen = []
        card.choosePathRequested.connect(chosen.append)
        card.set_path_available()
        try:
            def select_change(menu, _position):
                return next(action for action in menu.actions() if action.text() == "Change dataset folder...")
            with patch.object(QtWidgets.QMenu, "exec_", new=select_change):
                card.contextMenuEvent(QtGui.QContextMenuEvent(QtGui.QContextMenuEvent.Mouse, QtCore.QPoint()))
            self.assertEqual(chosen, ["choose"])
        finally:
            card.close()

    def test_group_card_has_a_visible_reconnect_button(self) -> None:
        record = DatasetRecord("group", "Group", str(self.root))
        card = DatasetGroupCard(record, [
            DatasetRecord("one", "One", str(self.root)),
            DatasetRecord("two", "Two", str(self.root)),
        ])
        chosen = []
        card.choosePathRequested.connect(chosen.append)
        try:
            card.choose_button.click()
            self.assertEqual(chosen, ["group"])
        finally:
            card.close()

    def test_first_run_guidance_explains_dataset_files_are_not_bundled(self) -> None:
        page = DatasetGalleryPage(self.settings)
        try:
            self.assertIn("Image datasets are not included", page.setup_hint.text())
            self.assertIn("remembers your folders", page.setup_hint.text())
        finally:
            page.close()

    def test_missing_dataset_card_shows_the_path_recovery_view(self) -> None:
        record = DatasetRecord("missing", "Missing sample", str(self.root / "gone"))
        card = DatasetCard(record)
        try:
            card.refresh_path_state()
            self.assertIs(card.preview_stack.currentWidget(), card.lost_widget)
            self.assertFalse(card.path_available)
            self.assertEqual(card.choose_button.text(), "Choose Folder")
        finally:
            card.close()

    def test_card_title_removes_early_manual_line_breaks(self) -> None:
        record = DatasetRecord(
            "long_title",
            "Developing Drosophila\nMelanogaster embryo",
            str(self.root),
        )
        card = DatasetCard(record)
        try:
            self.assertEqual(
                card.title_label.text(),
                "Developing Drosophila Melanogaster embryo",
            )
        finally:
            card.close()

    def test_gallery_title_paints_blurred_live_backdrop_not_plain_transparency(self) -> None:
        host = QtWidgets.QWidget()
        host.resize(400, 200)
        source = QtWidgets.QLabel(host)
        source.setGeometry(0, 0, 400, 200)
        source_image = QtGui.QPixmap(400, 200)
        source_image.fill(QtGui.QColor("#5b0071"))
        painter = QtGui.QPainter(source_image)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor("#00e5aa"))
        painter.drawEllipse(120, 30, 120, 120)
        painter.end()
        source.setPixmap(source_image)
        title = DatasetGlassTitle("Live glass title", host)
        title.setGeometry(65, 35, 250, 58)
        title.bind_backdrop(source)
        try:
            host.show()
            self.app.processEvents()
            rendered = title.grab().toImage().convertToFormat(
                QtGui.QImage.Format_ARGB32
            )
            sampled_colors = {
                rendered.pixelColor(x, rendered.height() // 2).rgba()
                for x in range(4, rendered.width() - 4, 8)
            }
            self.assertGreater(len(sampled_colors), 4)
            self.assertGreaterEqual(
                rendered.pixelColor(
                    rendered.width() // 2,
                    rendered.height() // 2,
                ).alpha(),
                220,
            )
        finally:
            host.close()

    def test_offscreen_glass_card_ignores_repeated_inactive_refreshes(self) -> None:
        card = NativeGlassDatasetCard()
        try:
            with patch(
                "celluniverse_napari_app.datasets.dataset_gallery.set_native_glass_state"
            ) as set_state:
                card.set_native_glass_active(False)
                card.set_native_glass_active(False)

            set_state.assert_not_called()
        finally:
            card.close()

    def test_hiding_sequence_detail_stops_its_preview_movie(self) -> None:
        page = DatasetGalleryPage(self.settings)
        detail_card = DatasetCard(
            DatasetRecord("detail", "Detail", str(self.root))
        )
        try:
            self.assertNotIn(detail_card, page.cards.values())
            with (
                patch.object(page, "_glass_cards", return_value=[detail_card]),
                patch.object(detail_card, "set_animation_running") as set_running,
            ):
                page.hideEvent(QtGui.QHideEvent())
            set_running.assert_called_once_with(False)
        finally:
            detail_card.close()
            page.close()

    def test_glass_install_does_not_reenter_the_qt_event_loop(self) -> None:
        card = NativeGlassDatasetCard()
        card.show()
        self.app.processEvents()
        card._glass_requested = True
        try:
            with patch.object(
                QtWidgets.QApplication,
                "processEvents",
            ) as process_events, patch(
                "celluniverse_napari_app.datasets.dataset_gallery.apply_macos_vibrancy",
                return_value=1,
            ):
                card._install_native_glass()

            process_events.assert_not_called()
            self.assertEqual(card._glass_result, 1)
        finally:
            card.close()

    def test_create_dataset_card_emits_when_clicked(self) -> None:
        card = CreateDatasetCard()
        activated: list[bool] = []
        card.activated.connect(lambda: activated.append(True))
        try:
            card.resize(500, 300)
            card.show()
            self.app.processEvents()
            QtTest.QTest.mouseClick(card, QtCore.Qt.LeftButton)
            self.assertEqual(activated, [True])
        finally:
            card.close()

    def test_local_dataset_discovers_tiffs_and_ctc_ground_truth(self) -> None:
        dataset = self.root / "Fluo-C3DL-MDA231_Training_DataSet"
        frames = dataset / "01"
        ground_truth = dataset / "01_GT" / "TRA"
        frames.mkdir(parents=True)
        ground_truth.mkdir(parents=True)
        for frame in range(2):
            tifffile.imwrite(
                frames / f"t{frame:03d}.tif",
                np.zeros((3, 8, 9), dtype=np.uint16),
                photometric="minisblack",
            )
        labels0 = np.zeros((3, 8, 9), dtype=np.uint16)
        labels0[1, 2, 3] = 7
        labels0[1, 2, 4] = 7
        labels1 = np.zeros_like(labels0)
        labels1[2, 5, 6] = 9
        tifffile.imwrite(
            ground_truth / "man_track000.tif",
            labels0,
            photometric="minisblack",
        )
        tifffile.imwrite(
            ground_truth / "man_track001.tif",
            labels1,
            photometric="minisblack",
        )

        discovery = discover_local_dataset(dataset)
        result = read_label_ground_truth(discovery.ground_truth_path)

        self.assertEqual(discovery.tiff_directory, frames)
        self.assertEqual(discovery.ground_truth_path, dataset / "01_GT")
        self.assertEqual(discovery.title, "Fluo C3DL MDA231")
        np.testing.assert_allclose(
            result.points_tzyx,
            np.asarray([[0, 1, 2, 3.5], [1, 2, 5, 6]], dtype=np.float32),
        )
        np.testing.assert_array_equal(result.node_ids, [7, 9])

    def test_registry_saves_a_discovered_local_dataset(self) -> None:
        dataset = self.root / "My_Cell_Dataset"
        frames = dataset / "01"
        frames.mkdir(parents=True)
        tifffile.imwrite(
            frames / "t000.tif",
            np.zeros((3, 8, 9), dtype=np.uint16),
            photometric="minisblack",
        )
        registry = DatasetRegistry(self.settings)

        created = registry.add_local_dataset(dataset)
        restored = {
            record.dataset_id: record for record in DatasetRegistry(self.settings).records()
        }[created.dataset_id]

        self.assertTrue(created.dataset_id.startswith("local_"))
        self.assertEqual(created.title, "My Cell")
        self.assertEqual(restored.tiff_path, frames)

    def test_numeric_sibling_folders_are_independent_dataset_sequences(self) -> None:
        parent = self.root / "A549"
        for sequence in ("01", "02"):
            folder = parent / sequence
            folder.mkdir(parents=True)
            tifffile.imwrite(
                folder / "t000.tif",
                np.ones((3, 8, 9), dtype=np.uint16),
                photometric="minisblack",
            )
        (parent / "Fluo-C3DH-A549_Training_DataSet").mkdir()
        record = DatasetRecord("a549", "A549", str(parent / "01"))

        sequences = dataset_sequence_records(record)

        self.assertEqual([item.title for item in sequences], ["01", "02"])
        self.assertEqual([item.tiff_path for item in sequences], [parent / "01", parent / "02"])
        self.assertEqual(len({item.dataset_id for item in sequences}), 2)

    def test_each_numeric_sequence_uses_its_matching_ground_truth(self) -> None:
        parent = self.root / "HL60"
        for sequence in ("01", "02"):
            frames = parent / sequence
            ground_truth = parent / f"{sequence}_GT" / "TRA"
            frames.mkdir(parents=True)
            ground_truth.mkdir(parents=True)
            tifffile.imwrite(frames / "t000.tif", np.ones((3, 8, 9), dtype=np.uint16))
            tifffile.imwrite(ground_truth / "man_track000.tif", np.ones((3, 8, 9), dtype=np.uint16))
        sequences = dataset_sequence_records(DatasetRecord("hl60", "HL60", str(parent / "01")))

        self.assertEqual(sequences[0].ground_truth, parent / "01_GT")
        self.assertEqual(sequences[1].ground_truth, parent / "02_GT")

    def test_gallery_uses_one_group_card_for_two_sequences(self) -> None:
        parent = self.root / "A549"
        for sequence in ("01", "02"):
            folder = parent / sequence
            folder.mkdir(parents=True)
            tifffile.imwrite(folder / "t000.tif", np.ones((3, 8, 9), dtype=np.uint16))
        record = DatasetRecord("a549", "A549", str(parent / "01"))
        self.settings.setValue(DATASET_SETTINGS_KEY, json.dumps([record.__dict__]))
        page = DatasetGalleryPage(self.settings)
        try:
            card = page.cards["a549"]
            self.assertIsInstance(card, DatasetGroupCard)
            self.assertEqual(len(card.preview_labels), 2)
        finally:
            page.close()

    def test_preview_task_creates_a_multiframe_gif(self) -> None:
        source = self.root / "frames"
        source.mkdir()
        for frame in range(3):
            volume = np.zeros((5, 28, 34), dtype=np.uint16)
            volume[:, 5 + frame : 13 + frame, 8:18] = 100 + frame * 50
            tifffile.imwrite(
                source / f"t{frame:03d}.tif", volume, photometric="minisblack"
            )
        record = DatasetRecord("preview", "Preview", str(source))
        completed: list[Path] = []
        task = PreviewGenerationTask(record)
        task.signals.finished.connect(
            lambda _key, _request_id, path: completed.append(Path(path))
        )

        task.run()

        self.assertEqual(len(completed), 1)
        movie = QtGui.QMovie(str(completed[0]))
        self.assertTrue(movie.isValid())
        self.assertGreaterEqual(movie.frameCount(), 9)
        from PIL import Image

        with Image.open(completed[0]) as preview:
            self.assertLessEqual(int(preview.info.get("duration", 999)), 50)

    def test_preview_cache_refreshes_after_frames_change_or_path_moves(self) -> None:
        source = self.root / "frames"
        source.mkdir()
        for frame in range(2):
            tifffile.imwrite(
                source / f"t{frame:03d}.tif",
                np.full((3, 16, 18), frame, dtype=np.uint16),
                photometric="minisblack",
            )
        record = DatasetRecord("refresh", "Refresh", str(source))
        completed: list[Path] = []
        task = PreviewGenerationTask(record)
        task.signals.finished.connect(
            lambda _key, _request_id, path: completed.append(Path(path))
        )
        task.run()

        self.assertEqual(existing_preview_path(record), completed[0])
        tifffile.imwrite(
            source / "t002.tif",
            np.full((3, 16, 18), 2, dtype=np.uint16),
            photometric="minisblack",
        )
        self.assertIsNone(existing_preview_path(record))

        moved = self.root / "moved"
        moved.mkdir()
        for frame in range(2):
            tifffile.imwrite(
                moved / f"t{frame:03d}.tif",
                np.full((3, 16, 18), frame, dtype=np.uint16),
                photometric="minisblack",
            )
        moved_record = DatasetRecord("refresh", "Refresh", str(moved))
        self.assertIsNone(existing_preview_path(moved_record))

    def test_corrupt_preview_cache_is_rejected(self) -> None:
        source = self.root / "frames"
        source.mkdir()
        tifffile.imwrite(
            source / "t000.tif",
            np.ones((3, 16, 18), dtype=np.uint16),
            photometric="minisblack",
        )
        record = DatasetRecord("corrupt", "Corrupt", str(source))
        completed: list[Path] = []
        task = PreviewGenerationTask(record)
        task.signals.finished.connect(
            lambda _key, _request_id, path: completed.append(Path(path))
        )
        task.run()
        completed[0].write_bytes(b"not a gif")

        self.assertIsNone(existing_preview_path(record))

    def test_available_dataset_card_is_clickable_across_the_preview(self) -> None:
        source = self.root / "frames"
        source.mkdir()
        tifffile.imwrite(
            source / "t000.tif",
            np.ones((3, 16, 18), dtype=np.uint16),
            photometric="minisblack",
        )
        record = DatasetRecord("click", "Clickable", str(source))
        card = DatasetCard(record)
        activated: list[DatasetRecord] = []
        card.activated.connect(activated.append)
        try:
            card.resize(520, 320)
            card.show()
            card.set_path_available()
            self.app.processEvents()
            global_position = card.mapToGlobal(card.rect().center())
            target = QtWidgets.QApplication.widgetAt(global_position)
            self.assertIs(target, card)
            QtTest.QTest.mouseClick(target, QtCore.Qt.LeftButton)
            self.assertEqual(activated, [record])
        finally:
            card.close()

    def test_cancelled_preview_task_does_not_write_or_emit(self) -> None:
        source = self.root / "frames"
        source.mkdir()
        tifffile.imwrite(
            source / "t000.tif",
            np.ones((3, 16, 18), dtype=np.uint16),
            photometric="minisblack",
        )
        record = DatasetRecord("cancelled", "Cancelled", str(source))
        emitted: list[str] = []
        task = PreviewGenerationTask(record)
        task.signals.finished.connect(lambda *_args: emitted.append("finished"))
        task.signals.failed.connect(lambda *_args: emitted.append("failed"))
        task.cancel()

        task.run()

        self.assertEqual(emitted, [])
        self.assertIsNone(existing_preview_path(record))

    def test_preview_cancel_ignores_qt_auto_delete_race(self) -> None:
        class FinishingTask:
            def __init__(self) -> None:
                self.cancelled = False

            def cancel(self) -> None:
                self.cancelled = True

        class AutoDeletedPool:
            def tryTake(self, _task) -> bool:
                raise RuntimeError(
                    "wrapped C/C++ object of type PreviewGenerationTask has been deleted"
                )

        task = FinishingTask()

        taken = _cancel_preview_task(AutoDeletedPool(), task)

        self.assertFalse(taken)
        self.assertTrue(task.cancelled)

    def test_preparation_rejects_an_incomplete_sequence_without_its_zarr(self) -> None:
        source = self.root / "frames"
        source.mkdir()
        tifffile.imwrite(
            source / "sample_t000.tif",
            np.ones((3, 8, 9), dtype=np.uint16),
            photometric="minisblack",
        )
        record = DatasetRecord(
            "incomplete",
            "Incomplete",
            str(source),
            source_zarr=str(self.root / "missing.zarr"),
            expected_frames=2,
        )
        failures: list[str] = []
        task = DatasetPreparationTask(record)
        task.signals.failed.connect(lambda _record, details: failures.append(details))

        task.run()

        self.assertEqual(len(failures), 1)
        self.assertIn("source Zarr path", failures[0])

    def test_preparation_reads_ctc_ground_truth_centers(self) -> None:
        frames = self.root / "01"
        ground_truth = self.root / "01_GT" / "TRA"
        frames.mkdir()
        ground_truth.mkdir(parents=True)
        tifffile.imwrite(
            frames / "t000.tif",
            np.zeros((3, 8, 9), dtype=np.uint16),
            photometric="minisblack",
        )
        labels = np.zeros((3, 8, 9), dtype=np.uint16)
        labels[1, 4, 6] = 12
        tifffile.imwrite(
            ground_truth / "man_track000.tif",
            labels,
            photometric="minisblack",
        )
        record = DatasetRecord(
            "ctc",
            "CTC",
            str(frames),
            ground_truth_path=str(self.root / "01_GT"),
        )
        finished: list[object] = []
        task = DatasetPreparationTask(record)
        task.signals.finished.connect(finished.append)

        task.run()

        self.assertEqual(len(finished), 1)
        prepared = finished[0]
        np.testing.assert_array_equal(
            prepared.ground_truth_points_tzyx,
            np.asarray([[0, 1, 4, 6]], dtype=np.float32),
        )
        np.testing.assert_array_equal(prepared.ground_truth_node_ids, [12])

    def test_manual_geff_reader_returns_tzyx_points_and_scale(self) -> None:
        geff = self.root / "sample.geff"
        for relative in (
            "nodes",
            "nodes/props",
            "nodes/props/t",
            "nodes/props/z",
            "nodes/props/y",
            "nodes/props/x",
        ):
            group = geff / relative
            group.mkdir(parents=True, exist_ok=True)
            (group / "zarr.json").write_text(
                json.dumps({"attributes": {}, "zarr_format": 3, "node_type": "group"}),
                encoding="utf-8",
            )
        geff_metadata = {
            "attributes": {
                "geff": {
                    "axes": [
                        {"name": "t", "scale": 1.0},
                        {"name": "z", "scale": 2.0},
                        {"name": "y", "scale": 0.5},
                        {"name": "x", "scale": 0.25},
                    ]
                }
            },
            "zarr_format": 3,
            "node_type": "group",
        }
        (geff / "zarr.json").write_text(json.dumps(geff_metadata), encoding="utf-8")
        write_v3_array(geff / "nodes/ids", np.asarray([7, 8], dtype=np.uint64))
        values = {"t": [0, 1], "z": [3, 4], "y": [5, 6], "x": [7, 8]}
        for name, data in values.items():
            write_v3_array(
                geff / "nodes/props" / name / "values",
                np.asarray(data, dtype=np.int64),
            )

        result = read_geff_points(geff)

        np.testing.assert_array_equal(
            result.points_tzyx,
            np.asarray([[0, 3, 5, 7], [1, 4, 6, 8]], dtype=np.float32),
        )
        self.assertEqual(result.scale_tzyx, (1.0, 2.0, 0.5, 0.25))

    def test_zarr_frames_are_exported_as_a_complete_lossless_tiff_sequence(
        self,
    ) -> None:
        source = self.root / "sample.zarr"
        (source / "0").mkdir(parents=True)
        values = np.arange(2 * 3 * 6 * 7, dtype=np.uint16).reshape(2, 3, 6, 7)
        write_v3_array(source / "0", values, codec="blosc")
        output = self.root / "tiff"

        paths = ensure_biohub_tiff_sequence(source, output)

        self.assertEqual(biohub_zarr_shape(source), values.shape)
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(tiff_files(output)), 2)
        np.testing.assert_array_equal(read_biohub_zarr_frame(source, 1), values[1])
        np.testing.assert_array_equal(tifffile.imread(paths[1]), values[1])
        manifest = json.loads((output / "TIFF_EXPORT_MANIFEST.json").read_text())
        self.assertEqual(manifest["exported_frames"], 2)
        self.assertEqual(manifest["exported_interval"], [0, 1])


if __name__ == "__main__":
    unittest.main()
