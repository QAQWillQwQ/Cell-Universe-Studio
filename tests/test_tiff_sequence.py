from __future__ import annotations

import csv
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
import tifffile
from qtpy import QtCore, QtGui, QtTest, QtWidgets

from celluniverse_napari_app.editor.initial_state_tool import (
    InitialStateBuilder,
    ManualCell,
    SEQUENCE_PREVIEW_LAYER_NAME,
    SequencePlayButton,
    SequenceTimelineSlider,
    TiffSequenceStore,
    _SequencePreviewLoadSignals,
    _SequencePreviewLoadTask,
    _read_sequence_preview,
    dataset_voxel_size_fallback,
    discover_tiff_sequence,
    infer_tiff_frame_number,
    native_contrast_limits,
    natural_tiff_sort_key,
    read_tiff_voxel_size_metadata,
    resolve_tiff_voxel_size,
    sequence_preview_steps,
)

try:
    from napari.components import ViewerModel
    from napari.utils.interactions import mouse_double_click_callbacks
except Exception:  # pragma: no cover - clean skip outside the app runtime
    ViewerModel = None


class FakeDropEvent:
    def __init__(
        self,
        mime_data: QtCore.QMimeData,
        event_type: QtCore.QEvent.Type = QtCore.QEvent.Drop,
    ) -> None:
        self._mime_data = mime_data
        self._event_type = event_type
        self.accepted = False

    def type(self) -> QtCore.QEvent.Type:
        return self._event_type

    def mimeData(self) -> QtCore.QMimeData:
        return self._mime_data

    def acceptProposedAction(self) -> None:
        self.accepted = True


def write_stack(path: Path, value: int, *, shape: tuple[int, int, int] = (3, 5, 7)) -> np.ndarray:
    volume = np.full(shape, value, dtype=np.uint16)
    tifffile.imwrite(path, volume, photometric="minisblack")
    return volume


def write_ctc_stack(
    path: Path,
    value: int,
    *,
    voxel_xyz: tuple[float, float, float],
    shape: tuple[int, int, int] = (3, 5, 7),
) -> np.ndarray:
    x_um, y_um, z_um = voxel_xyz
    volume = np.full(shape, value, dtype=np.uint16)
    tifffile.imwrite(
        path,
        volume,
        photometric="minisblack",
        resolution=(10_000.0 / x_um, 10_000.0 / y_um),
        resolutionunit="CENTIMETER",
        extratags=[
            (65000, "2I", 1, (0, 1), True),
            (65001, "2I", 1, (int(round(10_000.0 / z_um)), 1), True),
        ],
    )
    return volume


class TiffSequenceDiscoveryTests(unittest.TestCase):
    def test_imagej_resolution_uses_declared_physical_unit_for_all_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t1.tif"
            tifffile.imwrite(path, np.ones((3, 5, 6), np.uint16), imagej=True,
                             resolution=(1 / 50, 1 / 100), resolutionunit="NONE",
                             metadata={"axes": "ZYX", "unit": "nm", "spacing": 2000.})
            values = read_tiff_voxel_size_metadata(path)
            np.testing.assert_allclose([values[a][0] for a in "xyz"], [.05, .1, 2.])
            tifffile.imwrite(path, np.ones((3, 5, 6), np.uint16), imagej=True,
                             resolutionunit="NONE", metadata={"axes": "ZYX", "spacing": 2.})
            self.assertEqual(read_tiff_voxel_size_metadata(path), {})

    def test_header_cache_rechecks_replaced_and_missing_frames(self):
        from celluniverse_napari_app.editor.initial_state_tool import _compatible_tiff_sequence_paths
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t001.tif"
            pixels = np.zeros((8, 12), dtype=np.uint16)
            tifffile.imwrite(path, pixels)
            def compatible():
                return _compatible_tiff_sequence_paths([path], (1, 8, 12), pixels.dtype)
            with patch.object(tifffile, "TiffFile", wraps=tifffile.TiffFile) as read:
                self.assertEqual(compatible(), [path])
                self.assertEqual(compatible(), [path])
                self.assertEqual(read.call_count, 1)
            replacement = path.with_name("new.tif")
            tifffile.imwrite(replacement, pixels.T)
            replacement.replace(path)
            self.assertEqual(compatible(), [])
            path.unlink()
            self.assertEqual(compatible(), [])

    def test_pavac_aliases_use_acquisition_spacing_without_changing_other_fallbacks(self) -> None:
        expected_spacing = (0.1625, 0.1625, 0.65)
        expected_profile = (expected_spacing, "Pavac PAVAK_2026 acquisition fallback")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dataset_name in ("PAVAK_2026", "PAVAC_2026"):
                with self.subTest(dataset_name=dataset_name):
                    # Both spellings exist in local paths and historical notes.
                    # Guarding both prevents a silent return to the uncalibrated
                    # 1:1:7 display scale when a dataset folder is renamed.
                    path = (
                        root
                        / dataset_name
                        / "Pos0"
                        / "CleanData_pos0_2.45G"
                        / "SPIMA_t028.tif"
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_stack(path, 1)

                    self.assertEqual(dataset_voxel_size_fallback(path), expected_profile)
                    resolved, mode = resolve_tiff_voxel_size(path)
                    self.assertEqual(mode, "automatic")
                    self.assertEqual(
                        tuple(resolved[axis][0] for axis in ("x", "y", "z")),
                        expected_spacing,
                    )
                    self.assertTrue(
                        all(
                            "Pavac PAVAK_2026 acquisition fallback" in resolved[axis][1]
                            for axis in ("x", "y", "z")
                        )
                    )

        # The new Pavac alias match must remain narrow: retain an established
        # dataset profile and leave an unrelated path without a guessed scale.
        self.assertEqual(
            dataset_voxel_size_fallback(Path("/datasets/Fluo-N3DH-SIM+/02/t000.tif")),
            ((0.125, 0.125, 0.2), "HL-60 Fluo-N3DH-SIM+ dataset fallback"),
        )
        self.assertIsNone(
            dataset_voxel_size_fallback(Path("/datasets/unrelated/sample_t000.tif"))
        )

    def test_ctc_private_z_resolution_is_read_with_verified_tag_pair(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t000.tif"
            write_ctc_stack(path, 1, voxel_xyz=(0.4, 0.5, 2.0))

            metadata = read_tiff_voxel_size_metadata(path)

            self.assertAlmostEqual(metadata["x"][0], 0.4, places=4)
            self.assertAlmostEqual(metadata["y"][0], 0.5, places=4)
            self.assertAlmostEqual(metadata["z"][0], 2.0, places=4)
            self.assertIn("CTC TIFF resolution tag", metadata["z"][1])

    def test_unverified_private_z_tag_is_not_treated_as_ctc_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t000.tif"
            volume = np.zeros((3, 5, 7), dtype=np.uint16)
            tifffile.imwrite(
                path,
                volume,
                photometric="minisblack",
                resolution=(25_000, 25_000),
                resolutionunit="CENTIMETER",
                extratags=[(65001, "2I", 1, (5_000, 1), True)],
            )

            metadata = read_tiff_voxel_size_metadata(path)

            self.assertIn("x", metadata)
            self.assertIn("y", metadata)
            self.assertNotIn("z", metadata)

    def test_single_spima_tiff_uses_nearby_dataset_xml_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset_dir = Path(directory) / "Pos1" / "SPIMA"
            metadata_dir = dataset_dir / "SPIMA"
            metadata_dir.mkdir(parents=True)
            path = dataset_dir / "SPIMA_t002.tif"
            write_stack(path, 1, shape=(50, 328, 1000))
            (metadata_dir / "SPIMA_emb1.xml").write_text(
                '<embryo><resolution xyRes="0.1625" zRes="0.65" planeEnd="296"/></embryo>',
                encoding="utf-8",
            )
            (metadata_dir / "SPIMA_emb1_edited.xml").write_text(
                '<embryo><resolution xyRes="0.1625" zRes="0.65" planeEnd="296"/></embryo>',
                encoding="utf-8",
            )

            metadata = read_tiff_voxel_size_metadata(path)
            self.assertEqual(tuple(metadata[axis][0] for axis in ("x", "y", "z")), (0.1625, 0.1625, 0.65))
            self.assertIn("dataset XML", metadata["z"][1])

    def test_conflicting_nearby_xml_calibrations_are_not_guessed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset_dir = Path(directory) / "SPIMA"
            metadata_dir = dataset_dir / "metadata"
            metadata_dir.mkdir(parents=True)
            path = dataset_dir / "SPIMA_t002.tif"
            write_stack(path, 1)
            (metadata_dir / "first.xml").write_text(
                '<embryo><resolution xyRes="0.1625" zRes="0.65"/></embryo>',
                encoding="utf-8",
            )
            (metadata_dir / "second.xml").write_text(
                '<embryo><resolution xyRes="0.2" zRes="1.0"/></embryo>',
                encoding="utf-8",
            )

            metadata = read_tiff_voxel_size_metadata(path)
            self.assertEqual(metadata, {})

    def test_natural_sort_orders_t1_t2_t10(self) -> None:
        paths = [Path("t10.tif"), Path("t2.tif"), Path("t1.tif")]
        self.assertEqual(
            [path.name for path in sorted(paths, key=natural_tiff_sort_key)],
            ["t1.tif", "t2.tif", "t10.tif"],
        )

    def test_frame_markers_are_sorted_before_channel_or_z_numbers(self) -> None:
        paths = [
            Path("embryo_frame_12_ch1.tif"),
            Path("embryo_frame_3_ch1.tif"),
            Path("embryo_frame_2_ch9.tif"),
        ]
        self.assertEqual(
            [path.name for path in sorted(paths, key=natural_tiff_sort_key)],
            ["embryo_frame_2_ch9.tif", "embryo_frame_3_ch1.tif", "embryo_frame_12_ch1.tif"],
        )

    def test_common_frame_names_are_recognized(self) -> None:
        expected = {
            "t007.tif": 7,
            "sample_t008_channel2.tif": 8,
            "sample_frame_0009_ch3.tif": 9,
            "sample_timepoint10_z4.tiff": 10,
            "sample_tp_011.tif": 11,
            "image0012.tif": 12,
            "0013.TIFF": 13,
            "t014c1.tif": 14,
            "t015z02.tiff": 15,
        }
        self.assertEqual(
            {name: infer_tiff_frame_number(Path(name)) for name in expected},
            expected,
        )

    def test_discovery_accepts_case_insensitive_extensions_and_ignores_mixed_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("t10.TIFF", "t2.tif", "t1.TIF"):
                (root / name).touch()
            (root / "notes.txt").touch()
            (root / "preview.png").touch()
            (root / "._t0.tif").write_bytes(b"AppleDouble metadata")
            (root / ".hidden.tif").touch()
            nested = root / "nested"
            nested.mkdir()
            (nested / "t0.tif").touch()

            discovered = discover_tiff_sequence(root)

            self.assertEqual(
                [path.name for path in discovered],
                ["t1.TIF", "t2.tif", "t10.TIFF"],
            )

    def test_empty_directory_returns_empty_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(discover_tiff_sequence(Path(directory)), [])

    def test_sequence_preview_keeps_full_raw_tiff_resolution(self) -> None:
        self.assertEqual(
            sequence_preview_steps((125, 603, 1272), np.dtype(np.uint16)),
            (1, 1, 1),
        )

    def test_selective_preview_matches_the_expected_zyx_slices(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.tif"
            volume = np.arange(7 * 9 * 11, dtype=np.uint16).reshape(7, 9, 11)
            tifffile.imwrite(path, volume, photometric="minisblack")

            preview = _read_sequence_preview(
                path,
                volume.shape,
                volume.dtype.str,
                (3, 2, 2),
            )

            np.testing.assert_array_equal(preview, volume[::3, ::2, ::2])

    def test_preview_cache_stays_readable_while_another_frame_decodes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "t000.tif", root / "t001.tif"]
            first = write_stack(paths[0], 1, shape=(5, 8, 10))
            write_stack(paths[1], 2, shape=(5, 8, 10))
            store = TiffSequenceStore(paths, first, preview_factor=2)
            started = threading.Event()
            release = threading.Event()

            def slow_preview(*args, **kwargs):
                started.set()
                release.wait(timeout=2.0)
                return np.full(store.preview_shape, 2, dtype=np.uint16)

            from celluniverse_napari_app.editor import initial_state_tool

            with patch.object(
                initial_state_tool,
                "_read_sequence_preview",
                side_effect=slow_preview,
            ):
                worker = threading.Thread(target=store.load_preview, args=(1,))
                worker.start()
                self.assertTrue(started.wait(timeout=1.0))
                before = time.perf_counter()
                cached = store.peek_preview(0)
                elapsed = time.perf_counter() - before
                release.set()
                worker.join(timeout=2.0)

            self.assertIsNotNone(cached)
            self.assertLess(elapsed, 0.05)

    def test_gallery_raw_cache_respects_low_memory_budget(self) -> None:
        frame = np.zeros((64, 256, 512), dtype=np.uint16)
        paths = [Path(f"frame-{index}.tif") for index in range(10)]
        store = TiffSequenceStore(paths, frame)
        safe_budget = 96 * 1024 * 1024

        with patch.object(
            TiffSequenceStore,
            "_safe_gallery_cache_budget",
            return_value=safe_budget,
        ):
            cached_count, required_bytes, reported_budget = (
                store.prepare_gallery_playback_cache(range(10))
            )

        self.assertEqual(cached_count, 0)
        self.assertGreater(required_bytes, safe_budget)
        self.assertEqual(reported_budget, safe_budget)
        self.assertEqual(store._cache_budget_bytes, safe_budget)
        self.assertLessEqual(store._cache_size_limit, 6)

    def test_gallery_cache_keeps_headroom_on_an_eight_gb_mac(self) -> None:
        page_size = 4096
        total_pages = (8 * 1024**3) // page_size

        def sysconf(name: str) -> int:
            return total_pages if name == "SC_PHYS_PAGES" else page_size

        with patch("os.sysconf", side_effect=sysconf), patch(
            "psutil.virtual_memory",
            return_value=SimpleNamespace(available=1024**3),
        ):
            budget = TiffSequenceStore._safe_gallery_cache_budget()

        self.assertEqual(budget, 64 * 1024 * 1024)


@unittest.skipIf(ViewerModel is None, "Napari runtime is not available")
class TiffSequenceEditorTests(unittest.TestCase):
    def test_voxel_ratio_and_confirmed_seed_roundtrip_from_uncalibrated_tiff(self):
        image_dir = self.root / "new acquisition"
        image_dir.mkdir()
        path = image_dir / "t001.tif"
        write_stack(path, 1)
        editor = self.make_editor()
        reopened = self.make_editor()
        try:
            editor.load_tiff_folder(image_dir)
            self.attach_viewer_and_sync_volume(editor)
            self.assertIn("unconfirmed", editor.voxel_hint.text())
            with patch.object(editor, "refresh_views", wraps=editor.refresh_views) as refresh:
                for bad in ("1::2", "-4", "nan", "0", "1e309"):
                    editor.voxel_ratio_edit.setText(bad)
                    QtTest.QTest.keyClick(editor.voxel_ratio_edit, QtCore.Qt.Key_Return)
                    self.assertEqual(editor._voxel_scale_origin, "estimated")
                refresh.assert_not_called()
                editor.voxel_ratio_edit.setText("0.09:0.12:0.03")
                QtTest.QTest.keyClick(editor.voxel_ratio_edit, QtCore.Qt.Key_Return)
                refresh.assert_called_once()
                np.testing.assert_allclose(editor._napari_volume_layer().scale, (1 / 3, 4 / 3, 1))
                refresh.reset_mock()
                editor.voxel_ratio_edit.setText("40")
                QtTest.QTest.keyClick(editor.voxel_ratio_edit, QtCore.Qt.Key_Return)
                refresh.assert_called_once()
                self.assertEqual(editor.voxel_ratio_edit.text(), "1:1:40")
            np.testing.assert_allclose(editor._napari_volume_layer().scale, (40, 1, 1))
            editor.cells = [ManualCell("seed", 1, "mature", 2., 2., 1., c=1.)]
            relative = self.root / "relative.csv"
            manual = self.root / "manual.csv"
            with patch.object(QtWidgets.QMessageBox, "information"), patch.object(editor, "_gt_sync_roots", return_value=()):
                editor._save_working_csv(target=relative)
                with relative.open() as stream:
                    row = next(csv.DictReader(stream))
                self.assertEqual(row["voxelCalibrationSource"], "relative")
                self.assertEqual(row["voxel_size_z"], "")
                self.assertEqual(float(row["z"]), 40.)
                for spin, value in zip((editor.voxel_x, editor.voxel_y, editor.voxel_z), (.1, .2, .015)):
                    spin.setValue(value)
                editor.confirm_voxel_button.click()
                editor._save_working_csv(target=manual)
            with manual.open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["voxelCalibrationSource"], "manual")
            self.assertAlmostEqual(float(row["annotationZScale"]), .1)
            self.assertAlmostEqual(float(row["z"]), .1)
            reopened.load_tiff_folder(image_dir)
            self.attach_viewer_and_sync_volume(reopened)
            reopened.load_gallery_result_cells_csv(relative)
            np.testing.assert_allclose(reopened._napari_volume_layer().scale, (40, 1, 1))
            reopened.voxel_z.setValue(0.1)
            reopened.confirm_voxel_button.click()
            saved = reopened.export_merged_lineage_csv(self.root / "updated.csv", adopt=False)
            with saved.open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["voxelCalibrationSource"], "manual")
            self.assertAlmostEqual(float(row["annotationZScale"]), .1)
            self.assertAlmostEqual(float(row["z"]), .1)
            reopened.load_tiff_folder(image_dir, reset_voxel_calibration=True)
            reopened.load_gallery_result_cells_csv(manual)
            np.testing.assert_allclose(reopened._napari_volume_layer().scale, (.015, .2, .1))
            self.assertEqual(reopened._voxel_scale_origin, "manual")
        finally:
            for widget in (editor, reopened):
                widget._manual_cell_edits_pending = False
                widget.close()
                widget.deleteLater()
            self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def make_editor(self) -> InitialStateBuilder:
        settings = QtCore.QSettings(
            str(self.root / "settings.ini"),
            QtCore.QSettings.IniFormat,
        )
        editor = InitialStateBuilder(
            settings=settings,
            workspace_id=self.root.name,
        )
        # Tests construct a lightweight ViewerModel explicitly when they need
        # layer/dims assertions. Avoid opening the full Qt/VisPy window.
        def lightweight_open() -> None:
            if editor.napari_viewer is not None:
                editor._sync_napari_volume(force=False)

        editor.open_napari_adjuster = lightweight_open
        return editor

    def make_sequence(self) -> list[Path]:
        paths = [self.root / "t10.tif", self.root / "t2.tif", self.root / "t1.tif"]
        for index, path in enumerate(paths):
            write_stack(path, index + 1)
            (self.root / f"._{path.name}").write_bytes(b"AppleDouble metadata")
        return paths

    def attach_viewer_and_sync_volume(self, editor: InitialStateBuilder) -> None:
        editor.napari_viewer = ViewerModel(ndisplay=3)
        editor._sync_napari_volume(force=True)

    def wait_for_loaded_frame(self, editor: InitialStateBuilder, index: int, value: int) -> None:
        timer = QtCore.QElapsedTimer()
        timer.start()
        while timer.elapsed() < 3000:
            self.app.processEvents()
            if editor._loaded_volume_index == index and np.all(editor.volume == value):
                return
            QtCore.QThread.msleep(5)
        self.fail(f"TIFF frame {index} was not loaded in the background within 3 seconds")

    def test_load_folder_keeps_natural_order_and_current_frame_is_3d(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)

            self.assertEqual(
                [path.name for path in editor.volume_paths],
                ["t1.tif", "t2.tif", "t10.tif"],
            )
            self.assertEqual(editor.current_volume_index, 0)
            self.assertEqual(editor.volume_path.name, "t1.tif")
            self.assertEqual(editor.frame_spin.value(), 1)
            self.assertEqual(editor.volume.shape, (3, 5, 7))
            self.assertEqual(editor.sequence_slider.minimum(), 0)
            self.assertEqual(editor.sequence_slider.maximum(), 2)
        finally:
            editor.close()

    def test_single_spima_tiff_applies_nearby_dataset_xml_calibration(self) -> None:
        dataset_dir = self.root / "Pos1" / "SPIMA"
        metadata_dir = dataset_dir / "SPIMA"
        metadata_dir.mkdir(parents=True)
        path = dataset_dir / "SPIMA_t002.tif"
        write_stack(path, 1, shape=(50, 328, 1000))
        (metadata_dir / "SPIMA_emb1.xml").write_text(
            '<embryo><resolution xyRes="0.1625" zRes="0.65" planeEnd="296"/></embryo>',
            encoding="utf-8",
        )

        editor = self.make_editor()
        try:
            editor.load_tif(path)
            # Keep the exact XML calibration. Rounding 0.1625 to three UI
            # decimals changes physical ellipsoid geometry and layer scale.
            self.assertAlmostEqual(editor.voxel_x.value(), 0.1625)
            self.assertAlmostEqual(editor.voxel_y.value(), 0.1625)
            self.assertAlmostEqual(editor.voxel_z.value(), 0.65)
            self.assertIn("dataset XML", editor.voxel_status.text())
        finally:
            editor.close()

    def test_timeline_displays_real_frame_numbers_and_step_buttons(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)

            self.assertEqual(editor.sequence_slider.displayed_frame_number(0), 1)
            self.assertEqual(editor.sequence_slider.displayed_frame_number(1), 2)
            self.assertEqual(editor.sequence_slider.displayed_frame_number(2), 10)
            self.assertFalse(editor.sequence_previous_button.isEnabled())
            self.assertTrue(editor.sequence_next_button.isEnabled())

            editor.step_sequence_forward()
            self.wait_for_loaded_frame(editor, 1, 2)
            self.assertEqual(editor.current_volume_index, 1)
            self.assertTrue(editor.sequence_previous_button.isEnabled())
            self.assertTrue(editor.sequence_next_button.isEnabled())
        finally:
            editor.close()

    def test_timeline_mouse_drag_updates_the_frame_and_releases_cleanly(self) -> None:
        slider = SequenceTimelineSlider()
        slider.setRange(0, 100)
        slider.set_frame_numbers(list(range(101)))
        slider.resize(700, 72)
        slider.show()
        self.app.processEvents()
        released: list[bool] = []
        slider.sliderReleased.connect(lambda: released.append(True))
        try:
            QtTest.QTest.mousePress(
                slider,
                QtCore.Qt.LeftButton,
                pos=QtCore.QPoint(350, 34),
            )
            QtTest.QTest.mouseMove(slider, QtCore.QPoint(500, 34))
            QtTest.QTest.mouseRelease(
                slider,
                QtCore.Qt.LeftButton,
                pos=QtCore.QPoint(500, 34),
            )
            self.app.processEvents()

            self.assertGreater(slider.value(), 50)
            self.assertFalse(slider.isSliderDown())
            self.assertEqual(released, [True])
        finally:
            slider.close()

    def _build_timeline(self, parent=None):
        slider = SequenceTimelineSlider(parent)
        slider.setRange(0, 99)
        slider.set_frame_numbers(list(range(100)))
        return slider

    def _grab_after_values(self, values, *, in_effect_parent: bool):
        """Render a timeline that walked through `values`, ending on the last.

        Returns the grabbed image of whichever widget actually owns the
        composited surface, so a leftover from an earlier value shows up as a
        pixel difference.
        """

        if in_effect_parent:
            host = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(host)
            layout.setContentsMargins(0, 0, 0, 0)
            slider = self._build_timeline(host)
            layout.addWidget(slider)
            shadow = QtWidgets.QGraphicsDropShadowEffect(host)
            shadow.setBlurRadius(22.0)
            host.setGraphicsEffect(shadow)
            target = host
        else:
            slider = self._build_timeline()
            target = slider
        target.resize(700, 46)
        target.show()
        self.app.processEvents()
        try:
            for value in values:
                slider.setValue(value)
                self.app.processEvents()
            image = target.grab().toImage()
            return image.convertToFormat(QtGui.QImage.Format_ARGB32), slider
        finally:
            target.close()

    def test_timeline_slider_owns_the_bubble_without_a_child_overlay(self) -> None:
        """The bubble must not live on its own composited child surface.

        A separate translucent child widget is a second surface that the
        parent's cached graphics-effect pixmap can retain, which is what put
        two frame labels on the bar at once.
        """

        slider = SequenceTimelineSlider()
        try:
            self.assertEqual(slider.findChildren(QtWidgets.QWidget), [])
        finally:
            slider.close()

    def test_timeline_repaint_clears_the_old_value_bubble(self) -> None:
        """Landing on 79 must look the same however the slider got there.

        Comparing against a freshly rendered 79 catches any leftover from the
        earlier value anywhere on the bar, which a per rectangle colour count
        cannot do now that the knob sits across the track.
        """

        walked, slider = self._grab_after_values([10, 42, 79], in_effect_parent=False)
        direct, _ = self._grab_after_values([79], in_effect_parent=False)

        self.assertEqual(walked, direct)
        self.assertEqual(slider.displayed_frame_number(), 79)
        self.assertEqual(slider.bubble_text(), "79")

    def test_timeline_shows_one_bubble_inside_an_effect_parent(self) -> None:
        """Reproduce the packaged layout: the bar sits in an effect host.

        SequenceControls carried a QGraphicsDropShadowEffect, so Qt rendered
        the timeline into a cached offscreen pixmap and only refreshed the
        sub-rect a child marked dirty. Grabbing the slider alone hid that,
        which is why this regression shipped. Grab the parent so the cached
        effect surface is what gets inspected.
        """

        walked, _ = self._grab_after_values([10, 42, 79], in_effect_parent=True)
        direct, _ = self._grab_after_values([79], in_effect_parent=True)

        self.assertEqual(walked, direct)

    def test_timeline_knob_holds_the_frame_number_on_the_track(self) -> None:
        """Knob is the iOS style glass handle, number rides inside it."""

        slider = self._build_timeline()
        slider.resize(700, 46)
        slider.show()
        self.app.processEvents()
        try:
            slider.setValue(42)
            self.app.processEvents()
            _left, _right, track_y = slider._track_geometry()
            knob = slider.bubble_rect()

            self.assertEqual(slider.bubble_text(), "42")
            # Straddles the track rather than floating above it.
            self.assertLess(knob.top(), track_y)
            self.assertGreater(knob.bottom(), track_y)
            self.assertAlmostEqual(knob.center().y(), track_y, delta=2)
            # Wide enough for the number to sit inside the glass.
            metrics = QtGui.QFontMetrics(slider.font())
            self.assertGreater(knob.width(), metrics.horizontalAdvance("42"))
        finally:
            slider.close()

    def test_timeline_bubble_follows_programmatic_playback_value(self) -> None:
        slider = SequenceTimelineSlider()
        slider.setRange(0, 99)
        slider.set_frame_numbers(list(range(100)))
        slider.resize(700, 46)
        slider.show()
        self.app.processEvents()
        try:
            slider.setValue(10)
            first_x = slider.bubble_center_x()
            slider.blockSignals(True)
            slider.setValue(79)
            slider.blockSignals(False)
            self.app.processEvents()

            self.assertEqual(slider.value(), 79)
            self.assertGreater(slider.bubble_center_x(), first_x)
            self.assertEqual(slider.bubble_text(), "79")
        finally:
            slider.close()

    def test_play_button_keeps_explicit_playback_state(self) -> None:
        button = SequencePlayButton()
        try:
            button.setText("Pause")
            self.assertEqual(button._playback_state, "pause")
            self.assertEqual(button.text(), "Pause")
            self.assertEqual(button.accessibleName(), "Pause sequence")

            button.setText("Play")
            self.assertEqual(button._playback_state, "play")
            self.assertEqual(button.accessibleName(), "Play sequence")
        finally:
            button.close()

    def test_napari_tools_button_stays_closed_without_a_viewer(self) -> None:
        editor = self.make_editor()
        try:
            self.assertFalse(editor.workspace_napari_tools_button.isChecked())
            self.assertFalse(editor._napari_native_tools_visible)

            editor.toggle_napari_native_tools()

            self.assertFalse(editor.workspace_napari_tools_button.isChecked())
            self.assertFalse(editor._napari_native_tools_visible)
            self.assertEqual(editor.workspace_napari_tools_button.toolTip(), "Show napari tools")
        finally:
            editor.close()

    def test_folder_loads_frame_names_with_later_channel_numbers(self) -> None:
        names = (
            "embryo_frame_12_ch1.tif",
            "embryo_frame_3_ch1.tif",
            "embryo_frame_2_ch9.tif",
        )
        for value, name in enumerate(names, start=1):
            write_stack(self.root / name, value)
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)
            self.assertEqual(
                [path.name for path in editor.volume_paths],
                ["embryo_frame_2_ch9.tif", "embryo_frame_3_ch1.tif", "embryo_frame_12_ch1.tif"],
            )
            self.assertEqual(editor.frame_spin.value(), 2)
        finally:
            editor.close()

    def test_folder_volume_is_one_4d_napari_layer_with_time_axis_and_z_scale(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.voxel_x.setValue(0.4)
            editor.voxel_y.setValue(0.5)
            editor.voxel_z.setValue(2.5)
            editor.load_tiff_folder(self.root)
            self.attach_viewer_and_sync_volume(editor)

            layer = editor._napari_volume_layer()
            self.assertEqual(layer.data.shape, (3, 3, 5, 7))
            self.assertEqual(layer.data.dtype, np.uint16)
            np.testing.assert_array_equal(layer.data[:, 0, 0, 0], (3, 2, 1))
            self.assertEqual(editor.napari_viewer.dims.ndim, 4)
            self.assertEqual(editor.napari_viewer.dims.current_step[0], 0)
            self.assertNotIn(0, editor.napari_viewer.dims.displayed)
            np.testing.assert_allclose(layer.scale, (1.0, 2.5, 0.5, 0.4))
            np.testing.assert_allclose(layer.contrast_limits, native_contrast_limits(editor.volume))
            self.assertEqual(tuple(editor.volume.shape), (3, 5, 7))
        finally:
            editor.close()

    def test_4d_double_click_zoom_keeps_the_3d_camera_at_the_volume_center(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)
            self.attach_viewer_and_sync_volume(editor)
            editor._install_napari_auto_mouse_gate()
            layer = editor._napari_volume_layer()
            editor.napari_viewer.layers.selection.active = layer
            layer.mode = "pan_zoom"
            expected_center = np.mean(np.asarray(layer.extent.world)[:, -3:], axis=0)
            editor.napari_viewer.camera.center = (999.0, 999.0, 999.0)
            initial_zoom = float(editor.napari_viewer.camera.zoom)

            mouse_double_click_callbacks(
                editor.napari_viewer,
                SimpleNamespace(
                    modifiers=[],
                    position=(0.0, 1.0, 2.0, 3.0),
                    handled=False,
                ),
            )

            np.testing.assert_allclose(editor.napari_viewer.camera.center, expected_center)
            self.assertAlmostEqual(editor.napari_viewer.camera.zoom, initial_zoom * 2.0)
            self.assertFalse(
                any(
                    getattr(callback, "__module__", "") == "napari.components._viewer_mouse_bindings"
                    and getattr(callback, "__name__", "") == "double_click_to_zoom"
                    for callback in editor.napari_viewer.mouse_double_click_callbacks
                )
            )
        finally:
            editor.close()

    def test_set_sequence_index_synchronizes_model_qt_slider_and_napari_dims(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)
            self.attach_viewer_and_sync_volume(editor)
            image_layer = editor._napari_volume_layer()
            initial_contrast_limits = tuple(image_layer.contrast_limits)
            np.testing.assert_allclose(
                initial_contrast_limits,
                native_contrast_limits(editor.volume),
            )

            editor.set_sequence_index(2)
            self.wait_for_loaded_frame(editor, 2, 1)

            self.assertEqual(editor.current_volume_index, 2)
            self.assertEqual(editor.volume_path.name, "t10.tif")
            self.assertEqual(editor.frame_spin.value(), 10)
            self.assertEqual(editor.sequence_slider.value(), 2)
            self.assertEqual(editor.napari_viewer.dims.current_step[0], 2)
            self.assertTrue(np.all(editor.volume == 1))
            # Dataset display values are fixed across frames. Per-frame auto
            # contrast causes brightness flicker and overwrites remembered
            # Contrast/Gamma settings.
            np.testing.assert_allclose(
                image_layer.contrast_limits,
                initial_contrast_limits,
            )
            self.assertIs(editor._napari_volume_layer(), image_layer)
        finally:
            editor.close()

    def test_sequence_index_is_clamped_to_available_frames(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)
            editor.set_sequence_index(999)
            self.assertEqual(editor.current_volume_index, 2)
            editor.set_sequence_index(-100)
            self.assertEqual(editor.current_volume_index, 0)
        finally:
            editor.close()

    def test_qt_sequence_slider_drives_current_frame_and_napari_time_step(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)
            self.attach_viewer_and_sync_volume(editor)

            editor.sequence_slider.setValue(1)

            self.assertEqual(editor.current_volume_index, 1)
            self.assertEqual(editor.volume_path.name, "t2.tif")
            self.assertEqual(editor.napari_viewer.dims.current_step[0], 1)
        finally:
            editor.close()

    def test_embedded_workspace_hides_napari_duplicate_time_slider(self) -> None:
        editor = self.make_editor()
        dims_widget = QtWidgets.QWidget()
        dims_widget.show()
        editor.napari_viewer = SimpleNamespace(
            window=SimpleNamespace(
                _qt_viewer=SimpleNamespace(dims=dims_widget),
            )
        )
        try:
            self.assertTrue(editor._hide_napari_dimension_controls())
            self.assertTrue(dims_widget.isHidden())
        finally:
            editor.close()

    def test_napari_time_slider_drives_current_frame_and_qt_slider(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)
            self.attach_viewer_and_sync_volume(editor)

            editor.napari_viewer.dims.set_current_step(0, 2)

            self.assertEqual(editor.current_volume_index, 2)
            self.assertEqual(editor.volume_path.name, "t10.tif")
            self.assertEqual(editor.sequence_slider.value(), 2)

            # Moving a spatial axis must not be mistaken for a time change.
            editor.napari_viewer.dims.set_current_step(1, 1)
            self.assertEqual(editor.current_volume_index, 2)
            self.assertEqual(editor.sequence_slider.value(), 2)
        finally:
            editor.close()

    def test_sequence_navigation_does_not_read_a_full_tiff_on_the_ui_thread(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)
            original_load = editor._sequence_store.load

            def slow_load(index: int):
                time.sleep(0.2)
                return original_load(index)

            with patch.object(editor._sequence_store, "load", side_effect=slow_load):
                started = time.perf_counter()
                editor.set_sequence_index(1)
                elapsed = time.perf_counter() - started

            self.assertLess(elapsed, 0.05)
            self.assertEqual(editor.current_volume_index, 1)
        finally:
            editor.close()

    def test_napari_and_editor_share_one_tiff_frame_read(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)
            from celluniverse_napari_app.editor import initial_state_tool

            original_read = initial_state_tool._read_compatible_sequence_frame
            with patch.object(
                initial_state_tool,
                "_read_compatible_sequence_frame",
                wraps=original_read,
            ) as read_frame:
                self.attach_viewer_and_sync_volume(editor)
                editor.set_sequence_index(1)
                self.wait_for_loaded_frame(editor, 1, 2)
                np.asarray(editor._napari_volume_layer().data[1].compute())

            t2_reads = [call for call in read_frame.call_args_list if call.args[0].name == "t2.tif"]
            self.assertEqual(len(t2_reads), 1)
        finally:
            editor.close()

    def test_4d_world_click_uses_only_the_final_spatial_coordinates(self) -> None:
        editor = self.make_editor()
        try:
            editor.volume = np.zeros((8, 16, 32), dtype=np.uint8)
            self.assertEqual(editor._world_click_to_xyz((12.0, 2.0, 3.0, 4.0)), (4.0, 3.0, 2.0))

            layer = SimpleNamespace(
                data=np.asarray([[2.0, 3.0, 4.0]], dtype=float),
                _get_value_=Mock(return_value=0),
            )
            event = SimpleNamespace(
                position=(12.0, 2.0, 3.0, 4.0),
                view_direction=(0.0, 0.0, 1.0),
                dims_displayed=(1, 2, 3),
            )
            self.assertEqual(editor._pick_layer_point_index(event, layer), 0)
        finally:
            editor.close()

    def test_napari_point_miss_does_not_use_world_distance_fallback(self) -> None:
        editor = self.make_editor()
        try:
            layer = SimpleNamespace(
                data=np.asarray([[2.0, 3.0, 4.0]], dtype=float),
                _get_value_=Mock(return_value=None),
            )
            event = SimpleNamespace(
                position=(2.0, 3.0, 4.0),
                view_direction=(0.0, 0.0, 1.0),
                dims_displayed=(0, 1, 2),
            )

            self.assertIsNone(editor._pick_layer_point_index(event, layer))
        finally:
            editor.close()

    def test_playback_advances_wraps_and_can_be_stopped(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)
            self.attach_viewer_and_sync_volume(editor)

            editor.sequence_play_timer.setInterval(60_000)
            editor.toggle_sequence_playback()
            self.assertTrue(editor.sequence_play_timer.isActive())
            expected = ((1, "t2.tif", 2), (2, "t10.tif", 1), (0, "t1.tif", 3))
            for index, filename, voxel_value in expected:
                editor.sequence_play_timer.timeout.emit()
                self.wait_for_loaded_frame(editor, index, voxel_value)
                self.assertEqual(editor.current_volume_index, index)
                self.assertEqual(editor.volume_path.name, filename)
                self.assertEqual(editor.sequence_slider.value(), index)
                self.assertEqual(editor.napari_viewer.dims.current_step[0], index)
                self.assertTrue(np.all(editor.volume == voxel_value))

            editor.toggle_sequence_playback()
            self.assertFalse(editor.sequence_play_timer.isActive())
        finally:
            editor.close()

    def test_large_sequence_playback_uses_a_separate_preview_layer(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            from celluniverse_napari_app.editor import initial_state_tool

            with patch.object(
                initial_state_tool,
                "sequence_preview_steps",
                return_value=(2, 2, 2),
            ):
                editor.load_tiff_folder(self.root)
            self.attach_viewer_and_sync_volume(editor)
            full_layer = editor._napari_volume_layer()
            editor.sequence_play_timer.setInterval(60_000)

            with patch.object(editor, "_request_sequence_frame", wraps=editor._request_sequence_frame) as full_request:
                editor.toggle_sequence_playback()
                self.assertTrue(editor._sequence_playback_active)
                self.assertTrue(editor._sequence_preview_visible)
                self.assertFalse(full_layer.visible)
                self.assertIn(SEQUENCE_PREVIEW_LAYER_NAME, editor.napari_viewer.layers)
                preview_layer = editor.napari_viewer.layers[SEQUENCE_PREVIEW_LAYER_NAME]
                self.assertIs(editor.napari_viewer.layers.selection.active, preview_layer)
                self.assertEqual(preview_layer.data.shape, (2, 3, 4))
                # Subsampling must preserve physical world coordinates, so
                # each spatial layer scale is multiplied by its ZYX step.
                expected_preview_scale = (
                    np.asarray(full_layer.scale[-3:], dtype=float)
                    * np.asarray((2.0, 2.0, 2.0), dtype=float)
                )
                np.testing.assert_allclose(preview_layer.scale, expected_preview_scale)

                editor.sequence_play_timer.timeout.emit()

                # The hidden editor can evict the next preview before Play.
                # Wait for the normal background TIFF read and its Qt callback.
                timer = QtCore.QElapsedTimer()
                timer.start()
                while editor.current_volume_index != 1 and timer.elapsed() < 3000:
                    self.app.processEvents()
                    QtCore.QThread.msleep(5)
                self.assertEqual(editor.current_volume_index, 1)
                self.assertTrue(np.all(preview_layer.data == 2))
                self.assertEqual(editor._loaded_volume_index, 0)
                self.assertEqual(full_request.call_count, 0)

                editor.toggle_sequence_playback()
                self.assertEqual(full_request.call_count, 1)

            self.wait_for_loaded_frame(editor, 1, 2)
            self.app.processEvents()
            self.assertFalse(editor._sequence_preview_visible)
            self.assertFalse(preview_layer.visible)
            self.assertTrue(full_layer.visible)
            self.assertIs(editor.napari_viewer.layers.selection.active, full_layer)
            self.assertEqual(editor.napari_viewer.dims.current_step[0], 1)
            self.assertEqual(editor.sequence_play_button.text(), "Play")
        finally:
            editor.close()

    def test_preview_layer_does_not_steal_the_edit_control_layer(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            from celluniverse_napari_app.editor import initial_state_tool

            with patch.object(
                initial_state_tool,
                "sequence_preview_steps",
                return_value=(2, 2, 2),
            ):
                editor.load_tiff_folder(self.root)
            self.attach_viewer_and_sync_volume(editor)
            editor.cells = [
                ManualCell(
                    name="edited cell",
                    frame=1,
                    category="mature",
                    x=3.0,
                    y=2.0,
                    z=1.0,
                )
            ]
            editor.selected_index = 0
            editor._sync_napari_cells()
            control_layer = editor.napari_viewer.layers[
                "selected 3D center and XYZ handles"
            ]
            editor.set_interaction_mode("edit")
            self.assertIs(
                editor.napari_viewer.layers.selection.active,
                control_layer,
            )

            editor.toggle_sequence_playback()
            self.assertIs(editor.napari_viewer.layers.selection.active, control_layer)
            editor.toggle_sequence_playback()
            self.assertIs(editor.napari_viewer.layers.selection.active, control_layer)
        finally:
            editor.close()

    def test_restarting_playback_ignores_an_old_full_frame_restore(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            from celluniverse_napari_app.editor import initial_state_tool

            with patch.object(
                initial_state_tool,
                "sequence_preview_steps",
                return_value=(2, 2, 2),
            ):
                editor.load_tiff_folder(self.root)
            self.attach_viewer_and_sync_volume(editor)
            editor._sequence_store.load_preview(1)
            editor.sequence_play_timer.setInterval(60_000)
            editor.toggle_sequence_playback()
            editor.sequence_play_timer.timeout.emit()
            self.assertEqual(editor.current_volume_index, 1)

            with patch.object(editor, "_request_sequence_frame") as restore_request:
                editor.toggle_sequence_playback()
            restore_request.assert_called_once_with(1)
            self.assertIsNotNone(editor._sequence_restore_request)
            editor.toggle_sequence_playback()
            self.assertTrue(editor._sequence_playback_active)
            self.assertIsNone(editor._sequence_restore_request)

            editor._accept_loaded_sequence_frame(
                editor._sequence_load_generation,
                1,
                np.full((3, 5, 7), 2, dtype=np.uint16),
            )

            self.assertTrue(editor._sequence_playback_active)
            self.assertTrue(editor._sequence_preview_visible)
            self.assertFalse(editor._napari_volume_layer().visible)
        finally:
            editor.close()

    def test_preview_worker_can_finish_after_its_qt_receiver_is_deleted(self) -> None:
        paths = [self.root / "t000.tif", self.root / "t001.tif"]
        first = write_stack(paths[0], 1, shape=(5, 8, 10))
        write_stack(paths[1], 2, shape=(5, 8, 10))
        store = TiffSequenceStore(paths, first, preview_factor=2)
        signals = _SequencePreviewLoadSignals()
        task = _SequencePreviewLoadTask(store, 1, 1, 1, signals)
        signals.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(
            signals,
            QtCore.QEvent.DeferredDelete,
        )

        task.run()

    def test_directory_drop_routes_to_folder_loader(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder = Mock()
            mime_data = QtCore.QMimeData()
            mime_data.setUrls([QtCore.QUrl.fromLocalFile(str(self.root))])
            event = FakeDropEvent(mime_data)

            editor.dropEvent(event)

            self.assertTrue(event.accepted)
            editor.load_tiff_folder.assert_called_once_with(self.root)
        finally:
            editor.close()

    def test_application_event_filter_accepts_and_loads_dropped_directory(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder = Mock()
            editor.show()
            self.app.processEvents()
            mime_data = QtCore.QMimeData()
            mime_data.setUrls([QtCore.QUrl.fromLocalFile(str(self.root))])

            drag_event = FakeDropEvent(mime_data, QtCore.QEvent.DragEnter)
            self.assertTrue(editor.eventFilter(editor, drag_event))
            self.assertTrue(drag_event.accepted)
            editor.load_tiff_folder.assert_not_called()

            drop_event = FakeDropEvent(mime_data)
            self.assertTrue(editor.eventFilter(editor, drop_event))
            self.assertTrue(drop_event.accepted)
            editor.load_tiff_folder.assert_called_once_with(self.root)
        finally:
            editor.close()

    def test_single_tiff_drop_keeps_legacy_file_loader_path(self) -> None:
        path = self.root / "single_7.tif"
        write_stack(path, 7)
        editor = self.make_editor()
        try:
            editor.load_tif = Mock()
            mime_data = QtCore.QMimeData()
            mime_data.setUrls([QtCore.QUrl.fromLocalFile(str(path))])
            event = FakeDropEvent(mime_data)

            editor.dropEvent(event)

            self.assertTrue(event.accepted)
            editor.load_tif.assert_called_once_with(path)
        finally:
            editor.close()

    def test_choose_folder_routes_selected_directory_to_loader(self) -> None:
        editor = self.make_editor()
        try:
            editor.load_tiff_folder = Mock()
            with patch(
                "celluniverse_napari_app.editor.initial_state_tool.choose_directory",
                return_value=str(self.root),
            ):
                editor.choose_tiff_folder()
            editor.load_tiff_folder.assert_called_once_with(self.root)
        finally:
            editor.close()

    def test_choose_single_tiff_keeps_legacy_file_dialog_path(self) -> None:
        path = self.root / "single_7.tif"
        editor = self.make_editor()
        try:
            editor.load_tif = Mock()
            with patch(
                "celluniverse_napari_app.editor.initial_state_tool.choose_open_file",
                return_value=str(path),
            ):
                editor.choose_tif()
            editor.load_tif.assert_called_once_with(path)
        finally:
            editor.close()

    def test_live_voxel_changes_preserve_time_scale_and_volume_layer_identity(self) -> None:
        self.make_sequence()
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)
            self.attach_viewer_and_sync_volume(editor)
            layer = editor._napari_volume_layer()

            editor.voxel_x.setValue(0.25)
            editor.voxel_y.setValue(0.5)
            editor.voxel_z.setValue(3.0)

            self.assertIs(editor._napari_volume_layer(), layer)
            np.testing.assert_allclose(layer.scale, (1.0, 3.0, 0.5, 0.25))
            self.assertEqual(editor._layer_scale(), (3.0, 0.5, 0.25))
        finally:
            editor.close()

    def test_loading_single_tiff_while_sequence_plays_resets_4d_state(self) -> None:
        self.make_sequence()
        single_path = self.root / "single_7.tif"
        editor = self.make_editor()
        try:
            editor.load_tiff_folder(self.root)
            self.attach_viewer_and_sync_volume(editor)
            editor.toggle_sequence_playback()
            self.assertTrue(editor.sequence_play_timer.isActive())

            expected = write_stack(single_path, 7)
            editor.load_tif(single_path)

            self.assertFalse(editor.sequence_play_timer.isActive())
            self.assertEqual(editor.volume_paths, [single_path])
            self.assertEqual(editor.current_volume_index, 0)
            self.assertEqual(editor.sequence_slider.minimum(), 0)
            self.assertEqual(editor.sequence_slider.maximum(), 0)
            np.testing.assert_array_equal(editor.volume, expected)
            layer = editor._napari_volume_layer()
            self.assertEqual(layer.data.ndim, 3)
        finally:
            editor.close()

    def test_single_tiff_load_remains_3d_and_disables_sequence_playback(self) -> None:
        path = self.root / "single_7.tif"
        expected = write_stack(path, 7)
        editor = self.make_editor()
        try:
            editor.voxel_x.setValue(0.25)
            editor.voxel_y.setValue(0.5)
            editor.voxel_z.setValue(3.0)
            editor.load_tif(path)

            self.assertEqual(editor.volume_paths, [path])
            self.assertEqual(editor.current_volume_index, 0)
            np.testing.assert_array_equal(editor.volume, expected)
            self.assertEqual(editor.sequence_slider.minimum(), 0)
            self.assertEqual(editor.sequence_slider.maximum(), 0)
            self.assertFalse(editor.sequence_play_timer.isActive())
            editor.toggle_sequence_playback()
            self.assertFalse(editor.sequence_play_timer.isActive())

            self.attach_viewer_and_sync_volume(editor)
            layer = editor._napari_volume_layer()
            self.assertEqual(layer.data.ndim, 3)
            np.testing.assert_allclose(layer.scale, (3.0, 0.5, 0.25))
        finally:
            editor.close()

    def test_untagged_c_elegans_tiff_uses_unconfirmed_preview_after_biohub(self) -> None:
        c_elegans_dir = (
            self.root
            / "C.elegans_developing embryo_Fluo-N3DH-CE_Training"
            / "01"
        )
        c_elegans_dir.mkdir(parents=True)
        path = c_elegans_dir / "t000.tif"
        write_stack(path, 7)
        editor = self.make_editor()
        try:
            # Simulate switching directly from a Biohub frame whose OME scale
            # was 0.40625, 0.40625, 1.625 micrometres per voxel.
            editor.voxel_x.setValue(0.40625)
            editor.voxel_y.setValue(0.40625)
            editor.voxel_z.setValue(1.625)

            editor.load_tif(path)

            self.assertAlmostEqual(editor.voxel_x.value(), 1.0)
            self.assertAlmostEqual(editor.voxel_y.value(), 1.0)
            self.assertAlmostEqual(editor.voxel_z.value(), 7.0)
            self.assertEqual(editor._voxel_scale_origin, "estimated")
            self.assertIn("uncalibrated display default", editor.voxel_status.text())

            self.attach_viewer_and_sync_volume(editor)
            layer = editor._napari_volume_layer()
            np.testing.assert_allclose(layer.scale, (7.0, 1.0, 1.0))
            self.assertEqual(str(layer.interpolation3d), "linear")
        finally:
            editor.close()

    def test_hl60_dataset_uses_published_scale_when_tiff_has_no_z_calibration(self) -> None:
        hl60_dir = (
            self.root
            / "Simulated_nuclei_HL60 cells_stained_with_Hoechst 3.19G"
            / "02"
        )
        hl60_dir.mkdir(parents=True)
        path = hl60_dir / "t000.tif"
        # This mirrors the real HL-60 TIFFs: standard XY resolution is present,
        # but no OME or ImageJ Z spacing is available.
        tifffile.imwrite(
            path,
            np.full((3, 5, 7), 7, dtype=np.uint16),
            photometric="minisblack",
            resolution=(80_000, 80_000),
            resolutionunit="CENTIMETER",
        )
        editor = self.make_editor()
        try:
            self.assertEqual(
                dataset_voxel_size_fallback(path),
                ((0.125, 0.125, 0.2), "HL-60 Fluo-N3DH-SIM+ dataset fallback"),
            )
            self.assertIn("x", read_tiff_voxel_size_metadata(path))

            editor.load_tif(path)

            self.assertAlmostEqual(editor.voxel_x.value(), 0.125)
            self.assertAlmostEqual(editor.voxel_y.value(), 0.125)
            self.assertAlmostEqual(editor.voxel_z.value(), 0.2)
            self.assertIn("HL-60 Fluo-N3DH-SIM+ dataset fallback", editor.voxel_status.text())

            self.attach_viewer_and_sync_volume(editor)
            layer = editor._napari_volume_layer()
            np.testing.assert_allclose(layer.scale, (0.2, 0.125, 0.125))
        finally:
            editor.close()

    def test_known_ctc_voxel_scale_is_independent_of_dataset_load_order(self) -> None:
        a549_path = (
            self.root
            / "A549 Lung Cancer cells embedded in a Matrigel matrix"
            / "01"
            / "t000.tif"
        )
        drosophila_path = (
            self.root
            / "Developing Drosophila Melanogaster embryo 7.08G"
            / "02"
            / "t000.tif"
        )
        hl60_path = (
            self.root
            / "Simulated_nuclei_HL60 cells_stained_with_Hoechst 3.19G"
            / "02"
            / "t000.tif"
        )
        for path in (a549_path, drosophila_path, hl60_path):
            path.parent.mkdir(parents=True)
        write_ctc_stack(a549_path, 1, voxel_xyz=(0.1257, 0.1257, 1.0))
        write_ctc_stack(drosophila_path, 2, voxel_xyz=(0.406, 0.406, 2.031))
        write_ctc_stack(hl60_path, 3, voxel_xyz=(0.1238, 0.1238, 0.2014))

        expected = {
            a549_path: (0.1257, 0.1257, 1.0),
            drosophila_path: (0.406, 0.406, 2.031),
            hl60_path: (0.1238, 0.1238, 0.2014),
        }
        editor = self.make_editor()
        try:
            order = (
                a549_path,
                hl60_path,
                drosophila_path,
                drosophila_path,
                a549_path,
                drosophila_path,
            )
            for path in order:
                editor.load_tif(path)
                actual = (
                    editor.voxel_x.value(),
                    editor.voxel_y.value(),
                    editor.voxel_z.value(),
                )
                np.testing.assert_allclose(actual, expected[path], atol=1e-3)
                self.assertIn("complete XYZ calibration", editor.voxel_status.text())

            self.attach_viewer_and_sync_volume(editor)
            layer = editor._napari_volume_layer()
            np.testing.assert_allclose(layer.scale, (2.031, 0.406, 0.406), atol=1e-3)
        finally:
            editor.close()

    def test_partial_unknown_metadata_never_inherits_previous_auto_z_scale(self) -> None:
        hl60_dir = self.root / "Fluo-N3DH-SIM+" / "02"
        hl60_dir.mkdir(parents=True)
        hl60_path = hl60_dir / "t000.tif"
        write_ctc_stack(hl60_path, 1, voxel_xyz=(0.125, 0.125, 0.2))

        unknown_path = self.root / "unknown" / "t000.tif"
        unknown_path.parent.mkdir()
        tifffile.imwrite(
            unknown_path,
            np.ones((3, 5, 7), dtype=np.uint16),
            photometric="minisblack",
            resolution=(25_000, 25_000),
            resolutionunit="CENTIMETER",
        )

        editor = self.make_editor()
        try:
            editor.load_tif(hl60_path)
            self.assertAlmostEqual(editor.voxel_z.value(), 0.2)
            editor.voxel_x.setValue(0.3)
            self.assertEqual(editor._manual_voxel_axes, {"x"})

            editor.load_tif(unknown_path)

            self.assertAlmostEqual(editor.voxel_x.value(), 0.4)
            self.assertAlmostEqual(editor.voxel_y.value(), 0.4)
            self.assertAlmostEqual(editor.voxel_z.value(), 0.4)
            self.assertIn("isotropic missing-axis fallback", editor.voxel_status.text())
        finally:
            editor.close()

    def test_resolver_keeps_an_explicit_complete_manual_override(self) -> None:
        path = self.root / "unknown" / "t000.tif"
        path.parent.mkdir()
        write_stack(path, 1)

        resolved, mode = resolve_tiff_voxel_size(
            path,
            manual_override=(0.25, 0.5, 3.0),
        )

        self.assertEqual(mode, "manual")
        self.assertEqual(
            tuple(resolved[axis][0] for axis in ("x", "y", "z")),
            (0.25, 0.5, 3.0),
        )


if __name__ == "__main__":
    unittest.main()


class GalleryDatasetSwitchGlassTests(unittest.TestCase):
    """Switching datasets must restack the Cocoa glass over the canvas.

    Vispy rebuilds its native view when the layers are replaced, and the
    glass siblings keep the stacking they had against the previous view. The
    canvas then shows its last frame and ignores every drag until a window
    resize makes Cocoa lay the native views out again.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def make_editor(self) -> InitialStateBuilder:
        settings = QtCore.QSettings(
            str(self.root / "settings.ini"), QtCore.QSettings.IniFormat
        )
        return InitialStateBuilder(settings=settings, workspace_id=self.root.name)

    def test_dataset_switch_restacks_glass_with_an_unchanged_canvas(self) -> None:
        editor = self.make_editor()
        restacks: list[int] = []
        editor.refresh_native_glass_materials = lambda: restacks.append(1)
        try:
            # Pretend the canvas is already bound, which is exactly the state
            # every switch after the first one starts from.
            canvas = QtWidgets.QWidget()
            editor._napari_rotation_canvas = canvas
            editor._napari_rotation_canvas_bound = True

            editor._finish_gallery_dataset_switch()

            self.assertEqual(
                len(restacks),
                1,
                "a dataset switch must restack the glass even when the Vispy "
                "canvas object is unchanged",
            )
            canvas.deleteLater()
        finally:
            editor.deleteLater()

    def test_canvas_filter_still_skips_rebinding_the_same_canvas(self) -> None:
        """The early return that caused this is correct on its own terms.

        It stops a duplicate event filter going onto one canvas. The fix
        decouples the restack from it rather than removing it.
        """

        editor = self.make_editor()
        restacks: list[int] = []
        editor.refresh_native_glass_materials = lambda: restacks.append(1)
        try:
            canvas = QtWidgets.QWidget()
            editor._napari_rotation_canvas = canvas

            class _Canvas:
                native = canvas

            class _QtViewer:
                canvas = _Canvas()

            class _Window:
                qt_viewer = _QtViewer()

            class _Viewer:
                window = _Window()

            editor.napari_viewer = _Viewer()
            editor._install_napari_rotation_canvas_filter()

            self.assertEqual(restacks, [])
            self.assertIs(editor._napari_rotation_canvas, canvas)
            canvas.deleteLater()
        finally:
            editor.napari_viewer = None
            editor.deleteLater()


class GalleryDatasetSwitchRepaintTests(unittest.TestCase):
    """Request a repaint without the ineffective resize workaround."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def make_editor(self) -> InitialStateBuilder:
        settings = QtCore.QSettings(
            str(self.root / "settings.ini"), QtCore.QSettings.IniFormat
        )
        return InitialStateBuilder(settings=settings, workspace_id=self.root.name)

    def test_switch_repairs_on_the_window_and_restores_its_size(self) -> None:
        editor = self.make_editor()
        try:
            editor.resize(640, 480)
            editor.show()
            self.app.processEvents()
            before = editor.window().size()

            outcome = editor._apply_canvas_repair_strategy()

            self.assertEqual(outcome, "update-requested")
            self.assertEqual(
                editor.window().size(),
                before,
                "the nudge must put the window back exactly where it was",
            )
        finally:
            editor.close()
            editor.deleteLater()

    def test_dataset_switch_runs_the_repair_by_default(self) -> None:
        """No environment variable required. Shipping default has to repair."""

        editor = self.make_editor()
        applied: list[str] = []
        editor._apply_canvas_repair_strategy = lambda: applied.append("ran") or "ran"
        try:
            editor._finish_gallery_dataset_switch()
            self.assertEqual(applied, ["ran"])
        finally:
            editor.deleteLater()

    def test_repair_can_still_be_switched_off_for_debugging(self) -> None:
        editor = self.make_editor()
        try:
            editor.resize(640, 480)
            editor.show()
            self.app.processEvents()
            with patch.dict(os.environ, {"CELL_GENESIS_CANVAS_REPAIR": "none"}):
                self.assertEqual(editor._apply_canvas_repair_strategy(), "disabled")
        finally:
            editor.close()
            editor.deleteLater()

class SliceIndexMappingTests(unittest.TestCase):
    """Raw TIFF slice index is not Napari's step index on an anisotropic stack.

    C. elegans has voxel_z 7 and 35 slices. Passing the raw index straight
    through made the slider cover world 0..34, about the first five slices, so
    every cell in the middle of the stack was unreachable and only the end of
    the slider showed anything.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def make_editor(self, *, voxel_z=7.0):
        from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id="zmap")
        editor.voxel_z.setValue(voxel_z)
        self.addCleanup(editor.deleteLater)
        return editor

    @staticmethod
    def dims(step, *, start=0.0, stop=245.0, ndim=3):
        from types import SimpleNamespace

        return SimpleNamespace(
            range=[(start, stop, step)] * ndim,
            current_step=(0,) * ndim,
        )

    def test_world_step_of_one_scales_the_raw_index(self) -> None:
        """The failing case: a layer with z step 1 next to a 7x volume."""

        editor = self.make_editor()
        dims = self.dims(1.0)
        self.assertEqual(editor._napari_z_step_for_slice(dims, 0, 0), 0)
        self.assertEqual(editor._napari_z_step_for_slice(dims, 0, 17), 119)
        self.assertEqual(editor._napari_z_step_for_slice(dims, 0, 34), 238)

    def test_matching_step_leaves_the_index_alone(self) -> None:
        editor = self.make_editor()
        dims = self.dims(7.0)
        self.assertEqual(editor._napari_z_step_for_slice(dims, 0, 17), 17)
        self.assertEqual(editor._napari_z_step_for_slice(dims, 0, 34), 34)

    def test_isotropic_data_is_unaffected(self) -> None:
        editor = self.make_editor(voxel_z=1.0)
        dims = self.dims(1.0)
        self.assertEqual(editor._napari_z_step_for_slice(dims, 0, 21), 21)

    def test_round_trip_returns_the_same_slice(self) -> None:
        editor = self.make_editor()
        for step in (1.0, 7.0, 0.5):
            dims = self.dims(step)
            for raw in (0, 1, 17, 34):
                mapped = editor._napari_z_step_for_slice(dims, 0, raw)
                self.assertEqual(
                    editor._napari_slice_for_z_step(dims, 0, mapped),
                    raw,
                    f"step={step} raw={raw}",
                )

    def test_middle_of_the_stack_is_reachable(self) -> None:
        """The whole point: slice 17 of 35 must be addressable."""

        editor = self.make_editor()
        dims = self.dims(1.0)
        reachable = {
            editor._napari_slice_for_z_step(
                dims, 0, editor._napari_z_step_for_slice(dims, 0, raw)
            )
            for raw in range(35)
        }
        self.assertEqual(reachable, set(range(35)))

    def test_unusable_range_falls_back_to_the_raw_index(self) -> None:
        from types import SimpleNamespace

        editor = self.make_editor()
        broken = SimpleNamespace(range=None, current_step=(0, 0, 0))
        self.assertEqual(editor._napari_z_step_for_slice(broken, 0, 12), 12)
        self.assertEqual(editor._napari_slice_for_z_step(broken, 0, 12), 12)
