from __future__ import annotations

import os
import tempfile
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
from qtpy import QtCore, QtWidgets

from celluniverse_napari_app.initial_state_tool import (
    InitialStateBuilder,
    discover_tiff_sequence,
    infer_tiff_frame_number,
    native_contrast_limits,
    natural_tiff_sort_key,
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


class TiffSequenceDiscoveryTests(unittest.TestCase):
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


@unittest.skipIf(ViewerModel is None, "Napari runtime is not available")
class TiffSequenceEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def make_editor(self) -> InitialStateBuilder:
        editor = InitialStateBuilder()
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

            editor.set_sequence_index(2)
            self.wait_for_loaded_frame(editor, 2, 1)

            self.assertEqual(editor.current_volume_index, 2)
            self.assertEqual(editor.volume_path.name, "t10.tif")
            self.assertEqual(editor.frame_spin.value(), 10)
            self.assertEqual(editor.sequence_slider.value(), 2)
            self.assertEqual(editor.napari_viewer.dims.current_step[0], 2)
            self.assertTrue(np.all(editor.volume == 1))
            np.testing.assert_allclose(image_layer.contrast_limits, (1.0, 2.0))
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
            from celluniverse_napari_app import initial_state_tool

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
            with patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(self.root)):
                editor.choose_tiff_folder()
            editor.load_tiff_folder.assert_called_once_with(self.root)
        finally:
            editor.close()

    def test_choose_single_tiff_keeps_legacy_file_dialog_path(self) -> None:
        path = self.root / "single_7.tif"
        editor = self.make_editor()
        try:
            editor.load_tif = Mock()
            with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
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

    def test_c_elegans_tiff_restores_dataset_scale_after_biohub_values(self) -> None:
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
            self.assertIn("C. elegans dataset fallback", editor.voxel_status.text())

            self.attach_viewer_and_sync_volume(editor)
            layer = editor._napari_volume_layer()
            np.testing.assert_allclose(layer.scale, (7.0, 1.0, 1.0))
            self.assertEqual(str(layer.interpolation3d), "linear")
        finally:
            editor.close()


if __name__ == "__main__":
    unittest.main()
