from __future__ import annotations

import os
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")

import numpy as np
from qtpy import QtCore, QtWidgets
from celluniverse_napari_app.editor import initial_state_tool as module
from napari.components import ViewerModel
from test_3d_edit_performance import make_cell


class IncrementalDeleteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.editor = module.InitialStateBuilder(settings=QtCore.QSettings(str(root / "settings.ini"), QtCore.QSettings.IniFormat))
        editor = self.editor
        editor._close_approved = True
        editor._recovery_prompt_handled = True
        editor._initializer_recovery_path = lambda: root / "draft.json"
        editor.volume = np.zeros((16, 32, 32), dtype=np.uint8)
        editor.volume_path = root / "f1.tif"
        editor.cells = [make_cell(i) for i in range(130)]
        editor.selected_index = 63
        editor._interaction_mode = "edit"
        editor.napari_viewer = ViewerModel(ndisplay=3)
        editor._sync_napari_volume(force=False)
        editor._reload_list(select=63, refresh=False)

    def tearDown(self):
        self.editor.close()
        self.editor.deleteLater()
        self.temp.cleanup()

    def assert_rings_match_cells(self):
        editor = self.editor
        expected = {c.name for c in editor.cells if c is not editor.selected_cell}
        owners = [name for names in editor._background_ring_layer_cells.values() for name in names]
        self.assertEqual(set(owners), expected)
        for name in expected:
            self.assertEqual(owners.count(name), 3)
        for name, owners in editor._background_ring_layer_cells.items():
            if owners:
                self.assertEqual(len(editor.napari_viewer.layers[name]._studio_contour_paths), len(owners))

    def test_delete_does_not_sync_volume_or_rebuild_other_shells(self):
        editor = self.editor
        volume_layer = editor._napari_volume_layer()
        volume_data = volume_layer.data
        writes = {}
        for layer in list(editor.napari_viewer.layers):
            writes[layer.name] = 0
            layer.events.data.connect(lambda event, name=layer.name: writes.__setitem__(name, writes[name] + 1))
        with patch.object(editor, "_sync_napari_volume", wraps=editor._sync_napari_volume) as volume_sync, \
             patch.object(module, "make_cell_rings", wraps=module.make_cell_rings) as rings:
            start = time.perf_counter()
            editor.delete_selected()
            elapsed = time.perf_counter() - start
        print(f"[delete-benchmark] cells=130 elapsed={elapsed:.4f}s ring_calls={rings.call_count} volume_sync={volume_sync.call_count}", flush=True)
        self.assertEqual(volume_sync.call_count, 0)
        self.assertLessEqual(rings.call_count, 2)  # Only newly selected geometry.
        self.assertIs(editor._napari_volume_layer(), volume_layer)
        self.assertIs(volume_layer.data, volume_data)
        self.assertEqual(writes["real frame volume"], 0)
        self.assertEqual(writes["manual ellipsoid rings"], 0)
        self.assertEqual(writes["manual ellipsoid rings 0002"], 0)
        self.assertIsNone(editor.selected_cell)  # Deleting a cell never selects another implicitly.
        self.assert_rings_match_cells()

    def test_delete_then_select_across_old_chunk_boundaries(self):
        editor = self.editor
        for target in (63, 62, 64, 0, 126):
            editor._select_existing_cell(min(target, len(editor.cells) - 1))
            editor.delete_selected()
            self.assert_rings_match_cells()
        for target in (0, 63, 124, 62):
            editor._select_existing_cell(target)
            self.assert_rings_match_cells()

    def test_delete_undo_and_draft_keep_the_deleted_cell_recoverable(self):
        editor = self.editor
        editor.delete_selected()
        self.assertTrue(editor._manual_cell_edits_pending)
        self.assertTrue(editor._recovery_autosave_timer.isActive())
        self.assertEqual(len(editor.cells), 129)
        self.assertTrue(editor._flush_initializer_recovery_draft(force=True))
        payload = json.loads(editor._initializer_recovery_path().read_text())
        self.assertEqual(len(payload["working_cells_by_index"]["0"]), 129)
        editor.undo_last_lineage_repair()
        self.assertEqual(len(editor.cells), 130)
        self.assertIsNone(editor.selected_cell)  # Undo restores geometry, not an implicit user pick.
        self.assert_rings_match_cells()

    def test_delete_last_cell_and_empty_scene(self):
        editor = self.editor
        editor.cells = editor.cells[:2]
        editor._mark_background_rings_dirty()
        editor._reload_list(select=1, refresh=False)
        for count in (1, 0):
            editor._select_existing_cell(len(editor.cells) - 1)
            editor.delete_selected()
            self.assertEqual(len(editor.cells), count)
            self.assert_rings_match_cells()
        self.assertEqual(editor.selected_index, -1)
        rings = editor.napari_viewer.layers["selected ellipsoid rings"]
        controls = editor.napari_viewer.layers["selected 3D center and XYZ handles"]
        self.assertFalse(rings.visible)
        self.assertEqual(len(rings.data[0]), 0)
        self.assertFalse(controls.visible)
        self.assertEqual(len(controls.data), 0)
        self.assertFalse(controls.selected_data)

    def test_delete_hidden_shells_rebuilds_on_show_without_stale_paths(self):
        editor = self.editor
        editor.ellipsoid_visibility_button.setChecked(False)
        editor.toggle_ellipsoid_shells()
        editor._select_existing_cell(66)
        editor.delete_selected()
        editor.ellipsoid_visibility_button.setChecked(True)
        editor.toggle_ellipsoid_shells()
        self.assert_rings_match_cells()

    def test_dense_to_full_scene_restores_previously_hidden_shells(self):
        editor = self.editor
        with patch.object(module, "DENSE_SCENE_CELL_THRESHOLD", 129), \
             patch.object(module, "DENSE_SCENE_SHELL_BUDGET", 64):
            editor._mark_background_rings_dirty()
            editor.update_napari_edit_layers()
            self.assertEqual(len(editor._background_ring_subset_indices), 64)
            editor.delete_selected()
            self.assert_rings_match_cells()
            self.assertEqual(editor._background_ring_subset_indices, ())

    def test_gt_delete_tracks_source_row_without_touching_working_reference(self):
        editor = self.editor
        editor._gallery_result_source = Path(self.temp.name) / "annotations.csv"
        editor._editing_source = "annotations"
        editor.selected_cell.source_csv_row = 63
        working = make_cell(999)
        editor._working_cells_by_index[0] = [working]
        editor._store_sequence_editable_cells()
        editor._sync_napari_cells()
        cached_rings = editor._gallery_frame_ring_paths(0, editor._layer_scale())
        reference = editor.napari_viewer.layers[module.GALLERY_CELLS_RING_LAYER_NAME]
        reference_data = reference.data
        reference_changed = Mock()
        reference.events.data.connect(reference_changed)
        with patch.object(editor, "_offer_gallery_delete_mode", return_value=False), \
             patch.object(editor, "_sync_napari_volume") as volume_sync:
            editor.delete_selected()
        volume_sync.assert_not_called()
        self.assertEqual(editor._gallery_deleted_source_rows, {63})
        self.assertEqual(len(editor._sequence_editable_cells_by_index[0]), 129)
        self.assertEqual(editor._working_cells_by_index[0], [working])
        reference_changed.assert_not_called()
        for actual, expected in zip(reference.data, reference_data):
            np.testing.assert_array_equal(actual, expected)
        self.assert_rings_match_cells()
        with patch.object(module, "make_cell_rings", wraps=module.make_cell_rings) as rings:
            editor._select_existing_cell(1)
        self.assertLessEqual(rings.call_count, 1)
        self.assertIs(editor._gallery_ring_cache_by_index[0][2][63], cached_rings[64])
        self.assert_rings_match_cells()
