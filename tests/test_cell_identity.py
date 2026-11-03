from __future__ import annotations

import copy
from dataclasses import dataclass
import unittest

from celluniverse_napari_app.core.models import CellRecord
from celluniverse_napari_app.tracking.cell_identity import CellIdentityIndex, node_id, parent_id


@dataclass
class Cell:
    name: str
    source_node_id: str = ""
    source_parent_id: str = ""
    lineage_root_id: str = ""
    lineage_color_rgb: tuple = (0.0, 1.0, 0.0)
    manual_lineage_linked: bool = False
    x: float = 1.0
    y: float = 2.0
    z: float = 3.0


class CellIdentityTests(unittest.TestCase):
    def test_continuation_and_division_keep_short_numbers_without_recoloring(self):
        frames = {0: [Cell("mother", "a")], 1: [Cell("mother", "a")],
                  2: [Cell("daughter one", "a0", "a"), Cell("daughter two", "a1", "a")],
                  3: [Cell("daughter one", "a0", "a")]}
        before = copy.deepcopy(frames)
        index = CellIdentityIndex.from_frames(frames)
        self.assertEqual(index.for_cell(frames[0][0]).label, "0")
        self.assertEqual(index.for_cell(frames[1][0]).label, "0")
        self.assertEqual([index.for_cell(c).label for c in frames[2]], ["1\u21900", "2\u21900"])
        self.assertEqual(index.for_cell(frames[3][0]).label, "1\u21900")
        self.assertEqual(frames, before)

    def test_deep_branch_uses_decimal_ids_instead_of_an_ever_longer_path(self):
        frames = {0: [Cell("root", "a")]}
        for frame in range(1, 30):
            frames[frame] = [Cell("daughter", "a" + "0" * frame, "a" + "0" * (frame - 1))]
        index = CellIdentityIndex.from_frames(frames)
        self.assertEqual(index.for_cell(frames[29][0]).label, "29\u219028")

    def test_reopen_and_csv_row_reorder_produce_the_same_numbers(self):
        frames = {7: [Cell("B", "B"), Cell("A", "A")],
                  9: [Cell("D", "D", "A"), Cell("C", "C", "A")]}
        index = CellIdentityIndex.from_frames(frames)
        reordered = {frame: list(reversed(copy.deepcopy(cells))) for frame, cells in reversed(list(frames.items()))}
        reopened = CellIdentityIndex.from_frames(reordered)
        original = {cell.source_node_id: index.for_cell(cell).label for cells in frames.values() for cell in cells}
        self.assertEqual(original, {cell.source_node_id: reopened.for_cell(cell).label
                                    for cells in reordered.values() for cell in cells})

    def test_update_keeps_existing_numbers_even_when_earlier_frames_arrive(self):
        cell = Cell("later", "L")
        index = CellIdentityIndex.from_frames({4: [cell]})
        number = index.for_cell(cell).number
        CellIdentityIndex.from_frames({0: [Cell("earlier", "E")], 4: [cell]}, previous=index)
        self.assertEqual(index.for_cell(cell).number, number)

    def test_independent_reused_names_are_separate_observations(self):
        frames = {0: [Cell("M001")], 1: [Cell("M001")]}
        index = CellIdentityIndex.from_frames(frames)
        self.assertNotEqual(index.for_cell(frames[0][0]).number, index.for_cell(frames[1][0]).number)
        self.assertIsNone(index.for_cell(frames[1][0]).parent_number)
        self.assertEqual(node_id(frames[0][0]), "")

    def test_tracker_raw_aliases_and_missing_mother_are_supported(self):
        cell = CellRecord("f7", "old name", 1, 2, 3, 4, 5, 6, 0, 0, 0,
                          {"track_id": "daughter", "motherId": "mother"})
        index = CellIdentityIndex.from_frames({7: [cell]})
        self.assertEqual(node_id(cell), "daughter")
        self.assertEqual(parent_id(cell), "mother")
        self.assertEqual(index.for_cell(cell).label, "1\u21900")

    def test_independent_detector_serial_imports_need_recorded_link_evidence(self):
        for serial in ("M001", "frame_cell_001"):
            cells = [Cell(serial, serial), Cell(serial, serial)]
            index = CellIdentityIndex.from_frames({0: cells[:1], 1: cells[1:]})
            self.assertNotEqual(index.for_cell(cells[0]).number, index.for_cell(cells[1]).number)
            self.assertEqual(node_id(cells[0]), "")
            cells[0].manual_lineage_linked = True
            self.assertEqual(node_id(cells[0]), serial)
            cells[1].source_parent_id = "recorded mother"
            self.assertEqual(node_id(cells[1]), serial)

    def test_conflicting_parents_and_cycles_do_not_create_plausible_edges(self):
        frames = {0: [Cell("A", "A", "B"), Cell("B", "B", "A"), Cell("C", "C", "X")],
                  1: [Cell("C", "C", "Y")]}
        index = CellIdentityIndex.from_frames(frames)
        self.assertTrue(all(index.for_cell(cell).parent_number is None for cells in frames.values() for cell in cells))

    def test_duplicate_ids_are_not_rendered_as_one_cell(self):
        frames = {0: [Cell("A", "A")], 1: [Cell("A", "A"), Cell("A", "A")]}
        index = CellIdentityIndex.from_frames(frames)
        self.assertEqual(len({index.for_cell(cell).number for cells in frames.values() for cell in cells}), 3)


class CellNumberOverlayTests(unittest.TestCase):
    def test_real_layer_labels_scale_keep_selection_and_never_recolor_centers(self):
        import numpy as np
        from celluniverse_napari_app.editor.initial_state_tool import _redirect_napari_appdirs_to_tmp
        _redirect_napari_appdirs_to_tmp()
        from napari.components import ViewerModel
        from celluniverse_napari_app.ui.cell_numbers import CellNumberOverlay

        viewer = ViewerModel(ndisplay=3)
        cells = [Cell("mother", "a"), Cell("daughter", "a0", "a")]
        original = viewer.add_points([[3, 2, 1], [5, 4, 2]], size=2,
                                     face_color=[[0, 1, 0, 1], [.1, .1, .1, 1]])
        old_colors, old_size = original.face_color.copy(), original.size.copy()
        identity = CellIdentityIndex.from_frames({0: cells[:1], 1: cells[1:]})
        overlay = CellNumberOverlay(viewer)
        overlay.refresh(cells, identity=identity, center_size=2, scale=(4, 1, 1),
                        colors=original.face_color)
        self.assertEqual(list(overlay.layer.features["label"]), ["0", "1"])
        np.testing.assert_array_equal(original.face_color, old_colors)
        np.testing.assert_array_equal(original.size, old_size)
        self.assertIs(viewer.layers.selection.active, original)
        self.assertFalse(overlay.layer.editable)
        self.assertEqual(overlay.layer.text.anchor, "center")
        self.assertEqual(overlay.layer.text.blending, "translucent_no_depth")
        viewer.camera.zoom = 40
        self.assertTrue(1 <= overlay.layer.text.size <= 7)
        np.testing.assert_allclose(overlay.layer.text.color._values[:, :3], original.face_color[:, :3])
        previous = overlay.layer
        # Reproduce a stale asynchronous slice from the larger previous frame.
        previous._indices_view = np.array([0, 1])
        overlay.refresh(cells[:1], identity=identity, center_size=2)
        self.assertIsNot(overlay.layer, previous)
        self.assertEqual(list(overlay.layer._view_text), ["0"])
        overlay.refresh(cells, identity=identity, visible=False)
        self.assertFalse(overlay.layer.visible)
        viewer.layers.clear()
        overlay.refresh(cells, identity=identity)
        self.assertIn(overlay.layer, viewer.layers)
        overlay.close()
        self.assertFalse(overlay.layer.visible)
