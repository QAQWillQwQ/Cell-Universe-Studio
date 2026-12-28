from __future__ import annotations

import copy
from dataclasses import dataclass
import unittest

from celluniverse_napari_app.tracking.manual_lineage import initialize_roots, link_cells, validate_lineage


@dataclass
class Cell:
    """Deliberately no Qt/Napari import: the lineage model stays standalone."""

    name: str
    source_node_id: str = ""
    source_parent_id: str = ""
    lineage_root_id: str = ""
    lineage_color_rgb: tuple[float, float, float] | None = None
    manual_lineage_linked: bool = False
    frame: int = 1
    x: float = 10.5
    y: float = 15.5
    z: float = 20.5
    source_csv_row: int = 42
    notes: str = "keep my annotation"
    cell_labels: tuple[str, ...] = ()


class ManualLineageTests(unittest.TestCase):
    def test_abnormal_links_require_explicit_labels_on_all_sources(self):
        labelled = Cell("light", cell_labels=("Abnormal Spheroid",))
        cells = {0: [labelled, Cell("ordinary")], 1: [Cell("result", cell_labels=labelled.cell_labels)]}
        self.assertUnchangedOnError(cells, 0, (0, 1), 1, [0])
        self.assertUnchangedOnError(cells, 0, 1, 1, [0])
        self.assertUnchangedOnError(cells, 0, 0, 1, [0, 3])

    def test_abnormal_label_follows_only_selected_results_and_keeps_other_labels(self):
        from celluniverse_napari_app.tracking.manual_lineage import replace_link_cells
        label = "Abnormal Spheroid"
        cells = {19: [Cell("light", frame=20, cell_labels=(label, "source note"))],
                 20: [Cell("a", frame=21, cell_labels=("custom",)), Cell("b", frame=21),
                      Cell("c", frame=21, cell_labels=(label,))],
                 21: [Cell("a", frame=22)]}
        original = copy.deepcopy(cells)
        result = replace_link_cells(cells, 19, (0,), 20, [2, 0])
        self.assertEqual(result.changed_cells, ((19, 0), (20, 0), (20, 2)))
        self.assertEqual(cells[20][0].cell_labels, ("custom", label))
        self.assertEqual(cells[20][2].cell_labels, (label,))
        for index in (0, 2):
            self.assertEqual(cells[20][index].abnormal_sources, (cells[19][0].abnormal_observation_id,))
        self.assertEqual(cells[20][1], original[20][1])
        self.assertEqual(cells[21], original[21])
        self.assertFalse(link_cells(cells, 19, 0, 20, [0, 2]).changed)
        validate_lineage(cells)

    def test_abnormal_history_can_return_to_parent_without_rewriting_records(self):
        cells = {8: [Cell("A")],
                 9: [Cell("A0", source_parent_id="A"), Cell("A1", source_parent_id="A")],
                 10: [Cell("A0", source_parent_id="A"), Cell("A1", source_parent_id="A")],
                 11: [Cell("A", cell_labels=("Abnormal Spheroid",))],
                 16: [Cell("A")],
                 17: [Cell("A0", source_parent_id="A"), Cell("A1", source_parent_id="A")]}
        before = copy.deepcopy(cells)
        validate_lineage(cells)
        self.assertEqual(cells, before)
        cells[11][0].cell_labels = ()
        with self.assertRaisesRegex(ValueError, "daughter first frame 10; mother last frame 17"):
            validate_lineage(cells)

    def test_abnormal_exception_is_local_to_related_track_and_interval(self):
        cells = {0: [Cell("A", cell_labels=("Abnormal Spheroid",))],
                 9: [Cell("B", source_parent_id="A"), Cell("other", cell_labels=("Abnormal Spheroid",))],
                 11: [Cell("A")],
                 20: [Cell("B", source_parent_id="A", cell_labels=("Abnormal Spheroid",))]}
        with self.assertRaises(ValueError):
            validate_lineage(cells)
        for label in ("Abnormal Spheroid", "Abnormal Tetraploid", "Abnormal Spheriod"):
            cells[9][0].cell_labels = (label,)
            validate_lineage(cells)

    def test_abnormal_labels_do_not_hide_structural_corruption(self):
        for cells in (
            {0: [Cell("A", cell_labels=("Abnormal Spheroid",)), Cell("A")]},
            {0: [Cell("A", source_parent_id="B", cell_labels=("Abnormal Spheroid",)),
                 Cell("B", source_parent_id="A")]},
            {0: [Cell("A", source_parent_id="B", cell_labels=("Abnormal Spheroid",))],
             1: [Cell("A", source_parent_id="C")]},
        ):
            with self.assertRaises(ValueError):
                validate_lineage(cells)

    def assertUnchangedOnError(self, cells, *args):
        original = copy.deepcopy(cells)
        with self.assertRaises(ValueError):
            link_cells(cells, *args)
        self.assertEqual(cells, original)

    def test_roots_have_distinct_deterministic_colors_and_ignore_empty_frames(self):
        cells = {0: [], 7: [Cell("A"), Cell("B")], 8: [Cell("C")]}
        other = copy.deepcopy(cells)
        result = initialize_roots(cells)
        initialize_roots(other)
        self.assertTrue(result.changed)
        self.assertEqual(cells, other)
        self.assertEqual(len({cell.lineage_color_rgb for frame in cells.values() for cell in frame}), 3)
        self.assertEqual(cells[7][0].lineage_root_id, "A")
        self.assertFalse(cells[7][0].manual_lineage_linked)
        self.assertFalse(initialize_roots(cells).changed)

    def test_detector_serial_is_not_a_binary_parent(self):
        name = "SPIMA_t001_cell_001"
        cell = Cell(name, source_node_id=name, source_parent_id=name[:-1], lineage_root_id="SPIMA_t001_cell_0")
        initialize_roots({0: [cell]})
        self.assertEqual(cell.name, name + "_1")
        self.assertEqual(cell.source_node_id, name + "_1")
        self.assertEqual(cell.lineage_root_id, name + "_1")
        self.assertEqual(cell.source_parent_id, "")

    def test_serial_roots_get_a_namespace_separate_from_other_founders(self):
        cells = {0: [Cell("SPIMA_t001_cell_001"), Cell("SPIMA_t001_cell_0010")],
                 1: [Cell("nextA"), Cell("nextB")]}
        initialize_roots(cells)
        result = link_cells(cells, 0, 0, 1, [0, 1])
        self.assertEqual(result.child_ids, ("SPIMA_t001_cell_001_10", "SPIMA_t001_cell_001_11"))
        self.assertNotIn(cells[0][1].source_node_id, result.child_ids)

    def test_root_normalization_avoids_an_existing_name(self):
        name = "SPIMA_t001_cell_001"
        cells = {0: [Cell(name), Cell(name + "_1")]}
        initialize_roots(cells)
        self.assertEqual(cells[0][0].name, name + "_manual2_1")

    def test_known_cpp_tracks_and_colors_stay_one_family(self):
        cells = {0: [Cell("1_1")], 1: [Cell("1_10", source_parent_id="1_1"), Cell("1_11", source_parent_id="1_1")],
                 2: [Cell("1_10", source_parent_id="1_1")]}
        initialize_roots(cells)
        self.assertEqual([cell.name for frame in cells.values() for cell in frame], ["1_1", "1_10", "1_11", "1_10"])
        self.assertEqual({cell.lineage_root_id for frame in cells.values() for cell in frame}, {"1_1"})
        self.assertTrue(all(cell.manual_lineage_linked for frame in cells.values() for cell in frame))
        self.assertEqual(len({cell.lineage_color_rgb for frame in cells.values() for cell in frame}), 1)

    def test_known_serial_named_cpp_track_is_not_renamed_or_orphaned(self):
        name = "SPIMA_t001_cell_001"
        cells = {0: [Cell(name, source_parent_id=name[:-1])],
                 1: [Cell(name + "0", source_parent_id=name), Cell(name + "1", source_parent_id=name)]}
        initialize_roots(cells)
        self.assertEqual(cells[0][0].name, name)
        self.assertEqual(cells[0][0].source_parent_id, "")
        self.assertEqual(cells[1][0].source_parent_id, name)
        self.assertEqual(cells[1][0].lineage_root_id, name)

    def test_explicit_founder_outside_loaded_frames_is_preserved(self):
        cells = {5: [Cell("A", lineage_root_id="founder")],
                 6: [Cell("A0", source_parent_id="A", lineage_root_id="founder")]}
        initialize_roots(cells)
        self.assertEqual(cells[5][0].lineage_root_id, "founder")
        self.assertEqual(cells[6][0].lineage_root_id, "founder")
        self.assertEqual(cells[5][0].lineage_color_rgb, cells[6][0].lineage_color_rgb)

    def test_known_daughters_with_missing_earlier_frame_remain_marked(self):
        cells = {5: [Cell("1_10", source_parent_id="1_1"), Cell("1_11", source_parent_id="1_1")]}
        initialize_roots(cells)
        self.assertTrue(all(cell.manual_lineage_linked for cell in cells[5]))
        self.assertEqual([cell.lineage_root_id for cell in cells[5]], ["1_1", "1_1"])

    def test_saved_known_family_color_survives_partial_reload(self):
        color = (0.2, 1.0, 0.5)
        cells = {5: [Cell("1_10", source_parent_id="1_1", lineage_color_rgb=color,
                          manual_lineage_linked=True)]}
        initialize_roots(cells)
        self.assertEqual(cells[5][0].lineage_color_rgb, color)
        self.assertFalse(initialize_roots(cells).changed)

    def test_conflicting_imported_family_colors_are_separated(self):
        color = (0.2, 1.0, 0.5)
        cells = {0: [Cell("A", lineage_color_rgb=color, manual_lineage_linked=True),
                     Cell("B", lineage_color_rgb=color, manual_lineage_linked=True)]}
        initialize_roots(cells)
        self.assertEqual(cells[0][0].lineage_color_rgb, color)
        self.assertNotEqual(cells[0][1].lineage_color_rgb, color)
        self.assertFalse(initialize_roots(cells).changed)

    def test_split_exactly_matches_cpp_zero_one_suffix_and_is_idempotent(self):
        cells = {0: [Cell("1_1")], 1: [Cell("other1"), Cell("other2")]}
        result = link_cells(cells, 0, 0, 1, [1, 0])
        self.assertTrue(result.changed)
        self.assertEqual(result.mother_id, "1_1")
        self.assertEqual(result.child_ids, ("1_10", "1_11"))
        self.assertEqual([cell.name for cell in cells[1]], ["1_10", "1_11"])
        self.assertEqual([cell.source_parent_id for cell in cells[1]], ["1_1", "1_1"])
        self.assertTrue(all(cell.manual_lineage_linked for frame in cells.values() for cell in frame))
        self.assertFalse(link_cells(cells, 0, 0, 1, [0, 1]).changed)
        self.assertFalse(link_cells(cells, 0, 0, 1, [1, 0]).changed)

    def test_continuation_keeps_id_and_original_division_parent(self):
        cells = {0: [Cell("1_1")],
                 1: [Cell("1_10", source_parent_id="1_1"), Cell("1_11", source_parent_id="1_1")],
                 2: [Cell("newDetection")]}
        link_cells(cells, 1, 0, 2, [0])
        self.assertEqual(cells[2][0].name, "1_10")
        self.assertEqual(cells[2][0].source_parent_id, "1_1")
        self.assertEqual(cells[2][0].lineage_root_id, "1_1")
        self.assertFalse(link_cells(cells, 1, 0, 2, [0]).changed)

    def test_root_continuation_does_not_create_a_self_parent_cycle(self):
        cells = {0: [Cell("A")], 1: [Cell("B")]}
        link_cells(cells, 0, 0, 1, [0])
        self.assertEqual(cells[1][0].name, "A")
        self.assertEqual(cells[1][0].source_parent_id, "")
        self.assertFalse(link_cells(cells, 0, 0, 1, [0]).changed)

    def test_frame_numbers_need_not_be_dataset_indices(self):
        cells = {3: [Cell("A", frame=107)], 4: [Cell("B", frame=109)]}
        link_cells(cells, 3, 0, 4, [0])
        self.assertEqual(cells[4][0].frame, 109)
        self.assertEqual(cells[4][0].name, "A")

    def test_reverse_linking_rebases_recorded_future_descendants(self):
        cells = {0: [Cell("A")], 1: [Cell("B")],
                 2: [Cell("C"), Cell("D")], 3: [Cell("E"), Cell("F"), Cell("G")]}
        link_cells(cells, 1, 0, 2, [0, 1])
        link_cells(cells, 2, 0, 3, [0, 1])
        link_cells(cells, 2, 1, 3, [2])
        link_cells(cells, 0, 0, 1, [0])
        self.assertEqual([cell.name for cell in cells[2]], ["A0", "A1"])
        self.assertEqual([cell.name for cell in cells[3]], ["A00", "A01", "A1"])
        self.assertEqual([cell.source_parent_id for cell in cells[3]], ["A0", "A0", "A"])
        self.assertEqual({cell.lineage_root_id for frame in cells.values() for cell in frame}, {"A"})
        self.assertEqual(len({cell.lineage_color_rgb for frame in cells.values() for cell in frame}), 1)

    def test_each_selected_daughter_subtree_is_rebased_separately(self):
        cells = {0: [Cell("A")], 1: [Cell("B"), Cell("C")],
                 2: [Cell("B0", source_parent_id="B"), Cell("B1", source_parent_id="B"), Cell("C")]}
        link_cells(cells, 0, 0, 1, [0, 1])
        self.assertEqual([cell.name for cell in cells[2]], ["A00", "A01", "A1"])
        self.assertEqual([cell.source_parent_id for cell in cells[2]], ["A0", "A0", "A"])

    def test_explicit_nonbinary_descendant_ids_get_cpp_branch_paths(self):
        cells = {0: [Cell("A")], 1: [Cell("B")],
                 2: [Cell("opaqueY", source_parent_id="B"), Cell("opaqueX", source_parent_id="B")]}
        link_cells(cells, 0, 0, 1, [0])
        self.assertEqual([cell.name for cell in cells[2]], ["A1", "A0"])
        self.assertEqual([cell.source_parent_id for cell in cells[2]], ["A", "A"])

    def test_failed_selection_never_changes_even_uninitialized_inputs(self):
        for args in ((0, 0, 0, [0]), (1, 0, 0, [0]), (0, 0, 2, [0]),
                     (0, -1, 1, [0]), (0, 2, 1, [0]), (0, 0, 1, []),
                     (0, 0, 1, [0, 0]), (0, 0, 1, [0, 1, 2]), (0, 0, 1, [-1]),
                     (0, 0, 1, [9])):
            with self.subTest(args=args):
                self.assertUnchangedOnError({0: [Cell("A")], 1: [Cell("B"), Cell("C"), Cell("D")]}, *args)

    def test_existing_incoming_parent_is_not_silently_overwritten(self):
        cells = {0: [Cell("A"), Cell("B")], 1: [Cell("B0", source_parent_id="B")]}
        self.assertUnchangedOnError(cells, 0, 0, 1, [0])

    def test_existing_incoming_continuation_is_not_silently_overwritten(self):
        cells = {0: [Cell("A"), Cell("B")], 1: [Cell("B")]}
        self.assertUnchangedOnError(cells, 0, 0, 1, [0])

    def test_existing_outgoing_links_require_undo_before_replacement(self):
        cells = {0: [Cell("A")], 1: [Cell("B"), Cell("C"), Cell("D")]}
        link_cells(cells, 0, 0, 1, [0, 1])
        self.assertUnchangedOnError(cells, 0, 0, 1, [0])
        self.assertUnchangedOnError(cells, 0, 0, 1, [0, 2])
        self.assertUnchangedOnError(cells, 0, 0, 1, [2])

    def test_continuation_cannot_be_silently_replaced_with_split(self):
        cells = {0: [Cell("A")], 1: [Cell("B"), Cell("C")]}
        link_cells(cells, 0, 0, 1, [0])
        self.assertUnchangedOnError(cells, 0, 0, 1, [0, 1])

    def test_collision_with_unrelated_founder_is_atomic(self):
        cells = {0: [Cell("1_1"), Cell("1_10")], 1: [Cell("B"), Cell("C")]}
        self.assertUnchangedOnError(cells, 0, 0, 1, [0, 1])

    def test_collision_in_later_descendant_frame_is_atomic(self):
        cells = {0: [Cell("A")], 1: [Cell("B")],
                 2: [Cell("B0", source_parent_id="B"), Cell("A0")]}
        self.assertUnchangedOnError(cells, 0, 0, 1, [0])

    def test_duplicate_id_and_cycles_are_atomic(self):
        for cells in ({0: [Cell("A")], 1: [Cell("B"), Cell("B")]},
                      {0: [Cell("A", source_parent_id="B")], 1: [Cell("B", source_parent_id="A")]}):
            with self.subTest(cells=cells):
                original = copy.deepcopy(cells)
                with self.assertRaises(ValueError):
                    initialize_roots(cells)
                self.assertEqual(cells, original)

    def test_conflicting_parent_metadata_is_rejected_without_changes(self):
        cells = {0: [Cell("A")], 1: [Cell("B", source_parent_id="X")],
                 2: [Cell("B", source_parent_id="Y")]}
        self.assertUnchangedOnError(cells, 0, 0, 1, [0])

    def test_cell_identity_geometry_and_csv_provenance_are_preserved(self):
        mother, daughter = Cell("A"), Cell("B")
        cells = {0: [mother], 1: [daughter]}
        link_cells(cells, 0, 0, 1, [0])
        self.assertIs(cells[0][0], mother)
        self.assertIs(cells[1][0], daughter)
        self.assertEqual((daughter.x, daughter.y, daughter.z), (10.5, 15.5, 20.5))
        self.assertEqual(daughter.source_csv_row, 42)
        self.assertEqual(daughter.notes, "keep my annotation")

    def test_link_leaves_uninitialized_unrelated_and_earlier_observations_unchanged(self):
        serial = "SPIMA_t003_cell_007"
        cells = {
            0: [Cell("A"), Cell("earlier")],
            1: [Cell("A"), Cell("sameFrame")],
            2: [Cell("B"), Cell(serial, source_parent_id=serial[:-1],
                                 lineage_root_id="old imported root",
                                 lineage_color_rgb=(0.2, 0.4, 0.8))],
            8: [Cell("unrelatedLater")],
        }
        before = copy.deepcopy(cells)
        result = link_cells(cells, 1, 0, 2, [0])
        self.assertEqual(set(result.changed_cells), {(1, 0), (2, 0)})
        for frame, index in ((0, 0), (0, 1), (1, 1), (2, 1), (8, 0)):
            self.assertEqual(cells[frame][index], before[frame][index])
        self.assertEqual(cells[2][0].source_node_id, "A")

    def test_exact_link_is_a_noop_even_with_uninitialized_cells_and_shared_family_color(self):
        color = (0.25, 0.5, 0.75)
        cells = {
            0: [Cell("Q", source_node_id="Q", lineage_root_id="Q",
                     lineage_color_rgb=color, manual_lineage_linked=True),
                Cell("A", source_node_id="A", lineage_root_id="A",
                     lineage_color_rgb=color, manual_lineage_linked=True)],
            1: [Cell("A", source_node_id="A", lineage_root_id="A",
                     lineage_color_rgb=color, manual_lineage_linked=True),
                Cell("SPIMA_t002_cell_008")],
            5: [Cell("later")],
        }
        before = copy.deepcopy(cells)
        result = link_cells(cells, 0, 1, 1, [0])
        self.assertFalse(result.changed)
        self.assertEqual(result.changed_cells, ())
        self.assertEqual(cells, before)

    def test_rebased_descendants_change_without_normalizing_other_cells(self):
        cells = {
            0: [Cell("A"), Cell("unrelatedMother")],
            1: [Cell("B"), Cell("SPIMA_t002_cell_002")],
            2: [Cell("B0", source_parent_id="B"), Cell("B1", source_parent_id="B"),
                Cell("SPIMA_t003_cell_003")],
        }
        before = copy.deepcopy(cells)
        result = link_cells(cells, 0, 0, 1, [0])
        self.assertEqual(set(result.changed_cells), {(0, 0), (1, 0), (2, 0), (2, 1)})
        for frame, index in ((0, 1), (1, 1), (2, 2)):
            self.assertEqual(cells[frame][index], before[frame][index])
        self.assertEqual([cell.name for cell in cells[2][:2]], ["A0", "A1"])

    def test_one_binary_existing_branch_retains_its_original_one_suffix(self):
        cells = {0: [Cell("A")], 1: [Cell("B")], 2: [Cell("B1", source_parent_id="B")]}
        link_cells(cells, 0, 0, 1, [0])
        self.assertEqual(cells[2][0].name, "A1")

    def test_reparent_updates_every_descendant_through_frame_171_without_touching_other_family(self):
        cells = {0: [Cell("A"), Cell("Q")]}
        leaves = {"B": ""}
        for frame in range(1, 171):
            if frame % 20 == 0:
                mother = sorted(leaves)[0]
                del leaves[mother]
                leaves.update({mother + "0": mother, mother + "1": mother})
            cells[frame] = [Cell(node, source_parent_id=parent, frame=frame + 1,
                                 source_csv_row=frame * 100 + i, x=frame + i)
                            for i, (node, parent) in enumerate(leaves.items())] + [Cell("Q", frame=frame + 1)]
        initialize_roots(cells)
        before = copy.deepcopy(cells)
        link_cells(cells, 0, 0, 1, [0])
        validate_lineage(cells)
        for frame in range(1, 171):
            for original, updated in zip(before[frame], cells[frame]):
                if original.name == "Q":
                    self.assertEqual(updated, original)
                    continue
                self.assertEqual(updated.name, "A" + original.name[1:])
                self.assertEqual(updated.source_node_id, updated.name)
                self.assertEqual(updated.source_parent_id, "A" + original.source_parent_id[1:] if original.source_parent_id else "")
                self.assertEqual(updated.lineage_root_id, "A")
                self.assertEqual(updated.lineage_color_rgb, cells[0][0].lineage_color_rgb)
                self.assertEqual((updated.x, updated.y, updated.z, updated.source_csv_row, updated.notes),
                                 (original.x, original.y, original.z, original.source_csv_row, original.notes))

    def test_split_checks_even_a_conflicting_parent_170_frames_later(self):
        cells = {0: [Cell("A")], 1: [Cell("B"), Cell("C")], 170: [Cell("A")]}
        self.assertUnchangedOnError(cells, 0, 0, 1, [0, 1])

    def test_full_tree_validation_accepts_partial_explicit_ids_but_rejects_temporal_overlap(self):
        validate_lineage({10: [Cell("opaque-child", source_parent_id="outside-loaded-range")]})
        with self.assertRaisesRegex(ValueError, "still exists"):
            validate_lineage({0: [Cell("A")], 1: [Cell("A0", source_parent_id="A")], 170: [Cell("A")]})
        with self.assertRaisesRegex(ValueError, "more than two"):
            validate_lineage({0: [Cell("A")], 1: [Cell(name, source_parent_id="A") for name in ("x", "y", "z")]})


class ReplaceLineageTests(unittest.TestCase):
    def test_missing_parent_in_later_track_observation_blocks_entire_edit(self):
        from celluniverse_napari_app.tracking.manual_lineage import replace_link_cells
        cells = {0: [Cell("M")], 1: [Cell("M"), Cell("new")],
                 2: [Cell("M0", source_parent_id="M")], 3: [Cell("M0")]}
        before = copy.deepcopy(cells)
        with self.assertRaisesRegex(ValueError, "inconsistent parent IDs"):
            replace_link_cells(cells, 0, 0, 1, [0, 1])
        self.assertEqual(cells, before)

    def test_middle_edit_uses_founder_color_even_if_mother_has_stale_color(self):
        from celluniverse_napari_app.tracking.manual_lineage import replace_link_cells
        orange, stale = (1., .5, .1), (.1, .2, .9)
        cells = {0: [Cell("F", lineage_color_rgb=orange, manual_lineage_linked=True)],
                 1: [Cell("F0", source_parent_id="F", lineage_color_rgb=stale)],
                 2: [Cell("F0", source_parent_id="F"), Cell("new")],
                 3: [Cell("F00", source_parent_id="F0"), Cell("F01", source_parent_id="F0"), Cell("new")]}
        before = copy.deepcopy(cells[0])
        replace_link_cells(cells, 1, 0, 2, [0, 1])
        self.assertEqual(cells[0], before)
        for group in cells.values():
            for cell in group:
                self.assertEqual(cell.lineage_color_rgb, orange)
        self.assertEqual([c.source_node_id for c in cells[3]], ["F000", "F001", "F01"])
        validate_lineage(cells)

    def test_identical_link_repairs_family_metadata_through_later_divisions(self):
        color = (1., .5, .1)
        cells = {0: [Cell("F", lineage_color_rgb=color, manual_lineage_linked=True)],
                 1: [Cell("F", lineage_color_rgb=color, manual_lineage_linked=True)],
                 2: [Cell("F0", source_parent_id="F"), Cell("F1", source_parent_id="F")],
                 3: [Cell("F00", source_parent_id="F0"), Cell("F01", source_parent_id="F0"),
                     Cell("F1", source_parent_id="F"), Cell("unrelated")]}
        before = copy.deepcopy(cells)
        result = link_cells(cells, 0, 0, 1, [0])
        self.assertIn((3, 1), result.changed_cells)
        for frame, group in cells.items():
            for index, cell in enumerate(group):
                if cell.name == "unrelated":
                    self.assertEqual(cell, before[frame][index])
                    continue
                self.assertEqual(cell.lineage_root_id, "F")
                self.assertEqual(cell.lineage_color_rgb, color)
                self.assertTrue(cell.manual_lineage_linked)
        self.assertFalse(link_cells(cells, 0, 0, 1, [0]).changed)

    def test_continuation_becomes_division_and_later_branches_follow(self):
        from celluniverse_napari_app.tracking.manual_lineage import replace_link_cells, LineageConflictError
        cells = {0: [Cell("M")], 1: [Cell("M"), Cell("new")],
                 2: [Cell("M0", source_parent_id="M"), Cell("M1", source_parent_id="M"), Cell("new")]}
        initialize_roots(cells)
        before = copy.deepcopy(cells)
        with self.assertRaises(LineageConflictError):
            link_cells(cells, 0, 0, 1, [0, 1])
        self.assertEqual(cells, before)
        result = replace_link_cells(cells, 0, 0, 1, [0, 1])
        self.assertTrue(result.changed)
        self.assertEqual([c.source_node_id for c in cells[1]], ["M0", "M1"])
        self.assertEqual([c.source_node_id for c in cells[2]], ["M00", "M01", "M1"])
        self.assertEqual([c.source_parent_id for c in cells[2]], ["M0", "M0", "M"])
        self.assertEqual(cells[0], before[0])
        self.assertEqual(len({c.lineage_color_rgb for group in cells.values() for c in group}), 1)
        for frame, group in cells.items():
            for i, cell in enumerate(group):
                self.assertEqual((cell.x, cell.y, cell.z, cell.notes),
                                 (before[frame][i].x, before[frame][i].y, before[frame][i].z, before[frame][i].notes))
        validate_lineage(cells)

    def test_reassignment_detaches_former_child_without_deleting_observations(self):
        from celluniverse_napari_app.tracking.manual_lineage import replace_link_cells
        cells = {0: [Cell("A"), Cell("B")], 1: [Cell("A"), Cell("B")], 2: [Cell("A"), Cell("B")]}
        initialize_roots(cells)
        original = copy.deepcopy(cells[0])
        replace_link_cells(cells, 0, 0, 1, [1])
        self.assertEqual(cells[0], original)
        self.assertEqual(cells[1][1].source_node_id, "A")
        self.assertEqual(cells[2][1].source_node_id, "A")
        self.assertTrue(cells[1][0].source_node_id.startswith("Detached_"))
        self.assertEqual(cells[1][0].source_node_id, cells[2][0].source_node_id)
        self.assertEqual([len(group) for group in cells.values()], [2, 2, 2])
        validate_lineage(cells)

    def test_failed_replacement_never_commits_intermediate_detachments(self):
        from celluniverse_napari_app.tracking.manual_lineage import replace_link_cells
        cells = {0: [Cell("M")], 1: [Cell("M"), Cell("new"), Cell("M0")]}
        initialize_roots(cells)
        before = copy.deepcopy(cells)
        with self.assertRaises(ValueError):
            replace_link_cells(cells, 0, 0, 1, [0, 1])
        self.assertEqual(cells, before)


if __name__ == "__main__":
    unittest.main()
