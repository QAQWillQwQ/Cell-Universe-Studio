"""Small synthetic assignment checks, without Qt or a trained model."""

from dataclasses import dataclass, field, replace
import copy
import math

import numpy as np
import pytest

from celluniverse_napari_app.annotations.annotation_metadata import PAIR_LABEL
from celluniverse_napari_app.tracking.auto_lineage import (
    LineageCancelled, LineageOptions, _drift, _geometry, propose_lineage,
)
from celluniverse_napari_app.tracking.manual_lineage import validate_lineage


@dataclass
class Cell:
    name: str
    frame: int = 1
    x: float = 0
    y: float = 0
    z: float = 0
    a: float = 4
    b: float = 4
    c: float = 4
    theta_x: float = 0
    theta_y: float = 0
    theta_z: float = 0
    source_node_id: str = ""
    source_parent_id: str = ""
    lineage_root_id: str = ""
    lineage_color_rgb: tuple | None = None
    manual_lineage_linked: bool = False
    category: str = "single"
    object_category: str = "Cell"
    finalized: bool = True
    notes: str = "specific note"
    description: str = "target description"
    order: int = 7
    source_csv_row: int = 14
    source_template_csv_row: int = 9
    cell_labels: tuple = ()
    label_pair_id: str = ""
    pair_id: str = ""
    pair_role: str = ""
    extra_geometry: dict = field(default_factory=lambda: {"sidecar": "preserve"})


def options(**kwargs):
    return replace(LineageOptions(estimate_drift=False), **kwargs)


def test_trusted_frames_are_exactly_preserved_and_inputs_never_mutated():
    cells = {1: [Cell("A", source_node_id="A", lineage_root_id="family", lineage_color_rgb=(.2, .4, .8), cell_labels=("Stem",))],
             2: [Cell("A", source_node_id="A", lineage_root_id="family", lineage_color_rgb=(.2, .4, .8), x=.1)],
             3: [Cell("detector", frame=3, x=.2)]}
    original = copy.deepcopy(cells)
    result = propose_lineage(cells, 2, options())
    assert cells == original
    assert result.cells_by_frame[1] == original[1]
    assert result.cells_by_frame[2] == original[2]
    assert result.cells_by_frame[1][0] is not cells[1][0]
    assert result.cells_by_frame[3][0].source_node_id == "A"
    assert result.cells_by_frame[3][0].lineage_root_id == "family"
    assert result.cells_by_frame[3][0].lineage_color_rgb == (.2, .4, .8)
    assert result.cells_by_frame[3][0].cell_labels == ("Stem",)
    assert result.summary["continuation"] == 1
    validate_lineage(result.cells_by_frame)


def test_division_has_two_unique_children_and_continuations_keep_division_parent():
    radius = 4 * .5 ** (1 / 3)
    cells = {15: [Cell("A", frame=15, lineage_color_rgb=(.1, .2, .3))],
             16: [Cell("same", frame=16, x=-2, a=radius, b=radius, c=radius),
                  Cell("same", frame=16, x=2, a=radius, b=radius, c=radius)],
             17: [Cell("same", frame=17, x=-2.1, a=radius, b=radius, c=radius),
                  Cell("same", frame=17, x=2.1, a=radius, b=radius, c=radius)]}
    result = propose_lineage(cells, 15, options())
    assert result.summary["division"] == 1
    assert result.summary["continuation"] == 2
    assert [c.source_node_id for c in result.cells_by_frame[16]] == ["A0", "A1"]
    assert [c.source_node_id for c in result.cells_by_frame[17]] == ["A0", "A1"]
    assert {c.source_parent_id for c in result.cells_by_frame[16] + result.cells_by_frame[17]} == {"A"}
    event = next(e for e in result.events if e.kind == "division")
    assert event.review_required
    assert event.evidence["image_valley"] is None
    assert "cannot prove division" in event.reason
    validate_lineage(result.cells_by_frame)


def test_crossing_assignment_is_joint_not_two_parents_claiming_same_child():
    # A can reach both children; B can only reach the right one. Joint optimum
    # keeps two continuations, unlike independent nearest-neighbor greediness.
    cells = {1: [Cell("A", x=0, a=1, b=1, c=1), Cell("B", x=2.3, a=1, b=1, c=1)],
             2: [Cell("C", x=.8, a=1, b=1, c=1), Cell("D", x=-1.0, a=1, b=1, c=1)]}
    result = propose_lineage(cells, 1, options(max_displacement_radii=2.0))
    assert [c.source_node_id for c in result.cells_by_frame[2]] == ["B", "A"]
    assert result.summary["continuation"] == 2
    assert len({c.source_node_id for c in result.cells_by_frame[2]}) == 2


def test_equal_alternatives_remain_unlinked_instead_of_forcing_nearest():
    cells = {1: [Cell("A", x=-1), Cell("B", x=1)],
             2: [Cell("C", y=-1), Cell("D", y=1)]}
    result = propose_lineage(cells, 1, options())
    assert result.summary["continuation"] == 0
    assert result.summary["ambiguous"] == 2
    assert result.summary["birth"] == result.summary["death"] == 2
    assert all(not cell.source_parent_id and not cell.manual_lineage_linked for cell in result.cells_by_frame[2])
    assert all(event.margin == pytest.approx(0) for event in result.events if event.kind == "ambiguous")
    assert all(event.evidence["alternatives"] for event in result.events if event.kind == "ambiguous")
    zero_margin = propose_lineage(cells, 1, options(ambiguity_margin=0))
    assert zero_margin.summary["ambiguous"] == 2


def test_labels_inherit_but_pair_ids_and_target_annotations_do_not():
    source = Cell("A", cell_labels=("founder", PAIR_LABEL), label_pair_id="prior pair", pair_id="old", pair_role="left")
    target = Cell("B", x=.1, cell_labels=("target label", PAIR_LABEL), label_pair_id="target pair",
                  pair_id="new", pair_role="right", notes="new note", category="pre_split", finalized=False)
    original = copy.deepcopy(target)
    result = propose_lineage({1: [source], 2: [target]}, 1, options())
    updated = result.cells_by_frame[2][0]
    assert updated.cell_labels == ("founder", "target label", PAIR_LABEL)
    assert updated.label_pair_id == "target pair"
    for key in ("pair_id", "pair_role", "notes", "category", "finalized", "description", "extra_geometry",
                "source_csv_row", "source_template_csv_row", "x", "y", "z", "a", "b", "c", "theta_z"):
        assert getattr(updated, key) == getattr(original, key)
    unlabelled = propose_lineage({1: [source], 2: [replace(target, cell_labels=(), label_pair_id="")]}, 1, options())
    assert unlabelled.cells_by_frame[2][0].cell_labels == ("founder",)
    assert unlabelled.cells_by_frame[2][0].label_pair_id == ""
    no_inherit = propose_lineage({1: [source], 2: [target]}, 1, options(inherit_labels=False))
    assert no_inherit.cells_by_frame[2][0].cell_labels == original.cell_labels


def test_common_drift_is_calibrated_and_explicitly_recorded():
    seeds = [Cell("A", x=0, y=0, a=1, b=1, c=1), Cell("B", x=12, y=2, a=1, b=1, c=1),
             Cell("C", x=3, y=18, a=1, b=1, c=1)]
    targets = [replace(cell, name="independent", source_node_id="", x=cell.x + 2.0, y=cell.y + .4) for cell in seeds]
    result = propose_lineage({1: seeds, 2: targets}, 1, options(estimate_drift=True, max_displacement_radii=.4))
    assert result.summary["continuation"] == 3
    assert [c.source_node_id for c in result.cells_by_frame[2]] == ["A", "B", "C"]
    event = next(e for e in result.events if e.kind == "continuation")
    assert event.evidence["drift_xyz"] == pytest.approx((2.0, .4, 0))
    assert event.evidence["drift_support"] == 3


def test_anisotropic_rotated_geometry_uses_largest_physical_axis_not_a():
    # b is the long axis, then rotating around Z moves it onto world X.
    mother = Cell("A", a=1, b=4, c=1, theta_z=math.pi / 2)
    daughter_radius = .5 ** (1 / 3)
    daughters = [Cell("x", x=-2, a=daughter_radius, b=4 * daughter_radius, c=daughter_radius, theta_z=math.pi / 2),
                 Cell("y", x=2, a=daughter_radius, b=4 * daughter_radius, c=daughter_radius, theta_z=math.pi / 2)]
    result = propose_lineage({1: [mother], 2: daughters}, 1, options(scale_zyx=(2, 1, 1)))
    event = next(e for e in result.events if e.kind == "division")
    assert event.evidence["mother_long_axis_alignment"] == pytest.approx(1)
    geometry = _geometry(mother, np.asarray((1., 1., 2.)))
    assert geometry.radii == pytest.approx((1, 2, 4))
    assert abs(geometry.major_axis[0]) == pytest.approx(1)


def test_ambiguous_repeated_pattern_is_not_accepted_as_certain_stage_drift():
    source = [_geometry(Cell(str(i), x=x, a=1, b=1, c=1), np.ones(3)) for i, x in enumerate((0, 4, 8))]
    target = [_geometry(Cell(str(i), x=x, a=1, b=1, c=1), np.ones(3)) for i, x in enumerate((2, 6, 10, 14))]
    shift, support = _drift(source, target, options(estimate_drift=True, max_drift_radii=8))
    assert support == 0
    assert shift == pytest.approx((0, 0, 0))


def test_unavailable_valley_is_not_fabricated_and_invalid_measurement_rejected():
    radius = 4 * .5 ** (1 / 3)
    cells = {1: [Cell("A")], 2: [Cell("B", x=-2, a=radius, b=radius, c=radius), Cell("C", x=2, a=radius, b=radius, c=radius)]}
    calls = []
    def evidence(*args):
        calls.append(args)
        return {"valley_score": .8, "reason": "measured", "sample_count": 15}
    result = propose_lineage(cells, 1, options(), image_evidence=evidence)
    event = next(e for e in result.events if e.kind == "division")
    assert event.evidence["image_valley"]["valley_score"] == .8
    assert len(calls[0]) == 5 and calls[0][0:2] == (1, 2)
    with pytest.raises(ValueError, match="valley score"):
        propose_lineage(cells, 1, options(), image_evidence=lambda *args: {"valley_score": float("nan")})
    class UnavailableEvidence:
        def __call__(self, *args):
            return {"available": False, "valley_score": None, "reason": "No readable TIFF"}

        def metadata(self):
            return {"sampling": {"radius_fraction": .2}, "unavailable": 1}

    unavailable = propose_lineage(cells, 1, options(), image_evidence=UnavailableEvidence())
    division = next(e for e in unavailable.events if e.kind == "division")
    assert "No TIFF valley evidence" in division.reason
    assert "Measured image evidence supplied" not in division.reason
    assert unavailable.summary["image_evidence"]["sampling"]["radius_fraction"] == .2


def test_unknown_objects_and_distant_observations_are_unresolved():
    cells = {1: [Cell("A"), Cell("debris", x=100, object_category="Debris")],
             2: [Cell("B", x=30), Cell("debris2", x=100, object_category="Debris")]}
    result = propose_lineage(cells, 1, options())
    assert result.summary["continuation"] == result.summary["division"] == 0
    assert result.summary["birth"] == result.summary["death"] == 2


def test_gap_anchor_geometry_and_options_validation():
    with pytest.raises(ValueError, match="not continuous"):
        propose_lineage({1: [Cell("A")], 3: [Cell("B")]}, 1)
    with pytest.raises(ValueError, match="anchor"):
        propose_lineage({1: [Cell("A")]}, 2)
    with pytest.raises(ValueError, match="Voxel spacing"):
        propose_lineage({1: [Cell("A")]}, 1, options(scale_zyx=(0, 1, 1)))
    with pytest.raises(ValueError, match="invalid center"):
        propose_lineage({1: [Cell("A", c=-1)]}, 1)
    with pytest.raises(ValueError, match="must be an integer"):
        propose_lineage({1: [Cell("A")]}, 1, options(max_candidates_per_cell=4.5))
    with pytest.raises(ValueError, match="must be an integer"):
        propose_lineage({1: [Cell("A")]}, 1, options(max_drift_hypotheses=12.5))


def test_cancel_is_transactional_and_progress_uses_actual_frame_numbers():
    cells = {15: [Cell("A")], 16: [Cell("B", x=.1)], 17: [Cell("C", x=.2)]}
    original = copy.deepcopy(cells)
    messages = []
    def progress(*args):
        messages.append(args)
    def cancelled():
        return any(message[2] == 1 for message in messages)
    with pytest.raises(LineageCancelled):
        propose_lineage(cells, 15, options(), progress=progress, cancelled=cancelled)
    assert cells == original
    assert messages[0][:4] == (15, 16, 0, 2)
    assert messages[-1][:4] == (15, 16, 1, 2)


def test_empty_frames_remain_explicit_births_and_deaths():
    result = propose_lineage({1: [Cell("A")], 2: [], 3: [Cell("B")]}, 1, options())
    assert result.summary["death"] == result.summary["birth"] == 1
    assert result.cells_by_frame[3][0].source_parent_id == ""
    assert result.cells_by_frame[3][0].source_node_id != "A"


def test_ids_remain_unique_if_seed_already_used_binary_suffixes():
    radius = 4 * .5 ** (1 / 3)
    # Existing seed A0 is unrelated and disappears before anchor. Reusing its ID
    # would silently join unrelated histories; explicit division parent is kept.
    cells = {1: [Cell("A0")], 2: [Cell("A")],
             3: [Cell("B", x=-2, a=radius, b=radius, c=radius), Cell("C", x=2, a=radius, b=radius, c=radius)]}
    result = propose_lineage(cells, 2, options())
    assert {c.source_parent_id for c in result.cells_by_frame[3]} == {"A"}
    assert "A0" not in {c.source_node_id for c in result.cells_by_frame[3]}
    validate_lineage(result.cells_by_frame)
