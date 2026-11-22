"""Compare a short lived division with a one-body explanation using the next observed frame."""

import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml
from hayes_family_pose_runtime import source_stamp as family_sources
from hayes_hierarchy_runtime import resolve_resource
from hayes_joint.artifacts import (
    _labels,
    _measure,
    _score,
    _tail,
    _robust_z,
    annotate_artifact_tracks,
    annotate_fragment_review,
)
from hayes_joint.physical_evidence import _owned_center, _project, _saddle
from hayes_joint_runtime import load_stage
from hayes_temporal_runtime import (
    StageStore,
    Volumes,
    read_json,
    sha,
    validate_baseline,
    write_json,
)
from hayes_tracking.ellipsoid_contact import ellipsoid_contact
from hayes_tracking.final_contact import separate_final_ellipsoids

SCRIPTS = Path(__file__).resolve().parent


def profile_input(profile):
    settings = yaml.safe_load(profile.read_text())
    if settings["schema"] != "celluniverse_transient_division_v1":
        raise ValueError("Expected transient division development profile")
    parent = resolve_resource(settings["family_profile"], SCRIPTS.parent)
    if sha(parent) != settings["family_profile_sha256"]:
        raise ValueError("Family profile changed")
    policy = settings.get("artifact_policy")
    if policy not in (None, "independent_motion_and_division_review"):
        raise ValueError("Unknown artifact review policy")
    return parent, policy


def touches_boundary(body, shape_xyz):
    center = np.asarray(body["center_xyz"])
    extent = np.sqrt(np.diag(body["shape_matrix"]))
    return bool(np.any(center - extent < 0) or np.any(center + extent > shape_xyz - 1))


def review_single_successors(lineage, manifest, image, registration):
    """Propose a merge only for two sisters with one observed successor between them.

    A weak 3D valley is compared with the registration error as in the original
    backward occupancy model. A missing sister at the field edge may have left
    the acquisition and is kept for review. Last-frame divisions have no
    following evidence. The comparison is a model assumption, not proof of fusion.
    """
    bodies = {
        r["frame"]: {c["cell_id"]: c for c in r["cells"]} for r in lineage["frames"]
    }
    shapes = {r["frame"]: np.array(r["shape_zyx"][::-1]) for r in manifest["frames"]}
    outgoing = defaultdict(list)
    for edge in lineage["edges"]:
        outgoing[edge["from_frame"], edge["from_cell_id"]].append(edge)
    spacing = np.asarray(manifest["coordinate_system"]["spacing_xyz"])
    evidence = []
    for (parent_frame, parent), daughters in sorted(outgoing.items()):
        f = parent_frame + 1
        if len(daughters) != 2 or f + 1 not in bodies:
            continue
        if any(e["kind"] != "division" or e["to_frame"] != f for e in daughters):
            raise ValueError("Invalid binary family in the upstream prediction")
        ids = [e["to_cell_id"] for e in daughters]
        followers = [outgoing.get((f, k), []) for k in ids]
        if sorted(map(len, followers)) != [0, 1]:
            continue
        keep = 0 if followers[0] else 1
        next_edge = followers[keep][0]
        if next_edge["kind"] != "continuation" or next_edge["to_frame"] != f + 1:
            raise ValueError("Invalid single outgoing link in the upstream prediction")
        trial = dict(
            frame=f,
            parent=parent,
            surviving=ids[keep],
            lost=ids[1 - keep],
            successor=next_edge["to_cell_id"],
        )
        if touches_boundary(bodies[f][trial["lost"]], shapes[f]):
            evidence.append(
                dict(
                    trial,
                    accepted=False,
                    reason="The missing sister touches the image boundary",
                )
            )
            continue
        future = bodies[f + 1][trial["successor"]]
        modes = registration(f)
        pairs = list(zip(modes["full_local"], modes["full_coarse"], strict=True))
        if not pairs:
            evidence.append(
                dict(trial, accepted=False, reason="No future registration")
            )
            continue

        def source_distance(pair):
            row = pair[0]
            source = np.subtract(row["cell"]["center_xyz"], row["shift_xyz"])
            return np.linalg.norm((source - future["center_xyz"]) * spacing)

        nearest = min(pairs, key=source_distance)
        valid = [
            row
            for row in nearest
            if row["success"]
            and row["after"]["gain"] > 0
            and 0 <= row["after"]["normalized_mse"] < 1
        ]
        if not valid:
            evidence.append(
                dict(
                    trial,
                    accepted=False,
                    reason="No registration improves on constant intensity",
                )
            )
            continue
        # Compare all successful registrations of this successor inside the
        # proposed family. A lower residual elsewhere cannot explain these bodies.
        group = [bodies[f][cid] for cid in ids]
        projections = [
            _project([future], {"full_local": [row], "full_coarse": [row]}, spacing)[0]
            for row in valid
        ]
        feasible = [
            pose
            for pose in projections
            if any(ellipsoid_contact(pose, c)["relation"] != "separated" for c in group)
        ]
        trial["registrations"] = [
            dict(
                center=pose["center_xyz"],
                residual=pose["fit_mse"],
                touches_family=any(pose is candidate for candidate in feasible),
            )
            for pose in projections
        ]
        if not feasible:
            evidence.append(
                dict(
                    trial,
                    accepted=False,
                    reason="All successor fits are outside the proposed family",
                )
            )
            continue
        projected = min(feasible, key=lambda pose: pose["fit_mse"])
        raw = image(f)
        valley = _saddle(raw, group, spacing)
        uncertainty = float(np.sqrt(projected["fit_mse"]))
        if not np.isfinite([valley, uncertainty]).all():
            raise ValueError("Invalid valley or registration evidence")
        accepted = bool(valley <= uncertainty)
        trial.update(
            accepted=accepted, valley=valley, registration_uncertainty=uncertainty
        )
        if accepted:
            trial.update(
                center_xyz=_owned_center(raw, group, list(bodies[f].values())),
                shape_matrix=projected["shape_matrix"],
            )
        evidence.append(trial)
    return evidence


def replace_transient_splits(lineage, evidence):
    """Rebuild track and parent IDs from the revised edges. Keep every unrelated assignment."""
    edits = {(r["frame"], r["surviving"]): r for r in evidence if r["accepted"]}
    discarded = {(r["frame"], r["lost"]) for r in edits.values()}
    if not edits:
        return deepcopy(lineage)
    incoming = {}
    for edge in lineage["edges"]:
        left = (edge["from_frame"], edge["from_cell_id"])
        right = (edge["to_frame"], edge["to_cell_id"])
        if left in discarded or right in discarded:
            continue
        if right in incoming or right[0] != left[0] + 1:
            raise ValueError("Invalid upstream ancestry")
        kind = edge["kind"]
        if right in edits:
            if kind != "division" or edits[right]["parent"] != left[1]:
                raise ValueError("Transient correction does not match its mother")
            kind = "continuation"
        incoming[right] = (left, kind)
    ids, parents = {}, {}
    frames, edges = [], []
    edited_frames = {k[0] for k in edits}
    for old_frame in lineage["frames"]:
        f = old_frame["frame"]
        cells = []
        for old in old_frame["cells"]:
            node = (f, old["cell_id"])
            if node in discarded:
                continue
            c = dict(old)
            if node in incoming:
                left, kind = incoming[node]
                ids[node] = ids[left] if kind == "continuation" else old["cell_id"]
                parents[node] = parents[left] if kind == "continuation" else ids[left]
                edges.append(
                    dict(
                        from_frame=left[0],
                        from_cell_id=ids[left],
                        to_frame=f,
                        to_cell_id=ids[node],
                        kind=kind,
                    )
                )
                c["event"] = kind
            else:
                ids[node] = old["cell_id"]
                parents[node] = None
            c.update(cell_id=ids[node], parent_id=parents[node])
            if node in edits:
                e = edits[node]
                c.update(
                    center_xyz=e["center_xyz"],
                    shape_matrix=e["shape_matrix"],
                    hypothesis_id="continuation_with_single_successor",
                )
            # Only remove automatic flags from the previous trajectory classification.
            if c.pop("abnormal_review", None) is not None:
                c["cellLabels"] = [
                    label for label in _labels(c) if label != "Abnormal Spheroid"
                ]
            c.pop("abnormal_fragment_review", None)
            cells.append(c)
        if len({c["cell_id"] for c in cells}) != len(cells):
            raise ValueError("Transient correction duplicated an identity in the frame")
        if f in edited_frames:
            cells = separate_final_ellipsoids(cells)[0]
        frames.append(dict(old_frame, cells=cells))
    if sum(len(r["cells"]) for r in frames) + len(discarded) != sum(
        len(r["cells"]) for r in lineage["frames"]
    ):
        raise ValueError("Unexpected change in the number of output observations")
    result = dict(lineage, frames=frames, edges=edges)
    # The previous list of chosen hypotheses is preserved in the sealed parent.
    result.pop("decisions", None)
    return result


def classify_independent_lights(lineage, features):
    """Return new review labels without deleting observations or changing edges.

    A compact, fast spot with poor temporal correlation can also be a true
    daughter. The moving-object alternative is evaluated for independent
    appearances only. Tracks present at the first image have an unknown past.
    Conflicting automatic labels on dividing families remain review evidence.
    """
    ids = list(features)
    initial = {c["cell_id"] for c in lineage["frames"][0]["cells"]}
    family = {
        cid
        for e in lineage["edges"]
        if e["kind"] == "division"
        for cid in (e["from_cell_id"], e["to_cell_id"])
    }
    moving = {}
    if len(ids) >= 4:
        z = np.array([features[k]["robust_z"] for k in ids])
        # Each feature is measured relative to contemporaries. Compare their
        # joint projection with its empirical spread so correlated cues are
        # not independently counted as three pieces of evidence.
        projection = z[:, 2] - z[:, 1] - z[:, 4]
        for i, key in enumerate(ids):
            if key in initial or key in family:
                continue
            n = len(features[key]["frames"])
            unusual = _robust_z(projection[i], np.delete(projection, i))
            score = (n - 1) / n * _tail(unusual) - np.log(8 * len(ids))
            if score > 0:
                moving[key] = float(score)
    result = deepcopy(lineage)
    for fr in result["frames"]:
        for cell in fr["cells"]:
            key = cell["cell_id"]
            labels = _labels(cell)
            if (
                key in family
                and "Abnormal Spheroid" in labels
                and cell.get("abnormal_review")
            ):
                cell["cellLabels"] = [v for v in labels if v != "Abnormal Spheroid"]
                cell["abnormal_review"] = dict(
                    cell["abnormal_review"],
                    status="conflict_with_division_requires_review",
                    proposed_label="Abnormal Spheroid",
                )
            elif key in moving and "Abnormal Spheroid" not in labels:
                cell["cellLabels"] = [*labels, "Abnormal Spheroid"]
                cell["abnormal_review"] = dict(
                    status="needs_review",
                    model="moving compact independent light source",
                    relative_evidence=moving[key],
                )
    return result


def refine(profile, baseline, temporal, family, output):
    parent, policy = profile_input(profile)
    manifest, _, base = validate_baseline(baseline)

    def inputs():
        return dict(
            source={
                **family_sources(),
                Path(__file__).name: sha(Path(__file__).resolve()),
            },
            config_sha256=sha(profile),
            parent_profile_sha256=sha(parent),
            baseline_manifest_sha256=sha(baseline / "manifest.json"),
            baseline_lineage_sha256=sha(baseline / "lineage.json"),
            family_seal_sha256=sha(family / "prediction_seal.json"),
            temporal_seal_sha256=sha(temporal / "prediction_seal.json"),
        )

    stamp = inputs()
    fseal = read_json(family / "prediction_seal.json")
    tseal = read_json(temporal / "prediction_seal.json")
    if (
        fseal["stamp"]["profile_sha256"] != stamp["parent_profile_sha256"]
        or fseal["stamp"]["baseline_manifest_sha256"] != base["manifest_sha256"]
        or tseal["stamp"]["manifest_sha256"] != base["manifest_sha256"]
        or tseal["stamp"]["baseline_sha256"] != base["lineage_sha256"]
        or any(
            s["status"] != "complete"
            or s["gt_access"]
            or s["lineage_sha256"] != sha(folder / "lineage.json")
            for s, folder in ((fseal, family), (tseal, temporal))
        )
    ):
        raise ValueError(
            "Transient comparison requires sealed, matching upstream predictions"
        )
    lineage = read_json(family / "lineage.json")
    volumes = Volumes(manifest)
    store = StageStore(output / "stages", stamp)

    def registration(f):
        return load_stage(temporal, tseal, f"registration/f{f:04}.json")

    review = store.get(
        "single_successors.json",
        lambda: review_single_successors(lineage, manifest, volumes.get, registration),
    )

    def corrected():
        result = replace_transient_splits(lineage, review)
        features = None
        if any(r["accepted"] for r in review):
            result, features = annotate_artifact_tracks(result, manifest, volumes.get)
            result, _ = annotate_fragment_review(result, manifest, volumes.get)
        if policy:
            if features is None:
                observations, signatures = _measure(result, manifest, volumes.get)
                features = _score(observations, signatures)
            result = classify_independent_lights(result, features)
        result["geometry_mode"] = (
            "Family pose refinement with single successor image review"
        )
        return result

    result = store.get("correction.json", corrected)
    if (
        inputs() != stamp
        or sha(family / "lineage.json") != fseal["lineage_sha256"]
        or sha(temporal / "lineage.json") != tseal["lineage_sha256"]
    ):
        raise RuntimeError("Inputs changed during the single successor review")
    write_json(output / "lineage.json", result)
    write_json(
        output / "prediction_seal.json",
        dict(
            status="complete",
            gt_access=False,
            stamp=stamp,
            lineage_sha256=sha(output / "lineage.json"),
            stage_hashes=store.outputs,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "output", "input-dir", "baseline", "temporal", "family"):
        p.add_argument("--" + key, type=Path, required=key in ("config", "output"))
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    args = p.parse_args()
    parent, _ = profile_input(args.config)
    if args.input_dir:
        if (
            any([args.baseline, args.temporal, args.family])
            or args.start is None
            or args.end is None
            or args.end <= args.start
        ):
            p.error("Specify a raw sequence and a consecutive interval")
        args.family = args.output / "family"
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "hayes_family_pose_runtime.py"),
                "--config",
                str(parent),
                "--input-dir",
                str(args.input_dir),
                "--start",
                str(args.start),
                "--end",
                str(args.end),
                "--output",
                str(args.family),
            ],
            check=True,
        )
        upstream = args.family / "upstream_texture/upstream"
        args.baseline, args.temporal = upstream / "baseline", upstream / "temporal"
    elif (
        not all((args.baseline, args.temporal, args.family))
        or args.start is not None
        or args.end is not None
    ):
        p.error("Supply all sealed inputs or a raw sequence")
    sources = [s.resolve() for s in (args.baseline, args.temporal, args.family)]
    output = args.output.resolve()
    if any(s == output or s in output.parents for s in sources):
        p.error("Use a separate output folder")
    refine(args.config.resolve(), *sources, output)


if __name__ == "__main__":
    main()
