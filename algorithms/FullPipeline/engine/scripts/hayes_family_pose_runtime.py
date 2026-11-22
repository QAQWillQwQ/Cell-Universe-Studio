"""Experimental offline pose refinement across provisional divisions, then biological relinking.

The provisional graph is a forest. Its factors give equal prior mass to a
midpoint model and a model where one of the two descendants carries parental
texture. These scores compare recorded image and motion evidence. They are
not calibrated probabilities of a biological division.
"""

import argparse
import importlib.metadata
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.special import logsumexp
import yaml

from hayes_hierarchy_runtime import resolve_resource
from hayes_joint_runtime import affinity, load_stage, sources as joint_sources
from hayes_joint.artifacts import annotate_artifact_tracks, annotate_fragment_review
from hayes_joint.continuation import continuation_support
from hayes_temporal_runtime import (
    StageStore,
    Volumes,
    read_json,
    sha,
    validate_baseline,
    write_json,
)
from hayes_texture_runtime import frame_poses, motion_scale, transition
from hayes_tracking.final_contact import separate_final_ellipsoids
from hayes_tracking.temporal_linkage import link_sequence

SCRIPTS = Path(__file__).resolve().parent


def read_profile(path):
    config = yaml.safe_load(path.read_text())
    if config["schema"] != "celluniverse_family_pose_v1":
        raise ValueError("Expected the family pose development profile")
    upstream = resolve_resource(config["texture_profile"], SCRIPTS.parent)
    if sha(upstream) != config["texture_profile_sha256"]:
        raise ValueError("Texture profile changed")
    return upstream


def forest_marginals(emissions, factors):
    """Exact sum-product over finite poses, with unary or binary descendant factors."""
    keys = sorted(emissions)
    parent_of = set()
    for node, (children, tensor) in factors.items():
        if len(children) not in (1, 2):
            raise ValueError("A biological link must have one or two descendants")
        if any(k[0] != node[0] + 1 or k in parent_of for k in children) or len(
            set(children)
        ) != len(children):
            raise ValueError("Expected unique parents and adjacent frames")
        parent_of.update(children)
        if node not in emissions or any(k not in emissions for k in children):
            raise ValueError("Unknown pose endpoint")
        expected = tuple(len(emissions[k]) for k in (node, *children))
        if tensor.shape != expected or not np.all(np.isfinite(tensor)):
            raise ValueError("Invalid pose factor dimensions or values")
    inside = {}
    for node in reversed(keys):
        values = np.array(emissions[node], dtype=float)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("Expected a finite score for each pose")
        if node in factors:
            children, tensor = factors[node]
            if len(children) == 1:
                values += logsumexp(tensor + inside[children[0]][None, :], axis=1)
            else:
                left, right = children
                values += logsumexp(
                    tensor + inside[left][None, :, None] + inside[right][None, None, :],
                    axis=(1, 2),
                )
        inside[node] = values - logsumexp(values)
    outside, result = {}, {}
    for node in keys:
        incoming = outside.pop(node, np.zeros_like(inside[node]))
        values = incoming + inside[node]
        result[node] = np.exp(values - logsumexp(values))
        if node not in factors:
            continue
        children, tensor = factors[node]
        base = incoming + emissions[node]
        if len(children) == 1:
            messages = [logsumexp(tensor + base[:, None], axis=0)]
        else:
            left, right = children
            common = tensor + base[:, None, None]
            messages = [
                logsumexp(common + inside[right][None, None, :], axis=(0, 2)),
                logsumexp(common + inside[left][None, :, None], axis=(0, 1)),
            ]
        for child, message in zip(children, messages):
            outside[child] = message - logsumexp(message)
    return result


def estimate_poses(lineage, records, manifest, volumes):
    frames = {
        r["frame"]: {c["cell_id"]: c for c in r["cells"]} for r in lineage["frames"]
    }
    drift, variance = motion_scale(frames)
    edges = defaultdict(list)
    for e in lineage["edges"]:
        edges[e["from_frame"], e["from_cell_id"]].append(
            (e["to_frame"], e["to_cell_id"])
        )
    factors = {}

    def states(key):
        f, cid = key
        return [dict(frames[f][cid], center_xyz=x) for x in records[key]["centers"]]

    def peers(key):
        f, cid = key
        return [c for k, c in frames[f].items() if k != cid]

    for node, children in sorted(edges.items()):
        if len(children) == 1:
            table = np.asarray(records[children[0]]["transition"])
        elif len(children) == 2:
            f, cid = node
            left, right = children
            parent_states = states(node)
            images = volumes.get(f), volumes.get(f + 1)
            inherited = [
                transition(
                    parent_states,
                    states(child),
                    images,
                    (peers(node), peers(child)),
                    manifest["settings"]["roi_extent_multiplier"],
                    drift,
                    variance,
                )
                for child in children
            ]
            # Compare each explanation to its own incumbent so the relative evidence
            # is independent of the common score offset for that template.
            left_gain, right_gain = [m - m[0, 0] for m in inherited]
            x, y, z = [np.asarray(records[k]["centers"]) for k in (node, left, right)]
            diff = (y[:, None, :] + z[None, :, :]) * 0.5 - x[:, None, None, :] - drift
            covariance = (
                np.diag(variance) + np.asarray(frames[f][cid]["shape_matrix"]) / 5
            )
            midpoint = -2 * np.log1p(
                np.einsum("...i,ij,...j->...", diff, np.linalg.inv(covariance), diff)
                / 3
            )
            table = np.logaddexp(
                np.log(0.5) + midpoint - midpoint[0, 0, 0],
                np.log(0.25)
                + np.logaddexp(left_gain[:, :, None], right_gain[:, None, :]),
            )
        else:
            raise ValueError("More than two descendants")
        factors[node] = children, table
    weights = forest_marginals({k: r["emission"] for k, r in records.items()}, factors)
    result = []
    for fr in lineage["frames"]:
        f = fr["frame"]
        observations = {cid: (records[f, cid], weights[f, cid]) for cid in frames[f]}
        result.append(dict(frame=f, cells=frame_poses(fr["cells"], observations)))
    return result


def assign_families(
    poses, independent_poses, original_links, geometry, hierarchy, manifest, volumes
):
    geometry = deepcopy(geometry)
    groups = {
        r["frame"]: {c["cell_id"]: c for c in r["cells"]} for r in geometry["frames"]
    }
    original_ids = {
        (fr["frame"], c["cell_id"]): c.get("geometry_source_id", c["cell_id"])
        for fr in original_links["frames"]
        for c in fr["cells"]
    }
    independent = {
        (fr["frame"], c["cell_id"]): c["center_xyz"]
        for fr in independent_poses
        for c in fr["cells"]
    }
    output_poses = {}
    for fr in poses:
        f = fr["frame"]
        for c in fr["cells"]:
            key = f, c["cell_id"]
            source = original_ids[key]
            output_poses[f, source] = c
            # The link scorer already used the native fit. Apply only the change
            # attributable to carrying pose evidence across a provisional split.
            delta = np.subtract(c["center_xyz"], independent[key])
            candidate = groups[f][source]
            candidate["center_xyz"] = np.add(candidate["center_xyz"], delta).tolist()
    for fr in geometry["frames"]:
        fr["cells"] = separate_final_ellipsoids(fr["cells"])[0]
    reference_policy = original_links.get('reference_policy', 'legacy')
    if reference_policy == 'incremental':
        geometry['edges'] = []
        for edge in original_links['edges']:
            updated = deepcopy(edge)
            for frame_key, id_key in [('from_frame', 'from_cell_id'), ('to_frame', 'to_cell_id')]:
                key = edge[frame_key], edge[id_key]
                if key not in original_ids:
                    raise ValueError('Topology needs review: family pose edge lost its body provenance')
                updated[id_key] = original_ids[key]
            geometry['edges'].append(updated)
    spacing = manifest["coordinate_system"]["spacing_xyz"]
    links = link_sequence(
        geometry,
        manifest,
        affinity(geometry["frames"], spacing, volumes.get),
        division_model="predictive_separation",
        reference_policy=reference_policy,
        continuation_evidence=continuation_support(geometry["frames"], hierarchy),
    )
    claimed = set()
    for fr in links["frames"]:
        for c in fr["cells"]:
            key = fr["frame"], c.get("geometry_source_id", c["cell_id"])
            if key in claimed:
                raise ValueError("A pose was assigned twice")
            claimed.add(key)
            pose = output_poses[key]
            c["center_xyz"] = pose["center_xyz"]
            c["shape_matrix"] = pose["shape_matrix"]
    if claimed != set(output_poses):
        raise ValueError("Assignment lost observations")
    annotated, _ = annotate_artifact_tracks(links, manifest, volumes.get)
    annotated, _ = annotate_fragment_review(annotated, manifest, volumes.get)
    annotated["geometry_mode"] = (
        "Family pose evidence propagated across provisional divisions before lineage reassignment"
    )
    annotated["review_status"] = "algorithm_predictions_not_reviewed"
    return annotated


def source_stamp():
    return {
        **joint_sources(),
        **{
            p.name: sha(p)
            for p in (
                Path(__file__).resolve(),
                SCRIPTS / "hayes_texture_runtime.py",
                SCRIPTS / "hayes_hierarchy_runtime.py",
            )
        },
    }


def refine(profile, baseline, joint, texture, out):
    upstream = read_profile(profile)
    manifest, hierarchy, base = validate_baseline(baseline)

    def input_stamp():
        return dict(
            source=source_stamp(),
            profile_sha256=sha(profile),
            texture_profile_sha256=sha(upstream),
            libraries={
                name: importlib.metadata.version(name)
                for name in ("numpy", "scipy", "tifffile")
            },
            baseline_manifest_sha256=sha(baseline / "manifest.json"),
            baseline_lineage_sha256=sha(baseline / "lineage.json"),
            joint_sha256=sha(joint / "prediction_seal.json"),
            texture_sha256=sha(texture / "prediction_seal.json"),
        )

    stamp = input_stamp()
    jseal = read_json(joint / "prediction_seal.json")
    tseal = read_json(texture / "prediction_seal.json")
    if (
        tseal["stamp"]["upstream_seal_sha256"] != stamp["joint_sha256"]
        or tseal["stamp"]["config_sha256"] != stamp["texture_profile_sha256"]
        or any(
            s["status"] != "complete"
            or s["gt_access"]
            or s["stamp"]["baseline_manifest_sha256"] != base["manifest_sha256"]
            or sha(folder / "lineage.json") != s["lineage_sha256"]
            for s, folder in [(jseal, joint), (tseal, texture)]
        )
    ):
        raise ValueError(
            "Family pose inference requires compatible, complete scientific inputs"
        )
    lineage = read_json(joint / "lineage.json")
    store = StageStore(out / "stages", stamp)
    records = {}
    for fr in lineage["frames"]:
        f = fr["frame"]
        rows = load_stage(texture / "stages", tseal, f"texture/f{f:04}.json")
        if set(rows) != {c["cell_id"] for c in fr["cells"]}:
            raise ValueError(f"Pose history changed in frame {f}")
        records.update({(f, k): v for k, v in rows.items()})
    volumes = Volumes(manifest)
    poses = store.get(
        "poses.json", lambda: estimate_poses(lineage, records, manifest, volumes)
    )
    links = load_stage(joint / "stages", jseal, "links.json")
    bodies = load_stage(joint / "stages", jseal, "bodies.json")["geometry"]
    independent_poses = read_json(texture / "lineage.json")["frames"]
    output = store.get(
        "assignment.json",
        lambda: assign_families(
            poses, independent_poses, links, bodies, hierarchy, manifest, volumes
        ),
    )
    if (
        input_stamp() != stamp
        or sha(joint / "lineage.json") != jseal["lineage_sha256"]
        or sha(texture / "lineage.json") != tseal["lineage_sha256"]
    ):
        raise RuntimeError("Science inputs changed during family pose refinement")
    write_json(out / "lineage.json", output)
    write_json(
        out / "prediction_seal.json",
        dict(
            status="complete",
            gt_access=False,
            stamp=stamp,
            lineage_sha256=sha(out / "lineage.json"),
            stage_hashes=store.outputs,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "output", "input-dir", "baseline", "joint", "texture"):
        p.add_argument("--" + key, type=Path, required=key in ("config", "output"))
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    args = p.parse_args()
    upstream = read_profile(args.config)
    if args.input_dir:
        if (
            any((args.baseline, args.joint, args.texture))
            or args.start is None
            or args.end is None
            or args.end <= args.start
        ):
            p.error(
                "Raw inference requires a consecutive interval and its own output folder"
            )
        args.texture = args.output / "upstream_texture"
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "hayes_texture_runtime.py"),
                "--config",
                str(upstream),
                "--input-dir",
                str(args.input_dir),
                "--start",
                str(args.start),
                "--end",
                str(args.end),
                "--output",
                str(args.texture),
            ],
            check=True,
        )
        args.baseline, args.joint = [
            args.texture / "upstream" / name for name in ("baseline", "joint")
        ]
    elif (
        not all((args.baseline, args.joint, args.texture))
        or args.start is not None
        or args.end is not None
    ):
        p.error("Provide either all three sealed inputs or the raw image interval")
    paths = [f.resolve() for f in (args.baseline, args.joint, args.texture)]
    out = args.output.resolve()
    if any(f == out or f in out.parents for f in paths):
        p.error("Use a separate output folder to preserve upstream inputs")
    refine(args.config.resolve(), *paths, out)


if __name__ == "__main__":
    main()
