"""Offline refinement of tracked centers using native peaks and held-out 3D texture.

Each trajectory has an incumbent pose and, where supported, native center
alternatives. Average the poses over possible paths through the observations.
The normalized weights are evidence scores, not calibrated probabilities that
a cell exists. No identities or biological links are learned from annotations.
"""
import argparse
from collections import defaultdict
import importlib.metadata
import json
from itertools import combinations
from pathlib import Path
import sys
import subprocess

import numpy as np
from scipy.special import logsumexp
import yaml

from hayes_hierarchy_runtime import resolve_resource
from hayes_joint.pose import _spatial_gain, _directional
from hayes_temporal_runtime import (StageStore, Volumes, digest_bytes, read_json,
                                    retry_io, sha, validate_baseline, write_json)
from hayes_tracking.assignment import containment
from hayes_tracking.ellipsoid_contact import body_intersection
from hayes_tracking.final_contact import separate_final_ellipsoids

SCRIPTS = Path(__file__).resolve().parent


def read_profile(path):
    cfg = yaml.safe_load(path.read_text())
    if cfg.get("schema") != "celluniverse_texture_center_v1":
        raise ValueError("Expected the texture center profile")
    paths = {}
    for key in ("upstream", "compatible_primary"):
        ref = cfg[key]
        location = resolve_resource(ref["path"], SCRIPTS.parent)
        if sha(location) != ref["sha256"]:
            raise ValueError(f"Changed {key} profile")
        paths[key] = location
    return paths


def motion_scale(frames):
    steps = [np.subtract(cell["center_xyz"], frames[f-1][cid]["center_xyz"])
             for f, cells in frames.items() for cid, cell in cells.items() if cid in frames.get(f-1, {})]
    if not steps:
        return np.zeros(3), np.ones(3)
    drift = np.median(steps, axis=0)
    return drift, (np.median(np.abs(np.asarray(steps)-drift), axis=0)/.67449)**2 + 1/12


def intersects(a, b):
    extent = np.sqrt(np.diag(a["shape_matrix"])) + np.sqrt(np.diag(b["shape_matrix"]))
    return np.all(np.abs(np.subtract(a["center_xyz"], b["center_xyz"])) <= extent) and body_intersection(a, b)


def evidence_scale(value):
    return np.sign(value)*np.log1p(np.abs(value))


def center_options(cell, peers, original, detections, image, extent):
    recorded_sources = {idx for body in original if np.allclose(
        body["center_xyz"], cell["center_xyz"], atol=1e-8, rtol=0) for idx in body["source_candidate_ids"]}
    options, ids, emissions = [cell], [None], [0.]
    for det in detections:
        if det["cell_id"] not in recorded_sources and not intersects(det, cell):
            continue
        if np.allclose(det["center_xyz"], cell["center_xyz"]):
            continue
        trial = dict(cell, center_xyz=det["center_xyz"])
        if any(min(containment(trial, other)) <= 1 for other in peers):
            continue
        options.append(trial)
        ids.append(det["cell_id"])
        emissions.append(float(evidence_scale(_spatial_gain(cell, trial, peers, image, extent))))
    if len(options) > 1:
        # Equal total prior weight for keeping the incumbent and for its entire group of alternatives.
        emissions[1:] = (np.asarray(emissions[1:]) - np.log(len(options)-1)).tolist()
    return options, ids, emissions


def transition(previous, options, images, neighbors, extent, drift, scale):
    if len(previous)*len(options) == 1:
        return np.zeros((1, 1))
    backward = _directional(previous, options, images[0], images[1], neighbors[0], extent)
    forward = _directional(options, previous, images[1], images[0], neighbors[1], extent)
    values = .5*(evidence_scale(backward) + evidence_scale(forward).T)
    for i, a in enumerate(previous):
        for j, b in enumerate(options):
            delta = np.subtract(b["center_xyz"], a["center_xyz"]) - drift
            values[i,j] -= 2*np.log1p(np.sum(delta**2/scale)/3)
    return values


def path_marginals(span):
    scores = [np.zeros(1)]
    matrices = []
    for row in span:
        matrix = np.array(row["transition"]) + row["emission"]
        matrices.append(matrix)
        scores.append(logsumexp(scores[-1][:,None] + matrix, axis=0))
    backward = np.zeros(len(scores[-1]))
    weights = []
    for i in reversed(range(len(span))):
        log_weight = scores[i+1] + backward
        weights.append(np.exp(log_weight - logsumexp(log_weight)))
        backward = logsumexp(matrices[i] + backward[None,:], axis=1)
    return list(reversed(weights))


def frame_poses(cells, evidence):
    total = defaultdict(float)
    for row, weights in evidence.values():
        for source, weight in zip(row["ids"][1:], weights[1:]):
            total[source] += weight
    proposals, moved = [], set()
    for i, cell in enumerate(cells):
        row, weights = evidence[cell["cell_id"]]
        mass = [w/max(1., total[s]) for s,w in zip(row["ids"][1:], weights[1:])]
        center = np.r_[1-sum(mass), mass] @ np.asarray(row["centers"])
        proposals.append(dict(cell, center_xyz=center.tolist()))
        if mass:
            moved.add(i)
    # Resolve conflicts simultaneously, including any created by reverting a peer.
    while moved:
        bad = {idx for i,j in combinations(range(len(cells)),2)
               if min(containment(proposals[i],proposals[j])) <= 1 for idx in (i,j)} & moved
        if not bad:
            break
        for i in bad:
            proposals[i] = cells[i]
        moved -= bad
    return separate_final_ellipsoids(proposals)[0]


def refine(profile, baseline, joint, out):
    paths = read_profile(profile)
    manifest, hierarchy, base_seal = validate_baseline(baseline)
    upstream = read_json(joint / "prediction_seal.json")
    if (upstream["status"] != "complete" or upstream["gt_access"] or
            upstream["lineage_sha256"] != sha(joint / "lineage.json") or
            upstream["stamp"]["baseline_manifest_sha256"] != base_seal["manifest_sha256"] or
            upstream["stamp"]["config_sha256"] not in {sha(p) for p in paths.values()}):
        raise ValueError("Upstream lineage and baseline must be a matching, sealed allowed run")
    lineage = read_json(joint / "lineage.json")
    source_files = [Path(__file__).resolve(), SCRIPTS/"hayes_joint/pose.py",
                    SCRIPTS/"hayes_temporal_runtime.py", SCRIPTS/"hayes_hierarchy_runtime.py",
                    SCRIPTS/"hayes_tracking/assignment.py", SCRIPTS/"hayes_tracking/final_contact.py",
                    SCRIPTS/"hayes_tracking/ellipsoid_contact.py"]
    stamp = dict(source={p.name:sha(p) for p in source_files}, config_sha256=sha(profile),
                 baseline_manifest_sha256=base_seal["manifest_sha256"], upstream_seal_sha256=sha(joint/"prediction_seal.json"),
                 upstream_profile_sha256=upstream["stamp"]["config_sha256"],
                 libraries={n:importlib.metadata.version(n) for n in ("numpy","scipy","tifffile")})
    store = StageStore(out/"stages", stamp)
    frames = {row["frame"]:{c["cell_id"]:c for c in row["cells"]} for row in lineage["frames"]}
    records = {r["frame"]:r for r in manifest["frames"]}
    original = {r["frame"]:r["cells"] for r in hierarchy["frames"]}
    extent = manifest["settings"]["roi_extent_multiplier"]
    drift, scale = motion_scale(frames)
    volumes = Volumes(manifest)
    by_id, previous = defaultdict(list), {}
    for f, cells in frames.items():
        def fit_frame():
            record = records[f]
            raw = retry_io((baseline/record["detections_path"]).read_bytes)
            if digest_bytes(raw) != record["detection_sha256"]:
                raise ValueError(f"Native detections changed at frame {f}")
            detections = json.loads(raw)["cells"]
            image = volumes.get(f)
            result = {}
            for cid, cell in cells.items():
                peers = [c for k,c in cells.items() if k != cid]
                options, ids, emission = center_options(cell, peers, original[f], detections, image, extent)
                pair = np.zeros((1,len(options)))
                if cid in previous and f-1 in frames:
                    prev = frames[f-1][cid]
                    old_options = [dict(prev,center_xyz=x) for x in previous[cid]["centers"]]
                    old_peers = [c for k,c in frames[f-1].items() if k != cid]
                    pair = transition(old_options, options, (volumes.get(f-1),image), (old_peers,peers),
                                      extent, drift, scale)
                result[cid] = dict(frame=f, ids=ids, centers=[c["center_xyz"] for c in options],
                                   emission=emission, transition=pair.tolist())
            return result
        previous = store.get(f"texture/f{f:04}.json", fit_frame)
        for cid,row in previous.items():
            by_id[cid].append(row)
    by_frame = defaultdict(dict)
    for cid, rows in by_id.items():
        breaks = np.flatnonzero(np.diff([r["frame"] for r in rows]) != 1)+1
        for ids in np.split(np.arange(len(rows)), breaks):
            span = [rows[i] for i in ids]
            for row, weights in zip(span,path_marginals(span)):
                by_frame[row["frame"]][cid] = (row, weights)
    output_frames = [dict(fr, cells=frame_poses(fr["cells"], by_frame[fr["frame"]])) for fr in lineage["frames"]]
    if (stamp["source"] != {p.name:sha(p) for p in source_files} or sha(profile)!=stamp["config_sha256"]
        or sha(joint/"prediction_seal.json")!=stamp["upstream_seal_sha256"] or
        sha(joint/"lineage.json")!=upstream["lineage_sha256"] or
        sha(baseline/"manifest.json")!=base_seal["manifest_sha256"] or
        sha(baseline/"lineage.json")!=base_seal["lineage_sha256"]):
        raise RuntimeError("Inference inputs changed while fitting centers")
    write_json(out/"lineage.json",dict(lineage, frames=output_frames,
               geometry_mode="Mean center over native pose alternatives scored by adjacent 3D texture"))
    write_json(out/"prediction_seal.json",dict(status="complete",gt_access=False,stamp=stamp,
               lineage_sha256=sha(out/"lineage.json"), stage_hashes=store.outputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config","output","input-dir","baseline","joint"):
        parser.add_argument("--"+key,type=Path,required=key in ("config","output"))
    parser.add_argument("--start",type=int)
    parser.add_argument("--end",type=int)
    args = parser.parse_args()
    paths = read_profile(args.config)
    if args.input_dir is not None:
        if args.baseline or args.joint or args.start is None or args.end is None:
            parser.error("Raw inference needs a frame interval and a separate output directory")
        run = args.output/"upstream"
        subprocess.run([sys.executable,str(SCRIPTS/"hayes_joint_runtime.py"),"--config",str(paths["upstream"]),
                        "--input-dir",str(args.input_dir),"--start",str(args.start),"--end",str(args.end),
                        "--output",str(run)],check=True)
        args.baseline, args.joint = run/"baseline", run/"joint"
    elif not (args.baseline and args.joint) or args.start is not None or args.end is not None:
        parser.error("Specify both sealed inputs or the raw image sequence and frame interval")
    if args.output.resolve() in (args.joint.resolve(),args.baseline.resolve()):
        parser.error("Refinement must be written to a separate directory")
    refine(args.config.resolve(),args.baseline.resolve(),args.joint.resolve(),args.output.resolve())


if __name__ == "__main__":
    main()
