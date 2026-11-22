"""Refine the center of a merged observation using native detections on the same track.

A merge can retain one identity while pooling peaks from distinct objects. On
either side of the merge, a unique native source can provide a less ambiguous
position. Compare the incumbent center to a mixture of its recorded source
centers, with equal prior mass for retaining and revising the center. The
weights are relative evidence, not calibrated probabilities of cell identity.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from hayes_tracking.assignment import containment
from hayes_tracking.final_contact import separate_final_ellipsoids


def _native_sources(frames, hierarchy, manifest, baseline):
    records = {record["frame"]: record for record in manifest["frames"]}
    tracked = {frame["frame"]: frame["cells"] for frame in hierarchy["frames"]}
    native, sources = {}, {}
    for f, cells in frames.items():
        record = records[f]
        raw = (Path(baseline) / record["detections_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["detection_sha256"]:
            raise ValueError(f"Native detection checksum mismatch in frame {f}")
        native[f] = {c["cell_id"]: c for c in json.loads(raw)["cells"]}
        for cid, cell in cells.items():
            matched = [c for c in tracked[f] if np.allclose(
                c["center_xyz"], cell["center_xyz"], rtol=0, atol=1e-8)]
            if len(matched) == 1:
                sources[f, cid] = matched[0].get("source_candidate_ids", [])
    return native, sources


def _neighbor_anchors(frames, native, sources, f, cid):
    anchors = []
    for direction in (-1, 1):
        t = f + direction
        while cid in frames.get(t, {}):
            ids = sources.get((t, cid), [])
            if len(ids) == 1:
                anchors.append((np.array(native[t][ids[0]]["center_xyz"]), t - f))
                break
            t += direction
    return anchors


def refine_centers(lineage, hierarchy, manifest, baseline):
    frames = {fr["frame"]: {c["cell_id"]: c for c in fr["cells"]} for fr in lineage["frames"]}
    native, sources = _native_sources(frames, hierarchy, manifest, baseline)
    steps = []
    for (f, cid), ids in sources.items():
        old = sources.get((f - 1, cid), [])
        if len(ids) == len(old) == 1:
            steps.append(np.subtract(native[f][ids[0]]["center_xyz"], native[f-1][old[0]]["center_xyz"]))
    if not steps:
        return lineage, []
    drift = np.median(steps, axis=0)
    # Raw voxel coordinates throughout. A uniform one-voxel bin has variance 1/12.
    variance = (np.median(np.abs(np.asarray(steps) - drift), axis=0) / .67449)**2 + 1/12
    evidence = []
    for (f, cid), ids in sorted(sources.items()):
        if len(ids) < 2:
            continue
        anchors = _neighbor_anchors(frames, native, sources, f, cid)
        if len(anchors) != 2:
            continue
        precision = np.array([1/abs(dt) for _, dt in anchors])
        mu = np.average([x - dt*drift for x, dt in anchors], weights=precision, axis=0)
        uncertainty = variance / precision.sum() + 1/12
        cell = frames[f][cid]
        options = np.array([cell["center_xyz"], *[native[f][i]["center_xyz"] for i in ids]])
        distance = ((options - mu)**2 / uncertainty).sum(axis=1)
        log_weights = -2 * np.log1p(distance/3)
        log_weights[1:] -= np.log(len(ids))
        weights = np.exp(log_weights - logsumexp(log_weights))
        # The odds in favor of moving must exceed the number of alternative sources.
        if weights[0] * (1 + len(ids)) >= 1:
            continue
        center = (weights @ options).tolist()
        proposal = dict(cell, center_xyz=center)
        if any(min(containment(proposal, peer)) <= 1 for pid, peer in frames[f].items() if pid != cid):
            continue
        frames[f][cid] = proposal
        evidence.append(dict(frame=f, cell=cid, source_ids=ids, source_weights=weights.tolist(),
                             previous_center=cell["center_xyz"], center=center,
                             anchor_frames=[f+dt for _,dt in anchors]))
    changed = {row["frame"] for row in evidence}
    records = []
    for frame in lineage["frames"]:
        if frame["frame"] in changed:
            cells, _ = separate_final_ellipsoids(list(frames[frame["frame"]].values()))
            frame = dict(frame, cells=cells)
        records.append(frame)
    return dict(lineage, frames=records), evidence
