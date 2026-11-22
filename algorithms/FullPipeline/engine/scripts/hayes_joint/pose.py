"""Offline, GT-free comparison of linked poses with their recorded native inputs.

Each alternative needs one unique hierarchy center and one recorded source
detection. Track IDs may change when relinking. The spatial score fits a target
and neighbors to exactly the same TIFF voxels in two spatial folds. Large
perturbations with weak pixel support compete with native geometry. Viterbi
compares these poses using signed spatial evidence, center and shape innovations
and bidirectional adjacent-patch appearance. Angled sectors approximate residual
uncertainty; this is a model score, not a calibrated posterior probability.
The caller must recompute links and enforce solid nonintersection after selection.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import nnls
from scipy.stats import qmc

from hayes_tracking.ellipsoid_contact import ellipsoid_contact

_UNIT = qmc.Sobol(d=3, scramble=True, seed=11042026).random_base2(12)
_OCTANT = np.array([1, 2, 4])
_PARITY = np.array([i.bit_count() % 2 for i in range(8)])


def _box(bodies, shape, extent):
    centers = np.array([c["center_xyz"] for c in bodies])
    extents = np.array([extent * np.sqrt(np.diag(c["shape_matrix"])) for c in bodies])
    lo = np.maximum(0.0, (centers - extents).min(axis=0))
    hi = np.minimum(shape[::-1], (centers + extents).max(axis=0))
    if np.any(hi <= lo):
        raise ValueError("Empty pose refinement region")
    xyz = lo + (hi - lo) * _UNIT
    sectors = (xyz > (lo + hi) / 2) @ _OCTANT
    return xyz, sectors


def _sample(vol, xyz):
    return map_coordinates(
        vol, xyz[:, ::-1].T, order=1, mode="nearest", output=np.float64, prefilter=False
    )


def _rho2(xyz, body):
    delta = xyz - body["center_xyz"]
    return np.einsum("ij,ij->i", delta @ np.linalg.inv(body["shape_matrix"]), delta)


def _basis(xyz, body):
    rho = np.sqrt(np.maximum(0.0, _rho2(xyz, body)))
    return np.column_stack(
        (np.maximum(0.0, 1.0 - rho), np.maximum(0.0, 1.0 - np.abs(rho - 1.0)))
    )


def _spatial_gain(current, native, neighbors, image, extent):
    xyz, sectors = _box((current, native), image.shape, extent)
    y = _sample(image, xyz)
    nuisance = (
        np.column_stack([_basis(xyz, n) for n in neighbors])
        if neighbors
        else np.empty((len(y), 0))
    )
    nuisance = nuisance[:, nuisance.max(axis=0) > 1e-8]
    costs = []
    for body in (current, native):
        X = np.column_stack((_basis(xyz, body), nuisance))
        errors = np.zeros(len(y))
        for fold in (0, 1):
            test = _PARITY[sectors] == fold
            train = ~test
            xm, ym = X[train].mean(axis=0), y[train].mean()
            coef = nnls(X[train] - xm, y[train] - ym, maxiter=1000)[0]
            errors[test] = (y[test] - ym - (X[test] - xm) @ coef) ** 2
        costs.append(np.array([errors[sectors == j].mean() for j in range(8)]))
    gain = costs[0] - costs[1]
    z = gain.mean() / max(gain.std(ddof=1) / np.sqrt(8), 1e-8)
    return float(np.sign(z) * z * z / 2)


def _root(A, power):
    e, v = np.linalg.eigh(A)
    return (v * e**power) @ v.T


def _warp(A, B):
    a, inv = _root(A, 0.5), _root(A, -0.5)
    return inv @ _root(a @ B @ a, 0.5) @ inv


def _directional(targets, sources, image, ref, neighbors, extent):
    xyz, sectors = _box(targets, image.shape, extent)
    y = _sample(image, xyz)
    own = np.exp(-0.5 * _rho2(xyz, targets[0]))
    others = sum((np.exp(-0.5 * _rho2(xyz, n)) for n in neighbors), np.zeros(len(y)))
    w = own * own / np.maximum(own + others, 1e-100)
    costs = np.empty((len(targets), len(sources), 8))
    for i, a in enumerate(targets):
        for j, b in enumerate(sources):
            probe = (xyz - a["center_xyz"]) @ _warp(
                np.array(a["shape_matrix"]), np.array(b["shape_matrix"])
            ).T + b["center_xyz"]
            source = _sample(ref, probe)
            errors = np.empty(len(y))
            for fold in (0, 1):
                test = _PARITY[sectors] == fold
                train = ~test
                ww = w[train] / max(w[train].sum(), 1e-100)
                sm, ym = ww @ source[train], ww @ y[train]
                centered = source[train] - sm
                gain = max(
                    0.0,
                    (ww @ ((y[train] - ym) * centered))
                    / max(ww @ (centered**2), 1e-20),
                )
                errors[test] = (y[test] - ym - gain * (source[test] - sm)) ** 2
            for k in range(8):
                mask = sectors == k
                costs[i, j, k] = w[mask] @ errors[mask] / max(w[mask].sum(), 1e-100)
    diff = costs[0, 0] - costs
    z = diff.mean(axis=2) / np.maximum(diff.std(axis=2, ddof=1) / np.sqrt(8), 1e-9)
    return np.sign(z) * z * z / 2


def _robust_scale(data):
    med = np.median(data, axis=0)
    mad = np.median(np.abs(data - med), axis=0) / 0.67448975
    return med, np.where(mad > 1e-8, mad, np.maximum(np.std(data, axis=0), 1e-8))


def _dimensions(body, S):
    return 0.5 * np.log(np.linalg.eigvalsh(S @ body["shape_matrix"] @ S))


def _innov(a, b, radius, sp, S):
    return np.r_[
        (np.subtract(b["center_xyz"], a["center_xyz"]) * sp) / radius,
        _dimensions(b, S) - _dimensions(a, S),
    ]


def _native_candidates(frames, hierarchy, manifest, directory):
    stages = {r["frame"]: r for r in manifest["frames"]}
    history = {r["frame"]: r["cells"] for r in hierarchy["frames"]}
    candidates, deviations = {}, {}
    for f, bodies in frames.items():
        row = stages[f]
        path = Path(row["detections_path"])
        path = path if path.is_absolute() else Path(directory) / path
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["detection_sha256"]:
            raise ValueError(f"Native detections changed for frame {f}")
        native = {b["cell_id"]: b for b in json.loads(raw)["cells"]}
        for i, body in bodies.items():
            # The one-to-one native source lookup uses recorded hierarchy lineage,
            # never a nearest center chosen across unrelated hypotheses.
            matching = [
                h
                for h in history[f]
                if np.allclose(h["center_xyz"], body["center_xyz"], atol=1e-9, rtol=0)
            ]
            ids = (
                matching[0].get("source_candidate_ids", [])
                if len(matching) == 1
                else []
            )
            if len(ids) != 1 or ids[0] not in native:
                continue
            proposal = native[ids[0]]
            W = np.linalg.inv(np.linalg.cholesky(proposal["shape_matrix"]))
            offset = np.linalg.norm(
                W @ np.subtract(body["center_xyz"], proposal["center_xyz"])
            )
            strain = 0.5 * np.linalg.norm(
                np.log(np.linalg.eigvalsh(W @ body["shape_matrix"] @ W.T))
            )
            candidates[f, i] = proposal
            deviations[f, i] = np.log1p([offset, strain])
    return candidates, deviations


def refine_native_poses(geometry, hierarchy, manifest, baseline_directory, volume_get):
    """Return a new sequence and evidence; does not mutate input records."""
    frames = {
        r["frame"]: {c["cell_id"]: c for c in r["cells"]} for r in geometry["frames"]
    }
    extent = manifest["settings"]["roi_extent_multiplier"]
    sp = np.asarray(manifest["coordinate_system"]["spacing_xyz"])
    S = np.diag(sp)
    candidates, dev = _native_candidates(
        frames, hierarchy, manifest, baseline_directory
    )
    if not candidates:
        return geometry, dict(eligible=0, selected=[], comparisons=[])
    median, sd = _robust_scale(np.array(list(dev.values())))
    penalty = np.log(len(dev)) + np.log(2)
    comparisons = []
    gains = {}
    for (f, i), native in candidates.items():
        prior = 0.5 * np.sum((np.maximum(0.0, dev[f, i] - median) / sd) ** 2)
        if prior <= penalty:
            continue
        current = frames[f][i]
        others = [v for k, v in frames[f].items() if k != i]
        spatial = _spatial_gain(current, native, others, volume_get(f), extent)
        score = prior - penalty + spatial
        new_collision = any(
            ellipsoid_contact(native, v)["relation"] == "intersecting"
            and ellipsoid_contact(current, v)["relation"] != "intersecting"
            for v in others
        )
        comparisons.append(
            dict(
                frame=f,
                cell=i,
                native=native["cell_id"],
                prior=float(prior),
                spatial=float(spatial),
                penalty=float(penalty),
                new_collision=bool(new_collision),
            )
        )
        if score > 0 and not new_collision:
            gains[f, i] = float(score)
    radius = {
        (f, i): float(np.linalg.det(S @ b["shape_matrix"] @ S) ** (1 / 6))
        for f, c in frames.items()
        for i, b in c.items()
    }
    innovations = {
        (f, i): _innov(frames[f - 1][i], b, radius[f - 1, i], sp, S)
        for f, c in frames.items()
        for i, b in c.items()
        if i in frames.get(f - 1, {})
    }
    selected = []
    for i in sorted({i for _, i in gains}):
        population = [x for (_, j), x in innovations.items() if j != i]
        if not population:
            continue
        med, sigma = _robust_scale(np.asarray(population))
        times = sorted(f for f, cells in frames.items() if i in cells)
        for span in np.split(times, np.flatnonzero(np.diff(times) != 1) + 1):
            paths, scores, prev = [[]], np.zeros(1), None
            for f in map(int, span):
                options = [frames[f][i]]
                emissions = [0.0]
                if (f, i) in gains:
                    options.append(candidates[f, i])
                    emissions.append(gains[f, i])
                pair = np.zeros((len(scores), len(options)))
                if prev is not None:
                    if pair.size > 1:
                        a = [n for j, n in frames[f - 1].items() if j != i]
                        b = [n for j, n in frames[f].items() if j != i]
                        pair = 0.5 * (
                            _directional(
                                prev,
                                options,
                                volume_get(f - 1),
                                volume_get(f),
                                a,
                                extent,
                            )
                            + _directional(
                                options,
                                prev,
                                volume_get(f),
                                volume_get(f - 1),
                                b,
                                extent,
                            ).T
                        )
                    for j, old in enumerate(prev):
                        for k, new in enumerate(options):
                            delta = (
                                _innov(old, new, radius[f - 1, i], sp, S) - med
                            ) / sigma
                            pair[j, k] -= 0.5 * sum(delta**2)
                value = scores[:, None] + pair + np.asarray(emissions)[None, :]
                winners = np.argmax(value, axis=0)
                paths = [paths[j] + [k] for k, j in enumerate(winners)]
                scores = value[winners, np.arange(len(options))]
                prev = options
            for f, choice in zip(span, paths[int(np.argmax(scores))]):
                if choice:
                    selected.append((int(f), i))
    output = []
    selected_set = set(selected)
    for record in geometry["frames"]:
        cells = []
        for c in record["cells"]:
            key = record["frame"], c["cell_id"]
            if key in selected_set:
                n = candidates[key]
                c = dict(c, center_xyz=n["center_xyz"], shape_matrix=n["shape_matrix"])
            cells.append(c)
        output.append(dict(record, cells=cells))
    return dict(geometry, frames=output), dict(
        eligible=len(candidates), selected=selected, comparisons=comparisons
    )
