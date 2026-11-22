"""Refine only backwards-translated daughter templates using THIS frame's support.

A template copied from t+1 predicts position and orientation, but t-specific
volume was never fitted. A mutually owned native observation supplies a volume
alternative. Its acceptance requires better intensity-drop alignment across 3D
surface directions, after downweighting neighboring signal. Other bodies in the
same frame calibrate where the fluorescent gradient sits relative to the modeled
shell. This is an image model and its sectors are not independent statistical samples.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import qmc
from scipy.special import logsumexp

# Antipodal spherical quadrature. Scoring precision is not a biological cutoff.
_uv = qmc.Sobol(d=2, scramble=True, seed=11042026).random_base2(7)
_z = 2 * _uv[:, 0] - 1
_phi = 2 * np.pi * _uv[:, 1]
_xy = np.sqrt(1 - _z**2)
_ray = np.column_stack((_xy * np.cos(_phi), _xy * np.sin(_phi), _z))
DIRECTIONS = np.vstack((_ray, -_ray))
SECTORS = (DIRECTIONS > 0) @ np.array([1, 2, 4])
FRACTIONS = np.linspace(0, 1, 48)
_VOLUME_SAMPLE = qmc.Sobol(d=3, scramble=True, seed=11042026).random_base2(12)


def _rho2(delta, matrix):
    return np.einsum("...i,...i->...", delta @ np.linalg.inv(matrix), delta)


def _sample(image, xyz):
    return map_coordinates(
        image,
        xyz.reshape(-1, 3)[:, ::-1].T,
        order=1,
        mode="nearest",
        prefilter=False,
        output=np.float64,
    ).reshape(xyz.shape[:-1])


def _signal_extent(cell, neighbors, image, spacing, extent):
    # The wider observed fluorescent signal determines how far each ray should
    # be inspected. Its moment is a scan envelope, never the output shape.
    c = np.asarray(cell["center_xyz"])
    rc = extent * np.sqrt(np.diag(cell["shape_matrix"]))
    lo, hi = np.maximum(0, c - rc), np.minimum(np.array(image.shape[::-1]) - 1, c + rc)
    xyz = lo + (hi - lo) * _VOLUME_SAMPLE
    dx = (xyz - c) * spacing
    S = np.diag(spacing)
    own = np.exp(-0.5 * _rho2(dx, S @ cell["shape_matrix"] @ S))
    others = sum(
        (
            np.exp(-0.5 * _rho2(xyz - n["center_xyz"], n["shape_matrix"]))
            for n in neighbors
        ),
        np.zeros(len(own)),
    )
    owner = own / np.maximum(own + others, 1e-100)
    y = np.log1p(np.maximum(_sample(image, xyz), 0))
    mean = np.quantile(y, [0.2, 0.8])
    sd = np.repeat(max(np.std(y), 1e-5), 2)
    p = np.full(2, 0.5)
    for _ in range(20):
        probs = (
            np.log(np.maximum(p, 1e-10))
            - np.log(sd)
            - 0.5 * ((y[:, None] - mean) / sd) ** 2
        )
        resp = np.exp(probs - logsumexp(probs, axis=1)[:, None])
        mass = resp.sum(axis=0) + 1e-10
        mean = (resp.T @ y) / mass
        sd = np.maximum(
            np.sqrt(np.sum(resp * (y[:, None] - mean) ** 2, axis=0) / mass),
            max(np.std(y) * 1e-3, 1e-5),
        )
        p = mass / mass.sum()
    w = resp[:, int(np.argmax(mean))] * owner
    moment = 5 * (dx.T * w) @ dx / max(w.sum(), 1e-20) + np.eye(3) * 1e-9
    return 1 / np.sqrt(_rho2(DIRECTIONS, moment))


def _profile(cell, neighbors, image, spacing, extent, nearest):
    S = np.diag(spacing)
    A = S @ cell["shape_matrix"] @ S
    radii = 1 / np.sqrt(_rho2(DIRECTIONS, A))
    native_radii = 1 / np.sqrt(_rho2(DIRECTIONS, S @ nearest["shape_matrix"] @ S))
    bound = extent * np.maximum.reduce(
        [radii, native_radii, _signal_extent(cell, neighbors, image, spacing, extent)]
    )
    r = bound[:, None] * FRACTIONS
    c = np.asarray(cell["center_xyz"])
    d = DIRECTIONS[:, None, :] / spacing
    h = np.sqrt(np.sum((DIRECTIONS * spacing) ** 2, axis=1))[:, None]
    inside = c + np.maximum(0, r - h)[:, :, None] * d
    outside = c + (r + h)[:, :, None] * d
    valid = np.all(
        (inside >= 0)
        & (outside >= 0)
        & (inside <= np.array(image.shape[::-1]) - 1)
        & (outside <= np.array(image.shape[::-1]) - 1),
        axis=2,
    )
    contrast = np.maximum(0, _sample(image, inside) - _sample(image, outside))
    xyz = c + r[:, :, None] * d
    own = np.exp(-0.5 * (r / radii[:, None]) ** 2)
    other = sum(
        (
            np.exp(-0.5 * _rho2(xyz - n["center_xyz"], np.asarray(n["shape_matrix"])))
            for n in neighbors
        ),
        np.zeros_like(r),
    )
    weighted = contrast * valid * own / np.maximum(own + other, 1e-100)
    mass = weighted.sum(axis=1)
    usable = mass > 0
    location = (weighted * r).sum(axis=1) / np.maximum(mass, 1e-100)
    ratio = float(np.median(location[usable] / radii[usable])) if usable.any() else None
    normalized = weighted / np.maximum(contrast.max(axis=1)[:, None], 1e-100)
    return radii / bound, normalized, ratio


def _edge_score(data, fraction):
    radii, profile, _ = data
    return np.array(
        [
            np.interp(x, FRACTIONS, y, left=0, right=0)
            for x, y in zip(fraction * radii, profile)
        ]
    )


def _same_pose(a, b):
    return np.allclose(
        a["center_xyz"], b["center_xyz"], atol=1e-9, rtol=0
    ) and np.allclose(a["shape_matrix"], b["shape_matrix"], atol=1e-9, rtol=1e-10)


def refine_retimed_extents(
    geometry, timing_evidence, manifest, baseline_directory, volume_get
):
    """Return (geometry, audit); preserve centers/graph, do not mutate source cells.

    Applied timing records contain the original copied poses. Match by pose rather
    than cell ID so provisional relinking cannot misapply a change to another body.
    Volume loader must supply the TIFF verified against the input manifest.
    """
    timing = {}
    for event in timing_evidence:
        if event.get("applied"):
            timing.setdefault(event["frame"], []).extend(event["cells"])
    recorded = {r["frame"]: r for r in manifest["frames"]}
    spacing = np.asarray(manifest["coordinate_system"]["spacing_xyz"])
    extent = manifest["settings"]["roi_extent_multiplier"]
    frames = []
    audit = []
    for frame in geometry["frames"]:
        f = frame["frame"]
        cells = frame["cells"]
        eligible = [
            i
            for i, c in enumerate(cells)
            if sum(_same_pose(c, p) for p in timing.get(f, [])) == 1
        ]
        if not eligible:
            frames.append(frame)
            continue
        row = recorded[f]
        path = Path(row["detections_path"])
        raw = (
            path if path.is_absolute() else Path(baseline_directory) / path
        ).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["detection_sha256"]:
            raise ValueError(f"Native detections changed for frame {f}")
        native = json.loads(raw)["cells"]
        if not native:
            frames.append(frame)
            continue

        def distance(c, n):
            return np.linalg.norm(
                np.subtract(c["center_xyz"], n["center_xyz"]) * spacing
            )

        closest = [min(native, key=lambda n: distance(c, n)) for c in cells]
        image = volume_get(f)
        profiles = [
            _profile(c, cells[:i] + cells[i + 1 :], image, spacing, extent, closest[i])
            for i, c in enumerate(cells)
        ]
        output = list(cells)
        for i in eligible:
            c, n = cells[i], closest[i]
            delta = np.subtract(c["center_xyz"], n["center_xyz"])
            # A candidate must be the distinct same object under both centers.
            owner = min(range(len(cells)), key=lambda j: distance(cells[j], n))
            if (
                owner != i
                or _rho2(delta, c["shape_matrix"]) > 1.0
                or _rho2(delta, n["shape_matrix"]) > 1.0
            ):
                audit.append(
                    dict(
                        frame=f,
                        cell=c["cell_id"],
                        accepted=False,
                        reason="no mutual native support",
                    )
                )
                continue
            ref = [
                profile[2]
                for j, profile in enumerate(profiles)
                if i != j and profile[2] is not None and profile[2] > 0
            ]
            cal = float(np.median(ref)) if ref else 1.0
            scale = (
                np.linalg.det(n["shape_matrix"]) / np.linalg.det(c["shape_matrix"])
            ) ** (1 / 6)
            gain = _edge_score(profiles[i], cal * scale) - _edge_score(profiles[i], cal)
            sector = np.array([gain[SECTORS == j].mean() for j in range(8)])
            uncertainty = sector.std(ddof=1) / np.sqrt(8) * np.sqrt(2 * np.log(2))
            accepted = bool(sector.mean() > uncertainty)
            if accepted:
                output[i] = dict(
                    c, shape_matrix=(np.asarray(c["shape_matrix"]) * scale**2).tolist()
                )
            audit.append(
                dict(
                    frame=f,
                    cell=c["cell_id"],
                    native=n["cell_id"],
                    scale=float(scale),
                    calibrated_fraction=cal,
                    edge_gain=float(sector.mean()),
                    uncertainty=float(uncertainty),
                    accepted=accepted,
                )
            )
        frames.append(dict(frame, cells=output))
    return dict(geometry, frames=frames), audit
