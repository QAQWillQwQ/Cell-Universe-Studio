"""Backward registration of whole 3D intensity patches, without GT.

Future predicted tensors are translated, not refitted. Local and exhaustive
integer initialization provide competing proposals. A constant target receives
unit loss. Search radius and ROI extent come from the baseline settings; the
150 evaluation limit is a numerical budget, not a biological acceptance rule.
"""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import correlate
from scipy.optimize import least_squares


def cell_radius(cell, spacing):
    metric = np.diag(spacing)
    return float(
        np.linalg.det(metric @ np.asarray(cell['shape_matrix']) @ metric) ** (1.0 / 6.0)
    )


class Patch:
    def __init__(self, template, target, cell, neighbors, spacing, settings):
        spacing = np.asarray(spacing, dtype=float)
        if (
            template.ndim != 3
            or template.shape != target.shape
            or spacing.shape != (3,)
            or np.any(spacing <= 0)
        ):
            raise ValueError(
                'Registration requires equal 3D grids and positive XYZ spacing'
            )
        self.target = target.astype(float)
        self.spacing = spacing
        self.radius = cell_radius(cell, spacing)
        self.cell = cell
        c = np.asarray(cell['center_xyz'])
        extent = (
            np.sqrt(np.diag(cell['shape_matrix'])) * settings['roi_extent_multiplier']
        )
        self.lo = np.maximum(np.floor(c - extent) - 2, 0).astype(int)
        self.hi = np.minimum(np.ceil(c + extent) + 3, template.shape[::-1]).astype(int)
        z, y, x = np.mgrid[
            self.lo[2] : self.hi[2], self.lo[1] : self.hi[1], self.lo[0] : self.hi[0]
        ]
        self.xyz = np.column_stack([x.ravel(), y.ravel(), z.ravel()]).astype(float)
        self.values = template[z, y, x].ravel().astype(float)

        def window(obj):
            delta = self.xyz - obj['center_xyz']
            rho = np.einsum(
                'ni,ij,nj->n', delta, np.linalg.inv(obj['shape_matrix']), delta
            )
            return np.exp(-0.5 * rho)

        own = window(cell)
        others = sum((window(n) for n in neighbors), np.zeros(len(own)))
        self.w = own * own / np.maximum(own + others, np.finfo(float).tiny)
        # Intensity scale is shared and fixed for all translations of this patch.
        self.mean = float(np.average(self.values, weights=self.w))
        self.scale = max(
            float(np.sqrt(np.average((self.values - self.mean) ** 2, weights=self.w))),
            np.finfo(float).eps,
        )
        self.values = (self.values - self.mean) / self.scale
        self.ids = np.unique(
            np.linspace(
                0,
                len(self.xyz) - 1,
                min(len(self.xyz), settings['screen_voxels']),
                dtype=int,
            )
        )
        self.bound = float(settings['search_radius_multiplier'])
        lo = (
            -np.minimum(self.lo, self.bound * self.radius / self.spacing)
            * self.spacing
            / self.radius
        )
        hi = (
            np.minimum(
                np.array(target.shape[::-1]) - self.hi,
                self.bound * self.radius / self.spacing,
            )
            * self.spacing
            / self.radius
        )
        self.bounds = (np.minimum(lo, -1e-9), np.maximum(hi, 1e-9))

    def residual(self, q, ids, record=False):
        coords = self.xyz[ids] + q * self.radius / self.spacing
        target = (
            map_coordinates(
                self.target, coords[:, ::-1].T, order=1, mode='nearest', prefilter=False
            )
            - self.mean
        ) / self.scale
        v = self.values[ids]
        w = self.w[ids]
        total = w.sum()
        vm = float(w @ v / total)
        tm = float(w @ target / total)
        gain = max(
            0.0,
            float(
                w
                @ ((v - vm) * (target - tm))
                / max(w @ ((v - vm) ** 2), np.finfo(float).eps)
            ),
        )
        offset = tm - gain * vm
        variance = float(w @ ((target - tm) ** 2) / total)
        raw_res = np.sqrt(w / total) * (target - gain * v - offset)
        res = (
            raw_res / np.sqrt(variance)
            if variance > np.finfo(float).eps
            else np.sqrt(w / total)
        )
        if record:
            return dict(
                weighted_mse=float(raw_res @ raw_res),
                normalized_mse=float(res @ res),
                gain=gain,
                offset=offset,
                weighted_target_variance=float(w @ ((target - tm) ** 2) / total),
            )
        return res

    def coarse(self):
        lower = np.ceil(self.bounds[0] * self.radius / self.spacing).astype(int)
        upper = np.floor(self.bounds[1] * self.radius / self.spacing).astype(int)
        start = self.lo + lower
        end = self.hi + upper
        image = (
            self.target[start[2] : end[2], start[1] : end[1], start[0] : end[0]]
            - self.mean
        ) / self.scale
        shape = tuple((self.hi - self.lo)[::-1])
        weights = self.w.reshape(shape)
        template = self.values.reshape(shape)
        mass = weights.sum()
        mean = float(np.sum(weights * template) / mass)
        kernel = weights * (template - mean)
        numerator = correlate(image, kernel, mode='valid', method='fft')
        total = correlate(image, weights, mode='valid', method='fft')
        square = correlate(image * image, weights, mode='valid', method='fft')
        variance = np.maximum(square - total * total / mass, 0.0)
        template_variance = float(np.sum(weights * (template - mean) ** 2))
        denominator = variance * template_variance
        correlation = np.zeros(numerator.shape)
        np.divide(
            np.maximum(numerator, 0) ** 2,
            denominator,
            out=correlation,
            where=denominator > np.finfo(float).eps,
        )
        correlation = np.clip(correlation, 0, 1)
        best = np.unravel_index(np.argmax(correlation), correlation.shape)
        shift = np.array(best[::-1]) + lower
        q = shift * self.spacing / self.radius
        return q, dict(
            integer_shift_xyz=shift.tolist(),
            integer_score=float(1 - correlation[best]),
            tested_translations=int(correlation.size),
        )

    def fit(self, coarse_start=True):
        q, coarse = self.coarse() if coarse_start else (np.zeros(3), None)
        return self._fit_from(q, coarse)

    def fit_from_anchor(self, anchor, *, max_nfev=150):
        """Offer a known previous body as a competing registration seed.

        This never replaces the automatic local/coarse proposals. A small child
        must not exclude a plausible existing mother solely because its radius
        makes the automatic search window smaller. Include the anchor body box,
        bounded by the image support, and report any clipped boundary seed.
        The caller must compare complete competing scenes before changing links;
        an independently good fit can reuse a neighbor's signal incorrectly.
        """
        if not isinstance(max_nfev, int) or max_nfev <= 0:
            raise ValueError('Registration fit budget must be a positive integer')
        center = np.asarray(anchor['center_xyz'], dtype=float)
        tensor = np.asarray(anchor['shape_matrix'], dtype=float)
        if (center.shape != (3,) or tensor.shape != (3, 3)
                or not np.all(np.isfinite(center))
                or not np.all(np.isfinite(tensor))
                or not np.allclose(tensor, tensor.T)
                or np.any(np.linalg.eigvalsh(tensor) <= 0)):
            raise ValueError('Registration anchor requires finite center and positive body tensor')
        q = (center - self.cell['center_xyz']) * self.spacing / self.radius
        extent = np.sqrt(np.diag(tensor)) * self.spacing / self.radius
        original = self.bounds
        lower = np.maximum(np.minimum(original[0], q - extent),
                           -self.lo * self.spacing / self.radius)
        upper = np.minimum(np.maximum(original[1], q + extent),
                           (np.asarray(self.target.shape[::-1]) - self.hi)
                           * self.spacing / self.radius)
        self.bounds = (np.minimum(lower, -1e-9), np.maximum(upper, 1e-9))
        seed = np.clip(q, *self.bounds)
        try:
            result = self._fit_from(seed, None, max_nfev=max_nfev)
            result['anchor'] = dict(
                cell_id=anchor.get('cell_id'), center_xyz=center.tolist(),
                shape_matrix=tensor.tolist(), seed_normalized=q.tolist(),
                used_seed_normalized=seed.tolist(),
                outside_automatic_bounds=bool(np.any(q < original[0])
                                              or np.any(q > original[1])),
                seed_clipped_to_image_support=bool(np.any(seed != q)),
                initial_score=self.residual(seed, np.arange(len(self.xyz)), True),
                automatic_bounds_normalized=[b.tolist() for b in original],
            )
            return result
        finally:
            # Different candidate seeds and later automatic fits stay independent.
            self.bounds = original

    def _fit_from(self, q, coarse, *, max_nfev=150):
        q = np.clip(q, *self.bounds)
        screen = least_squares(
            self.residual,
            q,
            args=(self.ids,),
            bounds=self.bounds,
            x_scale='jac',
            diff_step=1e-4,
            max_nfev=max_nfev,
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
        )
        allids = np.arange(len(self.xyz))
        sol = least_squares(
            self.residual,
            screen.x,
            args=(allids,),
            bounds=self.bounds,
            x_scale='jac',
            diff_step=1e-4,
            max_nfev=max_nfev,
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
        )
        shift = sol.x * self.radius / self.spacing
        cell = dict(
            center_xyz=(np.array(self.cell['center_xyz']) + shift).tolist(),
            shape_matrix=self.cell['shape_matrix'],
        )
        return dict(
            coarse=coarse,
            cell=cell,
            success=bool(sol.success),
            message=str(sol.message),
            nfev=int(sol.nfev),
            shift_xyz=shift.tolist(),
            shift_physical=(shift * self.spacing).tolist(),
            before=self.residual(np.zeros(3), allids, True),
            after=self.residual(sol.x, allids, True),
            full_voxels=len(allids),
            screen_voxels=len(self.ids),
            bounds_normalized=[b.tolist() for b in self.bounds],
        )
