from __future__ import annotations

from dataclasses import dataclass, replace
import unittest

import numpy as np

from celluniverse_napari_app.tracking.auto_lineage_evidence import (
    EvidenceCancelled, ImageValleyEvidence, TiffValleyEvidence, ValleyOptions,
    ValleySamplingConfig, measure_bridge_valley,
)


@dataclass
class Cell:
    x: float
    y: float
    z: float
    a: float = 4.0
    b: float = 4.0
    c: float = 4.0


def blobs(z_scale=1.0, *, connected=False, axis="x"):
    z, y, x = np.indices((int(64/z_scale)+1, 65, 65), dtype=float)
    z *= z_scale
    axial, first, second = (z, x, y) if axis == "z" else (x, y, z)
    radial = (first-32)**2+(second-32)**2
    if connected:
        image = 100*np.exp(-((axial-32)**2/(2*14**2)+radial/(2*3**2)))
    else:
        image = sum(100*np.exp(-((axial-center)**2+radial)/(2*3**2)) for center in (24, 40))
    image = image.astype(np.float32)
    if axis == "z":
        cells = (Cell(32, 32, 24/z_scale, c=4/z_scale),
                 Cell(32, 32, 40/z_scale, c=4/z_scale))
    else:
        cells = (Cell(24, 32, 32/z_scale, c=4/z_scale),
                 Cell(40, 32, 32/z_scale, c=4/z_scale))
    return image, cells


class ValleyEvidenceTests(unittest.TestCase):
    def test_two_blobs_have_valley_but_connected_bright_body_does_not(self):
        image, cells = blobs()
        valley = measure_bridge_valley(image, cells)
        connected, _ = blobs(connected=True)
        bridge = measure_bridge_valley(connected, cells)
        self.assertTrue(valley["available"], valley)
        self.assertTrue(bridge["available"], bridge)
        self.assertGreater(valley["valley_score"], 0.85)
        self.assertLess(bridge["valley_score"], 0.05)
        self.assertGreater(valley["cross_section_samples"], 1)
        self.assertEqual(valley["sample_count"], 41*17)
        self.assertIn("not a complete", valley["reason"])

    def test_positive_linear_intensity_change_keeps_depth(self):
        image, cells = blobs()
        first = measure_bridge_valley(image, cells)
        second = measure_bridge_valley(image.astype(float)*7+1000, cells)
        self.assertAlmostEqual(first["valley_score"], second["valley_score"], places=6)

    def test_flat_image_is_unavailable_not_a_fabricated_zero(self):
        _, cells = blobs()
        result = measure_bridge_valley(np.full((65, 65, 65), 7, np.uint16), cells)
        self.assertFalse(result["available"])
        self.assertIsNone(result["valley_score"])
        self.assertIn("flat", result["reason"])

    def test_calibrated_anisotropic_z_sampling_matches_physical_axis(self):
        image, cells = blobs(axis="z")
        anisotropic, anisotropic_cells = blobs(z_scale=2, axis="z")
        original = measure_bridge_valley(image, cells)
        calibrated = measure_bridge_valley(anisotropic, anisotropic_cells, z_scale=2)
        self.assertTrue(calibrated["available"], calibrated)
        self.assertAlmostEqual(original["valley_score"], calibrated["valley_score"], delta=0.025)
        self.assertEqual(original["cylinder_radius"], calibrated["cylinder_radius"])

    def test_ui_provider_uses_actual_spacing_without_changing_xy_pixel_width(self):
        image, cells = blobs(z_scale=2, axis="z")
        reference = measure_bridge_valley(image, cells, z_scale=2)
        provider = TiffValleyEvidence(lambda frame: image, scale_zyx=(.8, .4, .4),
                                     options=ValleyOptions(), cancelled=lambda: False)
        measured = provider(15, 16, None, *cells)
        self.assertAlmostEqual(reference["valley_score"], measured["valley_score"])
        self.assertEqual(reference["cylinder_radius"], measured["cylinder_radius"])
        self.assertEqual(provider.metadata()["voxel_spacing_zyx"], (.8, .4, .4))
        self.assertEqual(provider.metadata()["z_scale"], 2.)

    def test_invalid_bounds_geometry_and_sample_nonfinite_are_unavailable(self):
        image, cells = blobs()
        cases = [
            (image, (replace(cells[0], x=-1), cells[1])),
            (image, (replace(cells[0], a=0), cells[1])),
            (image, (replace(cells[0], x=float("nan")), cells[1])),
            (image, (cells[0], cells[0])),
            (image[0], cells),
            (np.ma.masked_array(image), cells),
        ]
        for volume, pair in cases:
            with self.subTest(pair=pair, shape=volume.shape):
                result = measure_bridge_valley(volume, pair)
                self.assertFalse(result["available"])
                self.assertIsNone(result["valley_score"])
        image[32, 32, 32] = np.nan
        result = measure_bridge_valley(image, cells)
        self.assertFalse(result["available"])
        self.assertIn("nonfinite", result["reason"])

    def test_unsampled_nan_is_not_a_full_volume_scan(self):
        image, cells = blobs()
        image[0, 0, 0] = np.nan
        self.assertTrue(measure_bridge_valley(image, cells)["available"])

    def test_sampler_does_not_cast_or_modify_full_uint16_volume(self):
        image, cells = blobs()
        integer_image = (image*100).astype(np.uint16)
        before = integer_image.copy()
        result = measure_bridge_valley(integer_image, cells)
        self.assertTrue(result["available"])
        np.testing.assert_array_equal(integer_image, before)
        self.assertEqual(integer_image.dtype, np.uint16)

    def test_provider_retains_only_current_frame_and_bounded_pair_results(self):
        image, cells = blobs()
        image[:, :, :32] *= .5
        reads = []
        def read(frame):
            reads.append(frame)
            return image
        provider = ImageValleyEvidence(read, config=ValleySamplingConfig(max_pair_cache=2))
        first = provider(15, 16, None, *cells)
        second = provider(15, 16, None, *reversed(cells))
        self.assertAlmostEqual(first["valley_score"], second["valley_score"])
        self.assertAlmostEqual(first["daughter_peak_1"], second["daughter_peak_2"])
        self.assertAlmostEqual(first["daughter_peak_2"], second["daughter_peak_1"])
        self.assertLess(first["daughter_peak_1"], first["daughter_peak_2"])
        self.assertIs(provider._volume, image)
        self.assertEqual(reads, [16])
        for offset in (0.1, 0.2, 0.3):
            provider(15, 16, None, replace(cells[0], y=32+offset), cells[1])
        self.assertEqual(len(provider._cache), 2)
        provider(16, 17, None, *cells)
        self.assertEqual(reads, [16, 17])
        self.assertEqual(len(provider._cache), 1)
        provider.clear()
        self.assertIsNone(provider._volume)
        self.assertEqual(len(provider._cache), 0)

    def test_failed_tiff_is_logged_once_and_retry_next_frame_does_not_invent_score(self):
        _, cells = blobs()
        reads, logs = [], []
        def read(frame):
            reads.append(frame)
            raise FileNotFoundError("Missing frame TIFF")
        provider = ImageValleyEvidence(read, log=logs.append)
        for _ in range(2):
            result = provider(15, 16, None, *cells)
            self.assertIsNone(result["valley_score"])
            self.assertFalse(result["available"])
        self.assertEqual(reads, [16])
        self.assertEqual(len(logs), 1)
        self.assertIn("geometry only", logs[0])
        provider(16, 17, None, *cells)
        self.assertEqual(reads, [16, 17])

    def test_cancel_before_and_after_volume_read(self):
        image, cells = blobs()
        reads = []
        provider = ImageValleyEvidence(lambda frame: reads.append(frame) or image, cancel=lambda: True)
        with self.assertRaises(EvidenceCancelled):
            provider(15, 16, None, *cells)
        self.assertEqual(reads, [])
        stopped = [False]
        def read(frame):
            stopped[0] = True
            return image
        provider = ImageValleyEvidence(read, cancel=lambda: stopped[0])
        with self.assertRaises(EvidenceCancelled):
            provider(15, 16, None, *cells)
        with self.assertRaises(EvidenceCancelled):
            measure_bridge_valley(image, cells, cancel=lambda: True)

    def test_config_bounds_and_metadata_make_all_sampling_controls_explicit(self):
        for values in ({"axial_samples": 1000}, {"radial_rings": 0},
                       {"axial_samples": 9.5}, {"edge_fraction": 0.4},
                       {"min_absolute_contrast": float("nan")}, {"max_pair_cache": 0},
                       {"bridge_start_fraction": .401, "bridge_end_fraction": .402},
                       {"min_cylinder_radius": 9, "max_cylinder_radius": 8}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ValleySamplingConfig(**values)
        provider = ImageValleyEvidence(lambda frame: None)
        self.assertEqual(provider.metadata()["sampling"], ValleySamplingConfig().to_dict())
        self.assertTrue(provider.metadata()["requires_raw_tiff"])
        with self.assertRaises(ValueError):
            ImageValleyEvidence(lambda frame: None, z_scale=0)


if __name__ == "__main__":
    unittest.main()
