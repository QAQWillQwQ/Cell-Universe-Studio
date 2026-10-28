from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from celluniverse_napari_app.algorithms.biohub_best_runtime import (
    BEST_RESULTS_ENV,
    BiohubSampleMismatchError,
    inspect_auto_detection_config,
    locate_frozen_best_frame,
    parse_best_config_identity,
    parse_biohub_tiff_identity,
)


class BiohubBestRuntimeTests(unittest.TestCase):
    def test_identifies_named_best_config_and_tiff(self) -> None:
        config = Path(
            "6bba_0c7fa718_Best_EXP036_Miss0_Extra44.82Pct_dropout_peak_repro.yaml"
        )
        identity = parse_best_config_identity(config)
        tiff = parse_biohub_tiff_identity(
            Path("6bba_0c7fa718_ZYX_uint16_lossless_deflate_t019.tif")
        )

        self.assertIsNotNone(identity)
        self.assertEqual(identity.sample, "6bba_0c7fa718")
        self.assertEqual(identity.experiment, "EXP036")
        self.assertEqual(tiff.sample, "6bba_0c7fa718")
        self.assertEqual(tiff.frame, 19)

    def test_inspection_distinguishes_cpp_and_pipeline_only_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.yaml"
            base.write_text(
                "cellType: ellipsoid\ncell: {}\nsimulation: {}\nprob: {}\n",
                encoding="utf-8",
            )
            hybrid = root / (
                "6bba_0c7fa718_Best_EXP036_Miss0_Extra44.82Pct_dropout.yaml"
            )
            hybrid.write_text(
                "base_config: base.yaml\n"
                "biohub_temporal_dropout_peak_rescue:\n  enabled: true\n",
                encoding="utf-8",
            )
            pipeline = root / (
                "6bba_0e7c0d07_Best_EXP063_Miss0_Extra158.00Pct_geometry.yaml"
            )
            pipeline.write_text(
                "biohub_candidate_pipeline:\n  enabled: true\n",
                encoding="utf-8",
            )

            hybrid_profile = inspect_auto_detection_config(hybrid)
            pipeline_profile = inspect_auto_detection_config(pipeline)

            self.assertTrue(hybrid_profile.has_cpp_runtime)
            self.assertTrue(hybrid_profile.has_temporal_pipeline)
            self.assertFalse(pipeline_profile.has_cpp_runtime)
            self.assertTrue(pipeline_profile.has_temporal_pipeline)

    def test_inspection_recognizes_unified_density_profile_as_cpp_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "C_elegans_DensityAuto_Best.yaml"
            config.write_text(
                "unified_density_profile_yaml:\n"
                "  default_profile: concentrated\n"
                "profiles:\n"
                "  concentrated:\n"
                "    expanded_config:\n"
                "      cellType: ellipsoid\n"
                "      cell: {}\n"
                "      simulation: {}\n"
                "      prob: {}\n",
                encoding="utf-8",
            )

            profile = inspect_auto_detection_config(config)

            self.assertTrue(profile.has_cpp_runtime)
            self.assertFalse(profile.has_temporal_pipeline)
            self.assertIsNone(profile.best_identity)

    def test_inspection_recognizes_standalone_biophysics_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "C.elegans_BioPhysicsRule.yaml"
            config.write_text(
                "standalone_cell_lumen_biophysics:\n"
                "  enabled: true\n"
                "cellType: ellipsoid\ncell: {}\nsimulation: {}\nprob: {}\n",
                encoding="utf-8",
            )

            profile = inspect_auto_detection_config(config)

            self.assertTrue(profile.has_cpp_runtime)
            self.assertTrue(profile.has_biophysics_constraints)
            self.assertIsNone(profile.best_identity)

    def test_locates_matching_frozen_frame_from_registry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            best = root / "Best"
            result = best / "result_link"
            candidate_root = result / "6bba_0c7fa718" / "temporal_candidate_cells"
            candidate_root.mkdir(parents=True)
            frame_csv = candidate_root / "t007.csv"
            frame_csv.write_text(
                "file,name,x,y,z,majorRadius,bRadius,minorRadius\n"
                "t007.tif,c1,1,2,3,4,4,4\n",
                encoding="utf-8",
            )
            registry = best / "BEST_RESULTS.csv"
            with registry.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "sample",
                        "experiment",
                        "frame_interval",
                        "method",
                        "link_name",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "sample": "6bba_0c7fa718",
                        "experiment": "EXP036",
                        "frame_interval": "0-99",
                        "method": "dropout_peak_repro",
                        "link_name": "result_link",
                    }
                )
            config = root / (
                "6bba_0c7fa718_Best_EXP036_Miss0_Extra44.82Pct_dropout.yaml"
            )
            config.touch()
            tiff = root / "6bba_0c7fa718_ZYX_uint16_lossless_deflate_t007.tif"
            tiff.touch()

            frozen = locate_frozen_best_frame(
                config,
                tiff,
                {BEST_RESULTS_ENV: str(best)},
            )

            self.assertEqual(frozen.csv_path.resolve(), frame_csv.resolve())
            self.assertEqual(frozen.frame, 7)
            self.assertEqual(frozen.method, "dropout_peak_repro")

    def test_rejects_crossed_sample_before_loading_candidates(self) -> None:
        config = Path(
            "6bba_0e7c0d07_Best_EXP063_Miss0_Extra158.00Pct_geometry.yaml"
        )
        tiff = Path("6bba_0c7fa718_ZYX_uint16_lossless_deflate_t000.tif")

        with self.assertRaises(BiohubSampleMismatchError):
            locate_frozen_best_frame(config, tiff, {})


if __name__ == "__main__":
    unittest.main()
