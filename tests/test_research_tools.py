"""Preserve evidence and prevent validation probes from claiming false success."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import archive_research_output as archive
import verify_packaged_detection as probe
from verify_cell_lumen_backend import BackendRun


class ArchiveTests(unittest.TestCase):
    def test_move_preserves_bytes_empty_directories_and_user_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "frozen_g2_pos1_f5_20261015"
            run.mkdir()
            (run / "empty").mkdir()
            data = b'{"original_path":"/old/output/frame.csv"}\n'
            (run / "report.json").write_bytes(data)
            for name in ("manual_initials", "builds", "install-records", "new_experiment"):
                (root / name).mkdir()
                (root / name / "keep.csv").write_bytes(b"annotation")
            before = archive.inventory(run)
            plan = archive.make_plan(root)
            self.assertEqual(len(plan), 1)
            receipt = root / "experiments/archive_20261017"
            result = archive.apply_plan(plan, receipt)
            target = Path(plan[0]["destination"])
            self.assertEqual(result["status"], "verified")
            self.assertEqual(archive.inventory(target), before)
            self.assertEqual((target / "report.json").read_bytes(), data)
            self.assertFalse(run.exists())
            self.assertEqual(archive.make_plan(root), [])
            self.assertTrue((root / "manual_initials/keep.csv").is_file())
            self.assertTrue((receipt / "index.html").is_file())

    def test_collision_refused_before_any_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "frozen_g2_pos1_f5_20261015"
            old.mkdir()
            plan = archive.make_plan(root)
            Path(plan[0]["destination"]).mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                archive.apply_plan(plan, root / "receipt")
            self.assertTrue(old.is_dir())
            self.assertFalse((root / "receipt").exists())

    def test_changed_writer_and_symlinks_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "evaluate_frozen_pos3_20261015.py"
            script.write_text("old")
            plan = archive.make_plan(root)
            script.write_text("new")
            with self.assertRaises(ValueError):
                archive.apply_plan(plan, root / "receipt")
            script.unlink()
            script.symlink_to(root / "missing")
            with self.assertRaises(ValueError):
                archive.make_plan(root)


class ProbeTests(unittest.TestCase):
    def make_bundle(self, root, windows=False):
        bundle = root / ("Studio" if windows else "Studio.app")
        base = bundle / ("_internal" if windows else "Contents/Frameworks")
        algorithms = base / "algorithms/CellLumen"
        worker = bundle / ("CellGenesisWorker.exe" if windows else "Contents/MacOS/CellGenesisWorker")
        algorithms.mkdir(parents=True)
        worker.parent.mkdir(parents=True, exist_ok=True)
        worker.write_bytes(b"test worker")
        return probe.bundle_layout(bundle)

    def test_layout_and_no_external_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for windows in (False, True):
                layout = self.make_bundle(root, windows)
                self.assertTrue(layout.worker.is_file())
            layout.worker.unlink()
            outside = root / "external.exe"
            outside.write_bytes(b"external")
            layout.worker.symlink_to(outside)
            with self.assertRaises(ValueError):
                probe.bundle_layout(layout.bundle)

    def test_scope_restored_after_exception_and_same_frame_names_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = self.make_bundle(Path(tmp))
            original = sys.executable
            with patch.dict(os.environ, {"CELL_GENESIS_CPP_ROOT": "developer_root"}):
                with self.assertRaises(RuntimeError):
                    with probe.frozen_resolution(layout):
                        self.assertTrue(sys.frozen)
                        self.assertEqual(sys.executable, str(layout.worker))
                        raise RuntimeError("test cleanup")
                self.assertEqual(os.environ["CELL_GENESIS_CPP_ROOT"], "developer_root")
            self.assertEqual(sys.executable, original)
            self.assertNotEqual(probe.case_id(Path(tmp) / "pos1/t005.tif"),
                                probe.case_id(Path(tmp) / "pos2/t005.tif"))

    def test_mismatched_worker_receipts_do_not_prove_ml_applied(self):
        forward = {"status": "completed", "model_forward_calls": 1}
        self.assertFalse(probe.ml_was_applied([
            {"worker": forward, "bridge": {"status": "failed"}},
            {"worker": {}, "bridge": {"status": "applied"}},
        ]))
        self.assertTrue(probe.ml_was_applied([{"worker": forward, "bridge": {"status": "applied"}}]))

    def test_brightness_fallback_fails_when_ml_required_and_writes_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layout = self.make_bundle(root)
            preset, tiff = root / "test.yaml", root / "frame.tif"
            preset.write_text("{}")
            tiff.write_bytes(b"test image")
            binary = layout.algorithms / "native"
            binary.write_bytes(b"test backend")
            out = root / "run"

            def fake_run(*args, **kwargs):
                csv = out / "cell_lumen.csv"
                csv.write_text("x,y,z\n1,2,3\n")
                return BackendRun("test", (str(binary),), csv, 0, "done", "")

            with patch.object(probe.portable_config, "portable_binary", return_value=binary), \
                 patch.object(probe.portable_config, "materialize_config", return_value=preset), \
                 patch.object(probe, "run_backend", side_effect=fake_run):
                report = probe.run_case(layout, preset, tiff, out, seed=1, threads=1,
                                        timeout=1, require_ml=True)
            self.assertFalse(report["passed"])
            self.assertEqual(report["detections"], 1)
            self.assertIn("ML execution was required", report["error"])
            self.assertEqual(json.loads((out / "report.json").read_text())["status"], "failed")
            with self.assertRaises(FileExistsError):
                probe.run_case(layout, preset, tiff, out, seed=1, threads=1, timeout=1, require_ml=True)


if __name__ == "__main__":
    unittest.main()
