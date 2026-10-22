from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("studio_gt_audit_test", ROOT / "scripts/audit_reference_gt.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ReferenceAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.studio = self.root / "studio"
        self.source.mkdir()
        self.studio.mkdir()

    def write(self, root, relative, contents):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
        return path

    def test_diagnostic_with_xyz_does_not_become_gt(self):
        path = self.write(self.source, "Pavac/diagnostics.csv", "cell,x,y,z,assigned_gt,assigned_distance,nearest_gt\na,1,2,3,b,1,b\n")
        item = audit.inspect_csv(path, self.source)
        self.assertEqual(item["kind"], "diagnostic")
        self.assertEqual(item["frames"], [])

    def test_file_frame_takes_precedence_over_misleading_csv_name(self):
        path = self.write(self.source, "Embryo79_GT.csv", "source_file,x,y,z_raw_slice\nman_track080.tif,1,2,3\n")
        item = audit.inspect_csv(path, self.source)
        self.assertEqual(item["kind"], "gt")
        self.assertEqual(item["frames"], [80])

    def test_unfinished_status_depends_on_relative_folder_not_source_root(self):
        path = self.write(self.source, "Dataset/Unfinished/1.csv", "file,x,y,z\nt001.tif,1,2,3\n")
        other = self.write(self.source, "Dataset/2.csv", "file,x,y,z\nt002.tif,1,2,3\n")
        self.assertTrue(audit.inspect_csv(path, self.source)["unfinished"])
        self.assertFalse(audit.inspect_csv(other, self.source)["unfinished"])

    def test_prune_archives_exact_diagnostics_and_preserves_originals(self):
        annotation = "file,x,y,z\nt001.tif,1,2,3\n"
        metric = "frame,prediction_csv,detected,matched,miss\n1,result.csv,2,1,1\n"
        for root in (self.source, self.studio):
            self.write(root, "Dataset/Unfinished/1.csv", annotation)
            self.write(root, "Dataset/reports/frame_metrics.csv", metric)
        (self.studio / "manifest.json").write_text(json.dumps({"schema": "studio_reference_gt_v1", "files": []}))
        archive = self.root / "diagnostics.zip"
        audit.prune_studio(self.source, self.studio, archive)
        self.assertEqual((self.source / "Dataset/reports/frame_metrics.csv").read_text(), metric)
        self.assertFalse((self.studio / "Dataset/reports").exists())
        self.assertEqual((self.studio / "Dataset/Unfinished/1.csv").read_text(), annotation)
        with zipfile.ZipFile(archive) as saved:
            self.assertEqual(saved.read("Dataset/reports/frame_metrics.csv"), metric.encode())
        manifest = json.loads((self.studio / "manifest.json").read_text())
        self.assertEqual(manifest["csv_files"], 1)
        self.assertEqual(manifest["unfinished_csv_files"], 1)
        result = audit.audit(self.source, self.studio)
        self.assertEqual(result["missing_gt_in_studio"], [])
        self.assertEqual(result["gt_content_differences"], [])


if __name__ == "__main__":
    unittest.main()
