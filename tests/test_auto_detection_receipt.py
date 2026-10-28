"""Synthetic receipt contract tests; no neural inference or real raw data."""
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import yaml
from celluniverse_napari_app.algorithms.auto_detection_receipt import (
    COMPONENTS, FINISH_FILE, START_FILE, finish_auto_detection_receipt,
    prepare_auto_detection_receipt,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def csvfile(path, count):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name", "x", "y", "z"])
        writer.writerows([[f"cell{i}", i, i + 1, i + 2] for i in range(count)])


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.out = self.root / "unique_run"
        self.out.mkdir()
        self.binary = self.root / "backend"
        self.binary.write_bytes(b"synthetic backend; not executable")
        self.raw = self.root / "raw.tif"
        self.raw.write_bytes(b"synthetic raw bytes; not an image")
        self.config = self.root / "config.yaml"
        self.runtime = self.root / "runtime" / "model" / "native_runtime.py"
        self.runtime.parent.mkdir(parents=True)
        self.runtime.write_text("# synthetic source")
        self.assets = {"runtime": self.runtime}
        for name in COMPONENTS:
            if name != "runtime":
                path = self.runtime.parent / (name + ".json")
                path.write_text("{}")
                self.assets[name] = path
        self.assets["checkpoint"].write_bytes(b"fresh clean test checkpoint")
        dump(self.assets["endpoint_marker"], dict(epoch=300, checkpoint_sha256=sha(self.assets["checkpoint"])))
        self.package = dict(schema="cell_lumen_selection_package_v1", epoch=300, production_eligible=False,
            components={key: sha(path) for key, path in self.assets.items() if key not in ("runtime", "package_manifest")},
            files={"model/native_runtime.py": sha(self.runtime)},
            domain_bindings={"checkpoint_sha256": sha(self.assets["checkpoint"])})
        dump(self.assets["package_manifest"], self.package)
        self.ctl = dict(enabled=True, eligibleProfile="PAVAC_V3_DEFAULT", responseSchema=2)
        for name, camel in COMPONENTS.items():
            self.ctl[camel + "Path"] = str(self.assets[name])
            self.ctl[camel + "Sha256"] = sha(self.assets[name])
        self.document = {"unified_density_profile_yaml": {"default_profile": "PAVAC_V3_DEFAULT"},
            "profiles": {"PAVAC_V3_DEFAULT": {"expanded_config": {"cell_lumen": {"neuralController": self.ctl}}},
                         "OTHER": {"expanded_config": {"cell_lumen": {"neuralController": {"enabled": False}}}}}}
        self.save_yaml()

    def save_yaml(self):
        self.config.write_text(yaml.safe_dump(self.document))

    def prepare(self):
        self.start = prepare_auto_detection_receipt(self.binary, self.config, self.raw, self.out)
        return self.start

    def applied(self):
        self.prepare()
        self.assertTrue(self.start["can_run"], self.start["details"])
        self.work = self.out / "neural_controller" / "run_synthetic"
        self.work.mkdir(parents=True)
        base = self.work / "baseline.csv"
        csvfile(base, 4)
        self.request = dict(schema="cell_lumen_native_request_v1", raw=str(self.raw), baseline=str(base), baseline_count="4",
            selection_fresh="true", active_profile="PAVAC_V3_DEFAULT", selected_profile="PAVAC_V3_DEFAULT", selection_reason="unique_exact_evidence_match")
        for key, path in self.assets.items():
            if key != "runtime":
                self.request[key + "_path"] = str(path)
            self.request[key + "_sha256"] = sha(path)
        dump(self.work / "native_request.json", self.request)
        frame = dict(raw=str(self.raw), raw_sha256=sha(self.raw), source_original=str(base), source_original_sha256=sha(base))
        for key, digest in (("node_csv", "node_sha256"), ("edge_csv", "edge_sha256"), ("source_candidate_csv", "source_candidate_csv_sha256")):
            path = self.work / (key + ".csv")
            path.write_bytes(b"synthetic fresh features")
            frame[key], frame[digest] = str(path), sha(path)
        self.inputs = dict(status="completed", gt_annotation_reads=0, old_manifest_input=False, frames=[frame])
        dump(self.work / "inputs/manifest.json", self.inputs)
        dump(self.work / "domain_decision.json", dict(controller_allowed=True, reason="inside_training_bounds", outside_features=[]))
        self.worker = dict(status="completed", model_forward_calls=1, fresh_features=True, gt_reads=0,
                           unexpected_read_denials=[], checkpoint_sha256=sha(self.assets["checkpoint"]),
                           python_read_paths=[str(self.raw), str(base), *(frame[k] for k in ("node_csv", "edge_csv", "source_candidate_csv")),
                                              *(str(p) for p in self.assets.values())])
        dump(self.work / "worker_report.json", self.worker)
        self.output = self.out / "current.csv"
        csvfile(self.output, 3)
        corrected = self.work / "corrected.csv"
        corrected.write_bytes(self.output.read_bytes())
        self.response = dict(schema=2, status="completed", baseline_count=4, model_checkpoint_sha256=sha(self.assets["checkpoint"]),
            output_csv=str(corrected), output_csv_sha256=sha(corrected), rows=[{"original_rows": [1, 2]}, {"original_rows": [3]}, {"original_rows": []}],
            rejected_originals=[{"original_row": 4}])
        dump(self.work / "response.json", self.response)
        dump(self.work / "bridge_status.json", dict(status="applied", baseline_count="4", final_count="3"))

    def finish(self, output="", code=0):
        return finish_auto_detection_receipt(self.start, self.output, output, code)

    def legacy_package(self):
        dump(self.assets["endpoint_marker"], dict(epoch=60, checkpoint_sha256=sha(self.assets["checkpoint"])))
        dump(self.assets["training_domain"], dict(bindings={
            key + "_sha256": sha(self.assets[key]) for key in ("checkpoint", "normalizer", "endpoint_marker")
        }))
        self.package = dict(schema="native_neural_package_actual_views_v3", production_eligible=False,
                            files={self.runtime.name: sha(self.runtime)})
        dump(self.assets["package_manifest"], self.package)
        self.ctl["responseSchema"] = 1
        for key, camel in COMPONENTS.items():
            self.ctl[camel + "Sha256"] = sha(self.assets[key])
        self.save_yaml()

    def legacy_applied(self):
        self.legacy_package()
        self.applied()
        domain = json.loads((self.work / "domain_decision.json").read_text())
        (self.work / "domain_decision.json").rename(self.work / "training_domain_decision.json")
        self.worker.pop("fresh_features")  # Legacy completed report has no such field.
        self.worker["training_domain_decision"] = domain
        dump(self.work / "worker_report.json", self.worker)
        self.response.update(schema=1, rows=[{"original_rows": [1, 2]}, {"original_rows": [3]}, {"original_rows": [4]}],
                             fresh_features=True, training_domain_decision=domain, model_forward_calls=1,
                             GT_reads=0, unexpected_read_denials=[])
        self.response.pop("rejected_originals")
        dump(self.work / "response.json", self.response)

    def test_legacy_manifest_basenames_and_schema1_applied(self):
        self.legacy_applied()
        result = self.finish()
        self.assertEqual(result["status"], "applied", result["details"])
        self.assertEqual(result["epoch"], 60)
        self.assertEqual(result["merged_original_rows"], 1)
        self.assertEqual(result["rejected_original_rows"], 0)
        self.assertIn("Legacy model", result["model_role"])

    def test_legacy_cannot_silently_drop_original_detections(self):
        self.legacy_applied()
        self.response["rows"][2]["original_rows"] = []
        dump(self.work / "response.json", self.response)
        result = self.finish()
        self.assertEqual(result["status"], "unverified")
        self.assertFalse(result["ml_used"])

    def test_legacy_abstention_checks_its_worker_and_response(self):
        self.legacy_applied()
        domain = dict(controller_allowed=False, reason="outside_training_bounds", outside_features=["density"])
        dump(self.work / "training_domain_decision.json", domain)
        self.worker.update(status="abstained", model_forward_calls=0, fresh_features=True, training_domain_decision=domain)
        dump(self.work / "worker_report.json", self.worker)
        dump(self.work / "response.json", dict(schema=1, status="abstained", model_forward_calls=0,
            reason="outside_training_bounds", training_domain_decision=domain))
        dump(self.work / "bridge_status.json", dict(status="abstained_baseline_preserved"))
        (self.work / "corrected.csv").unlink()
        self.output.write_bytes((self.work / "baseline.csv").read_bytes())
        result = self.finish()
        self.assertEqual(result["status"], "domainabstained", result["details"])
        self.worker["model_forward_calls"] = 1
        dump(self.work / "worker_report.json", self.worker)
        self.assertEqual(self.finish()["status"], "unverified")

    def test_legacy_package_rejects_parent_path_sources(self):
        self.legacy_package()
        self.package["files"] = {"../native_runtime.py": sha(self.runtime)}
        dump(self.assets["package_manifest"], self.package)
        self.ctl["packageManifestSha256"] = sha(self.assets["package_manifest"])
        self.save_yaml()
        self.assertFalse(self.prepare()["can_run"])

    def test_legacy_checkpoint_domain_binding_must_match(self):
        self.legacy_package()
        domain = json.loads(self.assets["training_domain"].read_text())
        domain["bindings"]["checkpoint_sha256"] = "0" * 64
        dump(self.assets["training_domain"], domain)
        self.ctl["trainingDomainSha256"] = sha(self.assets["training_domain"])
        self.save_yaml()
        self.assertFalse(self.prepare()["can_run"])

    def test_model_package_and_response_schema_must_agree(self):
        self.ctl["responseSchema"] = 1
        self.save_yaml()
        self.assertFalse(self.prepare()["can_run"])

    def test_verified_applied_and_explainable_changes(self):
        self.applied()
        result = self.finish()
        self.assertEqual(result["status"], "applied", result["details"])
        self.assertTrue(result["ml_used"])
        self.assertEqual([result[k] for k in ("baseline_count", "final_count", "newly_selected_groups", "merged_groups", "merged_original_rows", "rejected_original_rows")], [4, 3, 1, 1, 1, 1])
        self.assertEqual(json.loads((self.out / FINISH_FILE).read_text()), result)

    def test_valid_abstention_is_not_ml_applied(self):
        self.applied()
        for name in ("worker_report.json", "corrected.csv"):
            (self.work / name).unlink()
        self.output.write_bytes((self.work / "baseline.csv").read_bytes())
        dump(self.work / "domain_decision.json", dict(controller_allowed=False, reason="outside_training_bounds", outside_features=["density"]))
        dump(self.work / "response.json", dict(status="abstained", model_forward_calls=0, reason="outside_training_bounds"))
        dump(self.work / "bridge_status.json", dict(status="abstained_baseline_preserved"))
        result = self.finish()
        self.assertEqual(result["status"], "domainabstained", result["details"])
        self.assertFalse(result["ml_used"])
        self.assertEqual(result["outside_features"], ["density"])

    def test_enabled_config_without_receipt_is_unverified(self):
        self.prepare()
        self.output = self.out / "plain.csv"
        csvfile(self.output, 4)
        result = self.finish("C++ successful")
        self.assertEqual(result["status"], "unverified")
        self.assertFalse(result["ml_used"])

    def test_fresh_bypass_log(self):
        self.prepare()
        self.output = self.out / "plain.csv"
        csvfile(self.output, 4)
        result = self.finish("[CellLumen Neural] bypass=fresh_selection_not_eligible baseline_preserved=1")
        self.assertEqual(result["status"], "bypassed")
        self.assertFalse(result["ml_used"])

    def test_disabled_selected_profile(self):
        self.prepare()
        self.output = self.out / "plain.csv"
        csvfile(self.output, 4)
        result = self.finish("[CellLumen Standalone Runtime Profile Selector] selected=OTHER ambiguous=0 reason=unique_exact_evidence_match")
        self.assertEqual(result["status"], "disabled")

    def test_ordinary_yaml_has_no_ml(self):
        self.document = {"cell_lumen": {"output": {"ellipsoidOnly": True}}}
        self.save_yaml()
        self.assertFalse(self.prepare()["ml_requested"])
        self.output = self.out / "plain.csv"
        csvfile(self.output, 4)
        self.assertEqual(self.finish()["status"], "disabled")

    def test_missing_assets_stop_preflight(self):
        self.assets["checkpoint"].unlink()
        result = self.prepare()
        self.assertFalse(result["can_run"])
        self.assertTrue(result["ml_requested"])
        self.assertTrue(result["issues"])

    def test_requested_model_display_does_not_claim_execution(self):
        self.document["cell_lumen"] = {"neuralController": copy.deepcopy(self.ctl)}
        self.save_yaml()
        start = self.prepare()
        self.assertEqual(len(start["model_bindings"]), 1)
        self.assertEqual(set(start["model_bindings"][0]["profiles"]), {"__root__", "PAVAC_V3_DEFAULT"})
        self.assertIn("configuration only", start["details"])
        self.assertIn("epoch 300", start["details"])
        self.assertIn(sha(self.assets["checkpoint"]), start["details"])
        self.assertFalse(start["ml_used"])

    def test_existing_start_receipt_is_preserved(self):
        self.prepare()
        original = (self.out / START_FILE).read_bytes()
        retry = prepare_auto_detection_receipt(self.binary, self.config, self.raw, self.out)
        self.assertFalse(retry["can_run"])
        self.assertEqual((self.out / START_FILE).read_bytes(), original)

    def test_changed_checkpoint_cannot_be_hidden_by_yaml_alone(self):
        self.assets["checkpoint"].write_bytes(b"another checkpoint")
        self.ctl["checkpointSha256"] = sha(self.assets["checkpoint"])
        self.save_yaml()
        result = self.prepare()
        self.assertFalse(result["can_run"])
        self.assertIn("Package checkpoint binding mismatch", result["details"])

    def test_changed_package_source_stops_preflight(self):
        self.runtime.write_text("# different")
        self.assertFalse(self.prepare()["can_run"])

    def test_preexisting_evidence_rejected(self):
        (self.out / "neural_controller").mkdir()
        self.assertFalse(self.prepare()["can_run"])

    def test_old_receipt_cannot_be_reused(self):
        self.applied()
        with self.subTest("request timestamp"):
            path = self.work / "native_request.json"
            os.utime(path, ns=(1, 1))
            self.assertEqual(self.finish()["status"], "unverified")

    def test_launch_receipt_mismatch(self):
        self.applied()
        edited = copy.deepcopy(self.start)
        edited["run_id"] = "another"
        dump(self.out / START_FILE, edited)
        self.assertEqual(self.finish()["status"], "unverified")

    def test_raw_or_yaml_or_binary_change_rejected(self):
        for kind in ("raw", "config", "binary"):
            with self.subTest(kind=kind):
                if hasattr(self, "start"):
                    self.tearDownFixture()
                self.applied()
                path = getattr(self, kind)
                path.write_bytes(path.read_bytes() + b"changed")
                self.assertEqual(self.finish()["status"], "unverified")

    def tearDownFixture(self):
        self.temporary.cleanup()
        self.setUp()

    def test_stale_fresh_features_rejected(self):
        self.applied()
        self.inputs["frames"][0]["raw_sha256"] = "old_raw_hash"
        dump(self.work / "inputs/manifest.json", self.inputs)
        self.assertEqual(self.finish()["status"], "unverified")

    def test_changed_features_rejected(self):
        self.applied()
        Path(self.inputs["frames"][0]["node_csv"]).write_text("other features")
        self.assertEqual(self.finish()["status"], "unverified")

    def test_wrong_checkpoint_request_rejected(self):
        self.applied()
        self.request["checkpoint_sha256"] = "oldmodel"
        dump(self.work / "native_request.json", self.request)
        self.assertEqual(self.finish()["status"], "unverified")

    def test_wrong_executed_checkpoint_rejected(self):
        self.applied()
        self.worker["checkpoint_sha256"] = "oldmodel"
        dump(self.work / "worker_report.json", self.worker)
        self.assertEqual(self.finish()["status"], "unverified")

    def test_worker_zero_forward_rejected(self):
        self.applied()
        self.worker["model_forward_calls"] = 0
        dump(self.work / "worker_report.json", self.worker)
        self.assertEqual(self.finish()["status"], "unverified")

    def test_worker_reports_wrong_raw_or_feature_path(self):
        self.applied()
        original = list(self.worker["python_read_paths"])
        for old, new in ((str(self.raw), str(self.root / "another_frame.tif")),
                         (self.inputs["frames"][0]["node_csv"], str(self.out / "another_run/nodes.csv.gz"))):
            with self.subTest(replaced=old):
                self.worker["python_read_paths"] = [new if p == old else p for p in original]
                dump(self.work / "worker_report.json", self.worker)
                result = self.finish()
                self.assertEqual(result["status"], "unverified")
                self.assertFalse(result["ml_used"])

    def test_worker_extra_foreign_read_is_contradictory(self):
        self.applied()
        self.worker["python_read_paths"].append(str(self.root / "other_frame.tif"))
        dump(self.work / "worker_report.json", self.worker)
        result = self.finish()
        self.assertEqual(result["status"], "unverified")
        self.assertIn("outside this run", result["details"])

    def test_legacy_worker_without_read_report_is_unverified(self):
        self.applied()
        del self.worker["python_read_paths"]
        dump(self.work / "worker_report.json", self.worker)
        result = self.finish()
        self.assertEqual(result["status"], "unverified")
        self.assertIn("input use cannot be verified", result["details"])

    def test_output_csv_must_be_model_csv(self):
        self.applied()
        csvfile(self.output, 5)
        self.assertEqual(self.finish()["status"], "unverified")

    def test_output_csv_cannot_be_external(self):
        self.applied()
        self.output = self.root / "external.csv"
        csvfile(self.output, 3)
        self.assertEqual(self.finish()["status"], "unverified")

    def test_multiple_workers_rejected(self):
        self.applied()
        dump(self.out / "neural_controller/run_second/native_request.json", self.request)
        self.assertEqual(self.finish()["status"], "unverified")

    def test_duplicate_original_count_rejected(self):
        self.applied()
        self.response["rows"][1]["original_rows"] = [1]
        dump(self.work / "response.json", self.response)
        self.assertEqual(self.finish()["status"], "unverified")

    def test_native_failure_never_claims_ml(self):
        self.applied()
        dump(self.work / "bridge_status.json", dict(status="failed_baseline_preserved", reason="timeout"))
        result = self.finish()
        self.assertEqual(result["status"], "failure")
        self.assertFalse(result["ml_used"])

    def test_nonzero_exit_and_inprogress(self):
        self.applied()
        self.assertEqual(self.finish(code=1)["status"], "failure")
        self.assertEqual(self.finish(code=None)["status"], "inprogress")

    def test_json_duplicate_fields_rejected(self):
        self.applied()
        (self.work / "worker_report.json").write_text('{"status":"completed","status":"completed"}')
        self.assertEqual(self.finish()["status"], "unverified")

    def test_base_yaml_chain_is_pinned(self):
        base = self.root / "base.yaml"
        base.write_text(self.config.read_text())
        self.document = {"base_config": "base.yaml"}
        self.save_yaml()
        self.applied()
        self.assertIn(str(base.resolve()), self.start["pins"])
        base.write_text(base.read_text() + "\n# changed")
        self.assertEqual(self.finish()["status"], "unverified")


if __name__ == "__main__":
    unittest.main()
