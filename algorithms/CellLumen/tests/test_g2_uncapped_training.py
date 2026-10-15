"""Exercise the real full-pool training CLI, its data bindings and restart state.

The fixtures are intentionally tiny but include uneven instance bags, background,
Unknown candidates, positive and negative relation classes, and an uncovered GT.
They use the real numeric storage, frozen feature schema and both model variants.
No microscopy dataset, production checkpoint, or stable release is modified.
"""
from copy import deepcopy
import csv
import errno
import gzip
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
from g2_numeric_feature_store import write_feature_store
from train_g2_recall_model import DEFAULT_RUNTIME, feature_names, sha
from train_g2_uncapped_model import numeric_frame

DRIVER = SCRIPTS / "train_g2_uncapped_model.py"
VARIANTS = ("g2", "proposal_context_ablation_v1")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def relation_targets(owner, endpoints):
    """Build supervision independently with explicit lists of identity pairs."""
    labels = np.full(len(endpoints), -1, np.int8)
    weights = np.zeros(len(endpoints), np.float32)
    groups = {0: {}, 1: {}}
    for edge, (left, right) in enumerate(endpoints):
        a, b = int(owner[left]), int(owner[right])
        if min(a, b) <= 0:
            continue
        value = int(a == b)
        labels[edge] = value
        groups[value].setdefault(tuple(sorted((a, b))), []).append(edge)
    classes = sum(bool(pairs) for pairs in groups.values())
    for pairs in groups.values():
        for rows in pairs.values():
            weights[rows] = 1. / (classes * len(pairs) * len(rows))
    return labels, weights


class UncappedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="g2_driver_test_")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name).resolve()
        self.names = feature_names(DEFAULT_RUNTIME)
        self.keys = ["pos0_f001", "pos1_f005"]
        self.normalizer = dict(training_keys=self.keys, statistics={})
        for field, names in (("node_features", self.names["node"]),
                             ("frame_features", self.names["frame"]),
                             ("edge_features", self.names["edge"])):
            # Nonidentity statistics exercise the same normalization after restart.
            self.normalizer["statistics"][field] = dict(
                mean=np.linspace(-.2, .3, len(names)).tolist(),
                scale=np.linspace(.6, 1.8, len(names)).tolist())
        self.normalizer_path = self.directory / "normalizer.json"
        write_json(self.normalizer_path, self.normalizer)
        self.reference = dict(splits=dict(train=self.keys,
                                         validation=["pos2_f002"], test=["pos3_f003"]),
                              normalizer_sha256=sha(self.normalizer_path),
                              feature_names=self.names)
        self.reference_path = self.directory / "reference.json"
        write_json(self.reference_path, self.reference)
        entries, targets = [], []
        self.arrays = {}
        for index, key in enumerate(self.keys):
            entry, target = self.make_frame(key, index)
            entries.append(entry)
            targets.append(target)
        self.inputs = dict(status="completed", feature_names=self.names, frames=entries)
        self.targets = dict(status="completed", frames=targets)
        self.inputs_path = self.directory / "inputs.json"
        self.targets_path = self.directory / "targets.json"
        self.seal_manifests()

    def make_frame(self, key, index):
        folder = self.directory / key
        folder.mkdir()
        rng = np.random.default_rng(193 + index)
        owner = np.array(([1, 1, 1, 2, 0, -1, 3],
                          [1, 1, 2, 2, 2, 3, 0, 0, -1])[index], np.int32)
        count = len(owner)
        ids = np.arange(count, dtype=np.int64) * 13 + 31 + index
        endpoints = np.array(list(itertools.combinations(range(count), 2)), np.int64)
        features = rng.normal(0, .7, (len(endpoints), 156)).astype(np.float32)
        node_path = folder / "nodes.npy"
        endpoint_path = folder / "endpoints.npy"
        np.save(node_path, rng.normal(0, .7, (count, 27)).astype(np.float32))
        np.save(endpoint_path, endpoints)
        metadata = folder / "nodes.csv.gz"
        with gzip.open(metadata, "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["candidate_id", "x", "y", "z", "is_original", "original_row_1based"])
            for row, candidate_id in enumerate(ids):
                writer.writerow([candidate_id, row, row / 2., row / 4., row % 2, row + 1])
        store_path, store = write_feature_store(features, folder / "edges", self.names["edge"],
                                                chunk_rows=4)
        entry = dict(key=key, storage_format="g2_lossless_numeric_graph_v1",
                     node_csv=str(metadata), node_sha256=sha(metadata),
                     node_features_npy=str(node_path), node_features_sha256=sha(node_path),
                     edge_endpoints_npy=str(endpoint_path), edge_endpoints_sha256=sha(endpoint_path),
                     edge_store=str(store_path), edge_sha256=sha(store_path),
                     edge_array_sha256=store["array_sha256"], candidates=count, edges=len(endpoints),
                     node_feature_names=self.names["node"], edge_feature_names=self.names["edge"],
                     frame_features=rng.normal(0, .5, 19).tolist())
        labels, weights = relation_targets(owner, endpoints)
        # GT 4 has no candidate. Its empty bag must not change loss weighting.
        bags = [np.flatnonzero(owner == i) for i in range(1, 5)]
        arrays = dict(candidate_ids=ids, endpoints=endpoints, node_gt_owner=owner,
                      gt_centers_raw=np.arange(12, dtype=np.float32).reshape(4, 3),
                      bag_indices=np.concatenate(bags),
                      bag_offsets=np.concatenate([[0], np.cumsum([len(b) for b in bags])]),
                      edge_target=labels, relation_weight=weights)
        self.arrays[key] = arrays
        path = folder / "targets.npz"
        np.savez(path, **arrays)
        binding_keys = ("node_sha256", "node_features_sha256", "edge_endpoints_sha256",
                        "edge_sha256", "edge_array_sha256", "candidates", "edges")
        return entry, dict(key=key, targets_npz=str(path), targets_npz_sha256=sha(path),
                           feature_binding={field: entry[field] for field in binding_keys})

    def seal_manifests(self):
        write_json(self.inputs_path, self.inputs)
        self.targets["input_manifest_sha256"] = sha(self.inputs_path)
        write_json(self.targets_path, self.targets)

    def command(self, out, variant="g2", *, primary=False, resume=False):
        command = [sys.executable, str(DRIVER), "--inputs", str(self.inputs_path),
                   "--targets", str(self.targets_path), "--normalizer", str(self.normalizer_path),
                   "--reference-protocol", str(self.reference_path), "--out", str(out),
                   "--runtime-root", str(DEFAULT_RUNTIME), "--model-variant", variant,
                   "--run-kind", "primary" if primary else "benchmark",
                   "--epochs", "100" if primary else "2", "--node-chunk-rows", "3",
                   "--edge-chunk-rows", "3"]
        if resume:
            command.append("--resume")
        return command

    def cli(self, out, variant="g2", *, primary=False, resume=False, error=None):
        result = subprocess.run(self.command(out, variant, primary=primary, resume=resume),
                                capture_output=True, text=True, timeout=60)
        details = result.stdout + "\n" + result.stderr
        if error is None:
            self.assertEqual(result.returncode, 0, details)
        else:
            self.assertNotEqual(result.returncode, 0, details)
            self.assertIn(error, details)
        return result

    def test_cli_rejects_partial_primary(self):
        self.inputs["frames"].pop()
        self.targets["frames"].pop()
        self.seal_manifests()
        out = self.directory / "partial"
        self.cli(out, primary=True, error="Primary run must use every reference training frame")
        self.assertFalse(out.exists())

    def test_cli_rejects_heldout_even_in_benchmark(self):
        self.inputs["frames"][1]["key"] = "pos2_f002"
        self.targets["frames"][1]["key"] = "pos2_f002"
        self.seal_manifests()
        out = self.directory / "heldout"
        self.cli(out, error="Non-training position in input cache")
        self.assertFalse(out.exists())

    def test_cli_rejects_duplicate_frame(self):
        self.inputs["frames"].append(deepcopy(self.inputs["frames"][0]))
        self.seal_manifests()
        self.cli(self.directory / "duplicate", error="Duplicate frame keys")

    def test_cli_rejects_different_normalizer(self):
        self.normalizer["statistics"]["node_features"]["scale"][0] *= 2
        write_json(self.normalizer_path, self.normalizer)
        self.cli(self.directory / "normalizer_changed", error="exact reference training-only normalizer")

    def test_targets_bind_every_graph_identifier(self):
        entry, target = self.inputs["frames"][0], self.targets["frames"][0]
        valid = numeric_frame(entry, target, self.normalizer, self.names)
        self.assertEqual(valid["nodes"].shape[0], entry["candidates"])
        self.assertEqual(sum(len(rows) for _, _, rows in valid["chunks"]()), entry["edges"])
        for key in target["feature_binding"]:
            with self.subTest(field=key):
                changed = deepcopy(target)
                previous = changed["feature_binding"][key]
                changed["feature_binding"][key] = previous + 1 if isinstance(previous, int) else "0" * 64
                with self.assertRaisesRegex(ValueError, "Targets belong to another graph"):
                    numeric_frame(entry, changed, self.normalizer, self.names)

    def test_target_array_semantics_are_checked_after_valid_hash(self):
        entry, target = self.inputs["frames"][0], self.targets["frames"][0]
        for change, expected in (
            ("candidate_ids", "Candidate identity ordering differs"),
            ("endpoints", "Target endpoint ordering differs"),
            ("owner_range", "Invalid target dimensions"),
            ("owner_type", "Invalid target dimensions"),
            ("relation_label", "Relations violate confirmed identity policy"),
            ("relation_weight", "Relation balancing differs from frozen objective"),
        ):
            with self.subTest(change=change):
                arrays = {key: value.copy() for key, value in self.arrays[self.keys[0]].items()}
                if change in ("candidate_ids", "endpoints"):
                    arrays[change] = arrays[change][::-1].copy()
                elif change == "owner_range":
                    arrays["node_gt_owner"][0] = len(arrays["gt_centers_raw"]) + 1
                elif change == "owner_type":
                    arrays["node_gt_owner"] = arrays["node_gt_owner"].astype(np.int64)
                elif change == "relation_label":
                    arrays["edge_target"][0] = 1 - arrays["edge_target"][0]
                else:
                    arrays["relation_weight"] *= .5
                path = self.directory / (change + ".npz")
                np.savez(path, **arrays)
                changed = dict(target, targets_npz=str(path), targets_npz_sha256=sha(path))
                with self.assertRaisesRegex(ValueError, expected):
                    numeric_frame(entry, changed, self.normalizer, self.names)

    def test_cli_detects_corrupt_feature_chunk_before_optimizer_step(self):
        # Whichever frame is shuffled first, its first chunk must fail integrity.
        for entry in self.inputs["frames"]:
            store_path = Path(entry["edge_store"])
            chunk = store_path.parent / read_json(store_path)["chunks"][0]["file"]
            encoded = bytearray(chunk.read_bytes())
            encoded[0] ^= 1
            chunk.write_bytes(encoded)
        out = self.directory / "corrupt"
        self.cli(out, error="Encoded feature chunk changed")
        saved = self.checkpoint(out)
        self.assertEqual(saved["next_frame_index"], 0)
        self.assertEqual(saved["optimizer_state_dict"]["state"], {})

    def checkpoint(self, out):
        return torch.load(out / "latest.pt", map_location="cpu", weights_only=True)

    def assert_nested_equal(self, left, right, path="state"):
        if isinstance(left, torch.Tensor):
            self.assertEqual(left.dtype, right.dtype, path)
            self.assertEqual(left.shape, right.shape, path)
            self.assertTrue(torch.equal(left, right), path)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys(), path)
            for key in left:
                self.assert_nested_equal(left[key], right[key], path + "." + str(key))
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right), path)
            for index, (a, b) in enumerate(zip(left, right)):
                self.assert_nested_equal(a, b, path + "." + str(index))
        else:
            self.assertEqual(left, right, path)

    def assert_training_state_equal(self, left, right):
        for key in ("state_dict", "optimizer_state_dict", "torch_rng_state", "next_epoch",
                    "next_frame_index", "permutation", "epoch_losses"):
            self.assert_nested_equal(left[key], right[key], key)
        # Wall time is intentionally excluded, every scientific loss is exact.
        self.assertEqual([(h["epoch"], h["mean_loss"]) for h in left["history"]],
                         [(h["epoch"], h["mean_loss"]) for h in right["history"]])

    def interrupted_after_one_frame(self, out, variant):
        """Deterministic real process interruption while an edge read is blocked.

        A FIFO supplies the exact declared bytes after the stop signal. It changes
        neither driver code nor the input hash: it only controls when bytes arrive.
        The process must finish that frame and stop before stepping the next one.
        """
        paths = {}
        for entry in self.inputs["frames"]:
            store_path = Path(entry["edge_store"])
            first = store_path.parent / read_json(store_path)["chunks"][0]["file"]
            encoded = first.read_bytes()
            first.unlink()
            os.mkfifo(first)
            paths[entry["key"]] = (first, encoded)
        process = subprocess.Popen(self.command(out, variant), stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 45
            while True:
                if process.poll() is not None:
                    stdout, stderr = process.communicate()
                    self.fail("Driver exited before reaching frame: " + stdout + stderr)
                status_path = out / "status.json"
                status = read_json(status_path) if status_path.exists() else {}
                if status.get("status") == "training_frame":
                    break
                self.assertLess(time.monotonic(), deadline, "Driver did not reach feature read")
                time.sleep(.005)
            (out / "STOP_REQUESTED").touch()
            process.send_signal(signal.SIGTERM)
            first, encoded = paths[status["last_frame"]]
            while True:
                try:
                    descriptor = os.open(first, os.O_WRONLY | os.O_NONBLOCK)
                    break
                except OSError as exc:
                    if exc.errno != errno.ENXIO:
                        raise
                    self.assertLess(time.monotonic(), deadline, "Driver did not open FIFO")
                    time.sleep(.005)
            try:
                self.assertEqual(os.write(descriptor, encoded), len(encoded))
            finally:
                os.close(descriptor)
            stdout, stderr = process.communicate(timeout=45)
            self.assertEqual(process.returncode, 0, stdout + stderr)
            self.assertIn("Stop requested; finish and save the current frame.", stdout)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=10)
            for first, encoded in paths.values():
                first.unlink()
                first.write_bytes(encoded)
        self.assertEqual(read_json(out / "status.json")["status"], "stopped_at_saved_frame")
        state = self.checkpoint(out)
        self.assertEqual(state["next_epoch"], 1)
        self.assertEqual(state["next_frame_index"], 1)
        self.assertEqual(sorted(state["permutation"]), [0, 1])
        self.assertEqual(len(state["epoch_losses"]), 1)
        self.assertTrue(state["optimizer_state_dict"]["state"])
        for slot in state["optimizer_state_dict"]["state"].values():
            self.assertEqual(slot["step"].item(), 1)
        (out / "STOP_REQUESTED").unlink()

    def check_restart(self, variant):
        uninterrupted = self.directory / "continuous"
        restarted = self.directory / "restarted"
        self.cli(uninterrupted, variant)
        expected = self.checkpoint(uninterrupted)
        self.assertEqual(expected["next_epoch"], 3)
        self.assertEqual(expected["next_frame_index"], 0)
        self.interrupted_after_one_frame(restarted, variant)
        self.cli(restarted, variant, resume=True)
        actual = self.checkpoint(restarted)
        self.assert_training_state_equal(expected, actual)
        for slot in actual["optimizer_state_dict"]["state"].values():
            self.assertEqual(slot["step"].item(), 4)
        for epoch in (1, 2):
            before = read_json(uninterrupted / f"epoch_{epoch:03}_frames.json")
            after = read_json(restarted / f"epoch_{epoch:03}_frames.json")
            self.assertEqual([{k: v for k, v in row.items() if k != "seconds"} for row in before],
                             [{k: v for k, v in row.items() if k != "seconds"} for row in after])
        completion = read_json(restarted / "completion.json")
        self.assertEqual(completion["denied_reads"], [])
        self.assertFalse(completion["production_eligible"])
        self.assertEqual(completion["heldout_data_reads"], 0)
        read_paths = set(completion["declared_data_reads"])
        for entry in self.inputs["frames"]:
            store_path = Path(entry["edge_store"])
            for chunk in read_json(store_path)["chunks"]:
                self.assertIn(str(store_path.parent / chunk["file"]), read_paths)
        # Simulate a crash after advancing latest.pt, before retaining endpoint.
        # Recovery must recreate the snapshot, without consuming RNG or a step.
        snapshot = restarted / "epoch_002.pt"
        snapshot.unlink()
        (restarted / "completion.json").unlink()
        self.cli(restarted, variant, resume=True)
        self.assertTrue(snapshot.exists())
        self.assert_training_state_equal(actual, self.checkpoint(restarted))
        self.assert_training_state_equal(actual, torch.load(snapshot, weights_only=True))
        repaired = read_json(restarted / "completion.json")
        self.assertEqual(repaired["checkpoint_sha256"], sha(snapshot))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO needed for deterministic interrupt")
    def test_g2_cli_interrupt_resume_and_boundary_repair(self):
        self.check_restart("g2")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO needed for deterministic interrupt")
    def test_ablation_cli_interrupt_resume_and_boundary_repair(self):
        self.check_restart("proposal_context_ablation_v1")


if __name__ == "__main__":
    unittest.main()
