from __future__ import annotations

import copy
import csv
from dataclasses import dataclass
import errno
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from celluniverse_napari_app.tracking.auto_lineage_io import load_selection, export_proposal, save_review_receipt, _publish_exclusive, _publish_reserved


class AutoLineageIOTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.volumes = [self.root / "images" / f"SPIMA_t{i:03}.tif" for i in range(1, 5)]

    def write(self, name, frames, **overrides):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for frame in frames:
            row = dict(file=f"SPIMA_t{frame:03}.tif", name=f"old_{frame}", x="1.230000", y="2.500000",
                       z="12.000000", aRadius="6.000000", bRadius="4.000000", cRadius="8.000000",
                       displayZ="3.000000", displayCRadius="2.000000", voxel_size_x="0.5",
                       voxel_size_y="0.5", voxel_size_z="2.0", theta_x="0.00", theta_y="0.00",
                       theta_z="0.00", name_tag="unknown field kept", node_id=f"old_{frame}",
                       parent_id="", lineage_root=f"old_{frame}", cell_labels='["old label"]',
                       finalized="1", notes="original source notes")
            row.update(overrides)
            rows.append(row)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def proposal(self, prepared, anchor=1):
        cells = copy.deepcopy(prepared.cells_by_frame)
        for frame, values in cells.items():
            if frame <= anchor:
                continue
            for cell in values:
                cell.name = "founder"
                cell.source_node_id = "founder"
                cell.source_parent_id = ""
                cell.lineage_root_id = "founder"
                cell.lineage_color_rgb = (1, 0, .5)
                cell.manual_lineage_linked = True
                cell.cell_labels = ("inherited label",)
        # The engine uses dataclasses; a minimal dataclass keeps report coverage
        # independent of the algorithm assignment tests.
        @dataclass
        class Event:
            frame_from: int = 1
            frame_to: int = 2
            kind: str = "continue"
            child_indices: tuple = (0,)
        return SimpleNamespace(cells_by_frame=cells, anchor_frame=anchor, events=[Event()],
                               options={"flexible_gate": 3.0}, summary={"links": 1})

    def test_mixed_multiframe_and_single_input_reuses_display_geometry(self):
        seed = self.write("seed.csv", [1, 2])
        later = self.write("later.csv", [3])
        prepared = load_selection([seed, later, seed], self.volumes, 4, (2, .5, .5))
        self.assertEqual(prepared.frames, (1, 2, 3))
        self.assertEqual(prepared.gaps, ())
        self.assertEqual(prepared.frames_by_source[seed], (1, 2))
        self.assertEqual(prepared.cells_by_frame[1][0].z, 3)
        self.assertEqual(prepared.cells_by_frame[1][0].c, 2)
        self.assertEqual(prepared.rows_by_frame[1][0].values["z"], "12.000000")
        self.assertEqual(len(prepared.source_hashes), 2)

    def test_gap_is_explicit_and_export_rejected(self):
        source = self.write("gaps.csv", [1, 3])
        prepared = load_selection([source], self.volumes, 4)
        self.assertEqual(prepared.gaps, (2,))
        with self.assertRaisesRegex(ValueError, "missing frames"):
            export_proposal(prepared, self.proposal(prepared), self.root / "candidate.csv")

    def test_overlapping_versions_even_identical_must_be_chosen(self):
        first = self.write("first.csv", [1, 2])
        second = self.write("second.csv", [2])
        with self.assertRaisesRegex(ValueError, "Overlapping CSV versions"):
            load_selection([first, second], self.volumes, 4)

    def test_unmatched_rows_never_silently_disappear(self):
        source = self.write("source.csv", [1, 99])
        with self.assertRaisesRegex(ValueError, "do not match"):
            load_selection([source], self.volumes, 4)

    def test_ambiguous_tiffs_and_file_frame_disagreement_rejected(self):
        source = self.write("source.csv", [1], frame="2")
        with self.assertRaisesRegex(ValueError, "File and frame disagree"):
            load_selection([source], self.volumes, 4)
        with self.assertRaisesRegex(ValueError, "Ambiguous TIFF match"):
            load_selection([source], [Path("left_t001.tif"), Path("right_t001.tif")], 4)

    def test_exact_selected_tiff_ignores_unused_auxiliary_crop(self):
        source = self.write("source.csv", [1, 2])
        volumes = [self.volumes[0], self.root / "images" / "SPIMA_t001_left_half.tif", self.volumes[1],
                   self.root / "images" / "SPIMA_t002_left_half.tif", self.volumes[2]]
        prepared = load_selection([source], volumes, 4)
        self.assertEqual(prepared.frames, (1, 2))
        self.assertEqual(prepared.frame_indices, {1: 0, 2: 2})
        self.assertEqual(prepared.volume_paths, tuple(volumes))

    def test_frame_only_or_two_selected_channels_remains_ambiguous(self):
        volumes = [self.volumes[0], self.root / "images" / "SPIMA_t001_left_half.tif", self.volumes[1]]
        frame_only = self.write("frame_only.csv", [1], file="", frame="1")
        with self.assertRaisesRegex(ValueError, "Ambiguous frame"):
            load_selection([frame_only], volumes, 4)
        canonical = self.write("canonical.csv", [1])
        crop = self.write("crop.csv", [1], file="SPIMA_t001_left_half.tif")
        with self.assertRaisesRegex(ValueError, "different TIFF channels or crops"):
            load_selection([canonical, crop], volumes, 4)

    def test_invalid_or_missing_shape_rejected_before_permissive_importer(self):
        for field, value in (("x", "nan"), ("aRadius", ""), ("cRadius", "0"), ("theta_x", "infinity")):
            with self.subTest(field=field, value=value):
                source = self.write("source.csv", [1], **{field: value})
                with self.assertRaises(ValueError):
                    load_selection([source], self.volumes, 4)

    def test_dataset_mixture_rejected_not_validated_by_reused_cell_names(self):
        first = self.write("Pavac/Pos1/one.csv", [1])
        second = self.write("Pavac/Pos2/two.csv", [2])
        with self.assertRaisesRegex(ValueError, "different dataset identities"):
            load_selection([first, second], self.volumes, 4)
        first = self.write("declared1.csv", [1], dataset="animal1")
        second = self.write("declared2.csv", [2], dataset="animal2")
        with self.assertRaisesRegex(ValueError, "different dataset identities"):
            load_selection([first, second], self.volumes, 4)

    def test_export_keeps_geometry_seed_unknown_fields_and_sources(self):
        source = self.write("source.csv", [1, 2])
        original = source.read_bytes()
        prepared = load_selection([source], self.volumes, 4)
        csv_path, report_path = export_proposal(prepared, self.proposal(prepared), self.root / "candidate.csv")
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for before, after in zip((r.values for f in prepared.frames for r in prepared.rows_by_frame[f]), rows):
            for field in ("x", "y", "z", "aRadius", "bRadius", "cRadius", "displayZ", "displayCRadius", "theta_x", "notes", "name_tag"):
                self.assertEqual(before[field], after[field])
        for field, value in prepared.rows_by_frame[1][0].values.items():
            self.assertEqual(rows[0][field], value)
        self.assertEqual(rows[1]["node_id"], "founder")
        self.assertEqual(rows[1]["nodeId"], "founder")
        self.assertEqual(rows[1]["parent_id"], "")
        self.assertEqual(rows[1]["autoLineageStatus"], "needs_review")
        self.assertEqual(rows[1]["cell_labels"], rows[1]["cellLabels"])
        self.assertEqual(json.loads(rows[1]["cellLabels"]), ["inherited label"])
        self.assertEqual(source.read_bytes(), original)
        report = json.loads(report_path.read_text())
        self.assertEqual(report["algorithm_output"], "proposal_not_verified_gt")
        self.assertEqual(report["reviewed_frames"], [])
        self.assertEqual(report["parameters"]["flexible_gate"], 3)
        loaded_again = load_selection([csv_path], self.volumes, 4)
        self.assertEqual(loaded_again.frames, (1, 2))
        self.assertEqual(loaded_again.cells_by_frame[2][0].source_node_id, "founder")

    def test_source_change_and_geometry_edit_block_export(self):
        source = self.write("source.csv", [1, 2])
        prepared = load_selection([source], self.volumes, 4)
        proposal = self.proposal(prepared)
        proposal.cells_by_frame[2][0].x += 1
        with self.assertRaisesRegex(ValueError, "changed original geometry"):
            export_proposal(prepared, proposal, self.root / "candidate.csv")
        source.write_bytes(source.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Source GT changed"):
            export_proposal(prepared, self.proposal(prepared), self.root / "candidate.csv")

    def test_prediction_family_colors_roundtrip_without_reviewed_flag(self):
        source = self.write("source.csv", [1, 2])
        prepared = load_selection([source], self.volumes, 4)
        proposal = self.proposal(prepared)
        cell = proposal.cells_by_frame[2][0]
        cell.manual_lineage_linked = False
        cell.lineage_color_mode = "family"
        target, _ = export_proposal(prepared, proposal, self.root / "colored.csv")
        result = load_selection([target], self.volumes, 4)
        restored = result.cells_by_frame[2][0]
        self.assertFalse(restored.manual_lineage_linked)
        self.assertEqual(restored.lineage_color_mode, "family")
        self.assertEqual(restored.lineage_color_rgb, (1., 0., 128 / 255))
        with target.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[1]["autoLineageReviewStatus"], "not_reviewed")
        self.assertEqual(rows[1]["manualLineageLinked"], "0")
        for name, value in prepared.rows_by_frame[1][0].values.items():
            self.assertEqual(rows[0][name], value)

    def test_object_labels_can_extend_prefix_only_with_explicit_evidence(self):
        seed = self.write("seed.csv", [1], cell_labels='["Abnormal Spheroid"]')
        source = self.write("source.csv", [2])
        original_bytes = source.read_bytes()
        prepared = load_selection([seed, source], self.volumes, 4)
        proposal = self.proposal(prepared, anchor=2)
        proposal.cells_by_frame[2][0].cell_labels += ("Abnormal Spheroid",)
        with self.assertRaisesRegex(ValueError, "explicit object annotation evidence"):
            export_proposal(prepared, proposal, self.root / "blocked.csv")
        change = dict(frame=2, cell_index=0, seed_frame=1, seed_node_id="old_1",
                      added_labels=["Abnormal Spheroid"], method="object continuation", margin=2.0)
        proposal.summary["object_annotations"] = {"changes": [change]}
        target, _ = export_proposal(prepared, proposal, self.root / "tagged.csv")
        with target.open(encoding="utf-8-sig", newline="") as handle:
            row = list(csv.DictReader(handle))[1]
        self.assertEqual(json.loads(row["cellLabels"]), ["old label", "Abnormal Spheroid"])
        self.assertEqual(row["autoObjectLabelStatus"], "needs_review")
        for key, value in prepared.rows_by_frame[2][0].values.items():
            if key != "cell_labels":
                self.assertEqual(row[key], value)
        self.assertEqual(source.read_bytes(), original_bytes)
        proposal.cells_by_frame[2][0].cell_labels = ("Abnormal Spheroid",)
        with self.assertRaisesRegex(ValueError, "label addition"):
            export_proposal(prepared, proposal, self.root / "removed_label.csv")

    def test_new_output_only_no_overwrite_or_orphan_receipt(self):
        source = self.write("source.csv", [1, 2])
        prepared = load_selection([source], self.volumes, 4)
        proposal = self.proposal(prepared)
        with self.assertRaisesRegex(ValueError, "source GT"):
            export_proposal(prepared, proposal, source)
        destination = self.root / "candidate.csv"
        destination.write_text("existing")
        with self.assertRaises(FileExistsError):
            export_proposal(prepared, proposal, destination)
        self.assertEqual(destination.read_text(), "existing")
        self.assertFalse(destination.with_suffix(".review.json").exists())
        destination.unlink()
        real_publish = _publish_exclusive
        def collide_on_csv(staged, target):
            if target.suffix == ".csv":
                raise FileExistsError("concurrent writer")
            return real_publish(staged, target)
        with patch("celluniverse_napari_app.tracking.auto_lineage_io._publish_exclusive", side_effect=collide_on_csv):
            with self.assertRaises(FileExistsError):
                export_proposal(prepared, proposal, destination)
        self.assertFalse(destination.exists())
        self.assertFalse(destination.with_suffix(".review.json").exists())
        self.assertEqual(list(self.root.glob(".studio_lineage_*")), [])

    def test_atomic_exclusive_fallback_handles_no_hardlinks(self):
        source = self.root / "temporary"
        source.write_bytes(b"payload")
        destination = self.root / "new"
        with patch("os.link", side_effect=OSError(errno.EOPNOTSUPP, "no hardlinks")):
            _publish_exclusive(source, destination)
        self.assertEqual(destination.read_bytes(), b"payload")
        source.write_bytes(b"must not replace")
        with patch("os.link", side_effect=OSError(errno.EOPNOTSUPP, "no hardlinks")):
            with self.assertRaises(FileExistsError):
                _publish_exclusive(source, destination)
        self.assertEqual(destination.read_bytes(), b"payload")

    def test_review_receipt_hashes_current_csv_without_reexport(self):
        source = self.write("source.csv", [1, 2])
        prepared = load_selection([source], self.volumes, 4)
        candidate, report = export_proposal(prepared, self.proposal(prepared), self.root / "candidate.csv")
        original_report = report.read_bytes()
        candidate.write_bytes(candidate.read_bytes().replace(b"name_tag", b"edited_custom_name"))
        receipt = save_review_receipt(candidate, [1, 2], [1, 2])
        import hashlib
        document = json.loads(receipt.read_text())
        self.assertEqual(document["csv_sha256"], hashlib.sha256(candidate.read_bytes()).hexdigest())
        self.assertEqual(document["review_status"], "human_checked_not_certified")
        self.assertEqual(report.read_bytes(), original_report)

    def test_portable_reservation_publishes_complete_bytes_and_refuses_existing(self):
        staged = self.root / "staged"
        staged.write_bytes(b"complete csv content")
        target = self.root / "export.csv"
        _publish_reserved(staged, target)
        self.assertEqual(target.read_bytes(), b"complete csv content")
        self.assertFalse(staged.exists())
        staged.write_bytes(b"another")
        with self.assertRaises(FileExistsError):
            _publish_reserved(staged, target)
        self.assertEqual(target.read_bytes(), b"complete csv content")

    def test_report_failure_rolls_back_only_our_unchanged_candidate(self):
        source = self.write("source.csv", [1, 2])
        prepared = load_selection([source], self.volumes, 4)
        proposal = self.proposal(prepared)
        target = self.root / "candidate.csv"
        publish = _publish_exclusive
        for foreign_edit in (False, True):
            def fail_report(staged, destination):
                if destination.suffix == ".json":
                    if foreign_edit:
                        target.write_bytes(b"another writer owns this")
                    raise OSError("sidecar failed")
                return publish(staged, destination)
            with patch("celluniverse_napari_app.tracking.auto_lineage_io._publish_exclusive", side_effect=fail_report):
                with self.assertRaisesRegex(OSError, "sidecar failed"):
                    export_proposal(prepared, proposal, target)
            self.assertEqual(target.exists(), foreign_edit)
            if foreign_edit:
                self.assertEqual(target.read_bytes(), b"another writer owns this")
                target.unlink()
            self.assertFalse(target.with_suffix(".review.json").exists())

    def test_reservation_changed_by_foreign_writer_is_not_removed(self):
        target = self.root / "candidate.csv"
        staged = self.root / "staged"
        staged.write_bytes(b"new output")
        real_read = Path.read_bytes
        def changed_read(path):
            if path == target:
                return b"somebody else's contents"
            return real_read(path)
        with patch.object(Path, "read_bytes", changed_read):
            with self.assertRaisesRegex(FileExistsError, "reservation changed"):
                _publish_reserved(staged, target)
        self.assertTrue(target.exists())
        self.assertTrue(staged.exists())


if __name__ == "__main__":
    unittest.main()
