"""A successful GT save must become the exact baseline for the next save."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from unittest.mock import patch
import unittest

import test_synced_lineage_save as fixtures


class RepeatedGTSaveTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    read = staticmethod(fixtures.SyncedLineageSaveTests.read)
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)

    def assert_source_baselines_match_disk(self):
        for source, snapshot in self.editor._gallery_csv_sources.items():
            self.assertEqual(self.read(source), snapshot, source.name)

    def overwrite(self):
        e = self.editor
        e._overwrite_multi_frame_source(e._modified_gallery_cells())
        self.assert_source_baselines_match_disk()
        self.assertFalse(e._modified_gallery_cells_by_index())

    def test_single_source_three_partial_geometry_saves(self):
        source = self.write("single.csv", [self.row(1, 1), self.row(1, 2)])
        e = self.editor
        e.load_gallery_result_cells_csv(source)
        unchanged = self.read(source)[1][1]
        for value in (6, 8, 10):
            e.cells[0].z = value
            self.overwrite()
            rows = self.read(source)[1]
            self.assertEqual(float(rows[0]["displayZ"]), value)
            for field, original in unchanged.items():
                self.assertEqual(rows[1][field], original)
            self.assertEqual(rows[1]["objectCategory"], "")
            self.assertEqual(rows[1]["description"], "")

    def test_multiple_sources_three_partial_geometry_saves(self):
        one = self.write("one.csv", [self.row(1, 1, customNote="unchanged, first"),
                                    self.row(1, 2, customNote="unchanged second")])
        two = self.write("two.csv", [self.row(2, 1, otherColumn="other source")])
        e = self.editor
        e.load_gallery_result_cells_csv([one, two])
        originals = {path: self.read(path)[1] for path in (one, two)}
        for value in (6, 8, 10):
            e.cells[0].z = value
            self.overwrite()
            for path, local in ((one, 1), (two, 0)):
                saved = self.read(path)[1][local]
                for field, original in originals[path][local].items():
                    self.assertEqual(saved[field], original)

    def test_independent_frame_three_saves_and_save_new(self):
        e = self.editor
        e.volume_paths = [self.root / "SPIMA_t028.tif", self.root / "SPIMA_t070.tif"]
        one = self.write("28.csv", [self.row(28, 1), self.row(28, 2)])
        two = self.write("70.csv", [self.row(70, 1)])
        e.load_gallery_result_cells_csv([one, two])
        original_other = two.read_bytes()
        for value in (6, 8, 10):
            e.cells[0].z = value
            e.cells[0].object_category = "Unknown spheroid"
            e.cells[0].description = '漂浮光团, "unknown"\nsecond line'
            e._save_independent_gt_frame(one, 0)
            self.assert_source_baselines_match_disk()
            self.assertEqual(float(self.read(one)[1][0]["displayZ"]), value)
        target = self.root / "new28.csv"
        e.cells[0].z = 12
        e._save_independent_gt_frame(one, 0, target=target)
        e.cells[0].z = 14
        e._save_independent_gt_frame(target, 0)
        self.assert_source_baselines_match_disk()
        self.assertEqual(self.read(target)[1][0]["description"], '漂浮光团, "unknown"\nsecond line')
        self.assertEqual(two.read_bytes(), original_other)

    def test_unmatched_rows_and_extra_columns_survive_repeated_save(self):
        missing = self.row(99, 1, customNote='not displayed, "keep"\nall text')
        source = self.write("unmatched.csv", [self.row(1, 1, customNote="edited"), missing])
        e = self.editor
        e.load_gallery_result_cells_csv(source)
        for value in (6, 8, 10):
            e.cells[0].z = value
            self.overwrite()
            saved = self.read(source)[1][1]
            for field, original in missing.items():
                self.assertEqual(saved[field], original)

    def test_insert_delete_then_further_edit_uses_new_row_ids(self):
        source = self.write("structural.csv", [self.row(1, 1), self.row(1, 2)])
        e = self.editor
        e.load_gallery_result_cells_csv(source)
        first, second = e.cells
        added = replace(first, name="new_cell", source_node_id="new_cell",
                        source_csv_row=-1, source_template_csv_row=first.source_csv_row, z=6)
        e.cells[:] = [second, added]
        e._gallery_deleted_source_rows.add(first.source_csv_row)
        self.overwrite()
        self.assertEqual([row["name"] for row in self.read(source)[1]], [second.name, "new_cell"])
        for value in (8, 10):
            added.z = value
            self.overwrite()
            self.assertEqual(float(self.read(source)[1][1]["displayZ"]), value)

    def test_no_op_after_successful_save_keeps_bytes_and_baseline(self):
        source = self.write("noop.csv", [self.row(1, 1), self.row(1, 2)])
        e = self.editor
        e.load_gallery_result_cells_csv(source)
        e.cells[0].z = 6
        self.overwrite()
        before = source.read_bytes()
        with patch.object(e, "_atomic_write_csv_rows") as write:
            self.assertEqual(e._overwrite_multi_frame_source([]), (0, 0, 0, None))
        write.assert_not_called()
        self.assertEqual(source.read_bytes(), before)
        self.assert_source_baselines_match_disk()

    def test_external_change_after_own_save_still_blocks_overwrite(self):
        source = self.write("external.csv", [self.row(1, 1), self.row(1, 2)])
        e = self.editor
        e.load_gallery_result_cells_csv(source)
        e.cells[0].z = 6
        self.overwrite()
        baseline = deepcopy(e._gallery_csv_sources)
        geometry = dict(e._gallery_result_original_geometry)
        fields, rows = self.read(source)
        rows[1]["x"] = "99"
        e._atomic_write_csv_rows(source, fields, rows)
        external = source.read_bytes()
        e.cells[0].z = 8
        with self.assertRaisesRegex(ValueError, "changed outside Studio"):
            e._overwrite_multi_frame_source(e._modified_gallery_cells())
        self.assertEqual(source.read_bytes(), external)
        self.assertEqual(e._gallery_csv_sources, baseline)
        self.assertEqual(e._gallery_result_original_geometry, geometry)
        self.assertEqual(e.cells[0].z, 8)

    def test_write_failure_after_own_save_retains_baselines_and_edit(self):
        source = self.write("failure.csv", [self.row(1, 1), self.row(1, 2)])
        e = self.editor
        e.load_gallery_result_cells_csv(source)
        e.cells[0].z = 6
        self.overwrite()
        before = source.read_bytes()
        baseline = deepcopy(e._gallery_csv_sources)
        geometry = dict(e._gallery_result_original_geometry)
        e.cells[0].z = 8
        with patch.object(e, "_atomic_write_csv_rows", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                e._overwrite_multi_frame_source(e._modified_gallery_cells())
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(e._gallery_csv_sources, baseline)
        self.assertEqual(e._gallery_result_original_geometry, geometry)
        self.assertEqual(e.cells[0].z, 8)

    @staticmethod
    def recovery_fingerprints(snapshots):
        return {path: hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode("utf-8")).hexdigest()
                for path, snapshot in snapshots.items()}

    def legacy_saved_snapshot(self):
        source = self.write("legacy.csv", [self.row(1, 1), self.row(1, 2)])
        e = self.editor
        e.load_gallery_result_cells_csv(source)
        e.cells[0].z = 6
        self.overwrite()
        fields, rows = self.read(source)
        rows[1].pop("objectCategory")
        rows[1].pop("description")
        snapshots = {str(source): [fields, rows]}
        return source, snapshots, self.recovery_fingerprints(snapshots)

    def test_authenticated_legacy_sparse_recovery_matches_saved_blanks(self):
        _source, snapshots, fingerprints = self.legacy_saved_snapshot()
        e = self.editor
        self.assertNotEqual(fingerprints, e._gallery_source_fingerprints())
        self.assertFalse(e._gallery_recovery_sources_changed(fingerprints, snapshots))
        self.assertFalse(e._gallery_recovery_sources_changed(e._gallery_source_fingerprints(), snapshots))
        e.cells[0].z = 8
        payload = e._initializer_recovery_payload()
        payload["gallery_source_snapshots"] = snapshots
        payload["gallery_source_fingerprints"] = fingerprints
        with patch.object(fixtures.QtWidgets.QMessageBox, "warning"), patch.object(fixtures.QtWidgets.QMessageBox, "information"):
            e._restore_initializer_recovery(payload)
        self.assertFalse(e._gallery_source_restore_conflict)
        self.assertEqual(e.cells[0].z, 8)
        self.overwrite()

    def test_recovery_external_change_header_and_unverifiable_snapshot_conflict(self):
        source, snapshots, fingerprints = self.legacy_saved_snapshot()
        e = self.editor
        saved = deepcopy(e._gallery_csv_sources[source])
        for label in ("nonblank external value", "changed header", "bad fingerprint", "missing snapshot", "invalid fingerprints"):
            with self.subTest(label=label):
                e._gallery_csv_sources[source] = deepcopy(saved)
                compared_snapshots = deepcopy(snapshots)
                compared_fingerprints = dict(fingerprints)
                if label == "nonblank external value":
                    e._gallery_csv_sources[source][1][1]["objectCategory"] = "externally classified"
                elif label == "changed header":
                    e._gallery_csv_sources[source][0].append("externalColumn")
                elif label == "bad fingerprint":
                    compared_fingerprints[str(source)] = "unverified"
                elif label == "invalid fingerprints":
                    compared_fingerprints = [str(source)]
                else:
                    compared_snapshots.clear()
                self.assertTrue(e._gallery_recovery_sources_changed(compared_fingerprints, compared_snapshots))

    def test_recovery_extra_row_keys_and_malformed_rows_are_conflicts(self):
        source, snapshots, _fingerprints = self.legacy_saved_snapshot()
        e = self.editor
        saved = deepcopy(e._gallery_csv_sources[source])
        for label in ("extra CSV row key", "invalid rows", "invalid row", "current CSV extra values"):
            with self.subTest(label=label):
                e._gallery_csv_sources[source] = deepcopy(saved)
                invalid = deepcopy(snapshots)
                if label == "extra CSV row key":
                    invalid[str(source)][1][1]["unexpectedCSVColumn"] = "must not ignore this value"
                elif label == "invalid rows":
                    invalid[str(source)][1] = None
                elif label == "invalid row":
                    invalid[str(source)][1] = ["not a row dictionary"]
                else:
                    # DictReader uses None when a CSV row has more values than its header.
                    e._gallery_csv_sources[source][1][1][None] = ["unexpected external value"]
                self.assertTrue(e._gallery_recovery_sources_changed(self.recovery_fingerprints(invalid), invalid))


if __name__ == "__main__":
    unittest.main()
