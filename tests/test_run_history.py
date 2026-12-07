import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from PyQt5 import QtCore
from celluniverse_napari_app.runtime.run_history import RunHistory, _exclusive


def write(path, **values):
    path.write_text(json.dumps(values))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RunHistoryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.settings = QtCore.QSettings(str(self.root / "prefs.ini"), QtCore.QSettings.IniFormat)
        self.runs = self.root / "Runs"
        self.runs.mkdir()
        self.history = RunHistory(self.settings, [self.runs])
        self.gt = self.root / "Original GT.csv"
        self.gt.write_text("ground truth")

    def create(self, name="first", *, root=None, complete=True, source=None, delivery=None):
        path = (root or self.runs) / name
        path.mkdir(parents=True)
        source = source or self.gt
        cfg = dict(schema="cell_universe_assisted_v1", output_root=str(path), dataset="Pos4",
                   reviewed_csv=str(source), reviewed_csv_sha256=sha(source), input_dir=str(self.root / "TIFF"),
                   start=38, end=149, delivery_csv=str(delivery or path / "result.csv"))
        write(path / "studio_session_input.json", **cfg)
        if complete:
            (path / "accepted").mkdir()
            initial = path / "accepted" / "f0038_initial.csv"
            initial.write_text("accepted prefix")
            cfg.update(initial_accepted_csv=str(initial), initial_accepted_sha256=sha(initial))
            write(path / "session.json", schema="cell_universe_assisted_session_v1", config=cfg, run_id=name)
            write(path / "status.json", state="paused", accepted_frame=38)
            write(path / "ledger.json", accepted_csv=str(initial), accepted_frame=38, revisions=[])
            (path / "session.lock").touch()
        return path

    def record(self, path):
        return next(r for r in self.history.runs() if r.path == path)

    def test_readable_run_names_use_the_same_locks_and_deletion_boundary(self):
        from celluniverse_napari_app.runtime.run_layout import RUN_NAMES, SETUP_NAME
        old = self.create('old')
        run = self.create('new', complete=False)
        (run / 'studio_session_input.json').rename(run / SETUP_NAME)
        (run / RUN_NAMES['accepted']).mkdir()
        csv = run / RUN_NAMES['accepted'] / 'Pos4 starting cells through frame 0038.csv'
        csv.write_text('snapshot')
        write(run / RUN_NAMES['ledger.json'], accepted_csv=str(csv), accepted_frame=38, revisions=[])
        write(run / RUN_NAMES['status.json'], state='paused', accepted_frame=38)
        lock = run / RUN_NAMES['session.lock']
        lock.touch()
        record = self.record(run)
        self.assertEqual(record.accepted, 38)
        self.assertIn(csv, [f.path for f in self.history.files(record)])
        with _exclusive(lock):
            with self.assertRaisesRegex(ValueError, 'in use'):
                self.history.delete(record)
        stray = run / 'My notes.txt'
        stray.write_text('unrelated')
        with self.assertRaisesRegex(ValueError, 'unrecognized'):
            self.history.delete(record)
        stray.unlink()
        self.history.delete(record)
        self.assertFalse(run.exists())
        self.assertTrue((old / 'accepted' / 'f0038_initial.csv').exists())
        self.assertTrue(self.gt.exists())

    def test_history_discovers_old_partial_and_custom_runs_in_new_instance(self):
        partial = self.create("old", complete=False)
        recent = self.create("selected", root=self.root / "custom")
        self.history.remember(recent)
        reopened = RunHistory(self.settings, [self.runs])
        records = {r.path: r for r in reopened.runs()}
        self.assertEqual(records[partial].state, "preparation incomplete")
        self.assertEqual(records[recent].accepted, 38)
        self.assertEqual(records[recent].source, self.gt)
        files = {f.label: f.path for f in reopened.files(records[recent])}
        self.assertEqual(files["Starting CSV"], self.gt)
        self.assertEqual(files["Latest accepted CSV"], recent / "accepted" / "f0038_initial.csv")
        recent.rename(self.root / "moved")
        self.assertEqual(self.record(recent).state, "unavailable")
        self.history.delete(records[partial])
        self.assertFalse(partial.exists())

    def test_nested_historical_studio_layouts_are_discovered(self):
        historical = self.create(root=self.root / "goal_20261120/monitor_redesign")
        one_frame = self.create(root=self.root / "studio_full_pipeline_20261121")
        custom = self.create(root=self.root / "monitor_run_20261120/sessions")
        unrelated = self.create(root=self.root / "cpp_tmp/engine")
        legacy = RunHistory(self.settings, roots=[self.root])
        with mock.patch("celluniverse_napari_app.runtime.run_history.EXPERIMENTS", self.root):
            paths = {run.path for run in legacy.runs()}
        self.assertTrue({historical, one_frame, custom}.issubset(paths))
        self.assertNotIn(unrelated, paths)

    def test_kernel_lock_prevents_delete_and_stale_status_can_be_deleted(self):
        path = self.create()
        write(path / "status.json", state="running")
        with _exclusive(path / "session.lock"):
            busy = self.record(path)
            self.assertEqual(busy.state, "running")
            with self.assertRaisesRegex(ValueError, "in use"):
                self.history.delete(busy)
        stale = self.record(path)
        self.assertEqual(stale.state, "interrupted")
        with self.assertRaisesRegex(ValueError, "in use"):
            self.history.delete(stale, active=[path])
        self.history.delete(stale)
        self.assertTrue(self.gt.is_file())

    @unittest.skipUnless(os.name == "posix", "assisted worker uses POSIX flock")
    def test_preparing_manifest_cannot_be_removed(self):
        import fcntl
        path = self.create(complete=False)
        with (path / "studio_session_input.json").open() as guard:
            fcntl.flock(guard, fcntl.LOCK_SH)
            record = self.record(path)
            self.assertEqual(record.state, "preparing")
            with self.assertRaisesRegex(ValueError, "in use"):
                self.history.delete(record)
        self.assertTrue(path.exists())

    def test_references_to_another_run_keep_the_original_reviewed_input(self):
        first = self.create()
        correction = first / "editor_drafts/paused_f40/review/1~40✅Pos4.csv"
        correction.parent.mkdir(parents=True)
        correction.write_text("reviewed shape, lineage")
        write(correction.parent / "origin.json", state="editable_copy_not_accepted")
        child = self.create("continued", source=correction)
        self.assertEqual(self.record(child).start_kind, "Manual correction")
        working = correction.with_name("working_copy.csv")
        working.write_text("temporary editor values")
        files = [f.path for f in self.history.files(self.record(first))]
        self.assertLess(files.index(correction), files.index(working))
        view = first / "view_settings/123/monitor_view.ini"
        view.parent.mkdir(parents=True)
        view.write_text("[Viewer]")
        manifest = (child / "session.json").read_bytes()
        self.history.delete(self.record(first))
        self.history.remember(child)
        self.assertEqual(self.record(child).start_kind, "Manual correction")
        self.assertEqual(self.record(child).parent_run, first)
        files = {f.label: f.path for f in self.history.files(self.record(child))}
        self.assertEqual(files["Starting CSV"].read_text(), "reviewed shape, lineage")
        self.assertTrue(files["Starting CSV"].is_relative_to(child))
        self.assertEqual((child / "session.json").read_bytes(), manifest)
        self.assertFalse(first.exists())
        self.history.delete(self.record(child))
        self.assertTrue(self.gt.exists())

    def test_changed_seed_or_unprepared_dependent_is_preserved(self):
        path = self.create()
        seed = path / "accepted/f0038_initial.csv"
        child = self.create("downstream", source=seed)
        seed.write_text("modified after approval")
        with self.assertRaisesRegex(ValueError, "Cannot verify"):
            self.history.delete(self.record(path))
        (child / "session.json").unlink()
        with self.assertRaisesRegex(ValueError, "still needs"):
            self.history.delete(self.record(path))
        self.assertTrue(path.exists())

    def test_external_delivery_must_match_receipt_and_confirmation(self):
        target = self.root / "Exported.csv"
        path = self.create(delivery=target)
        target.write_text("complete data")
        digest = sha(target)
        write(path / "status.json", state="completed", accepted_frame=149,
              delivered_csv=str(target), csv_sha256=digest)
        receipt = target.with_suffix(".assisted.json")
        write(receipt, session_dir=str(path), csv_sha256=digest)
        record = self.record(path)
        external = self.history.deletion_outputs(record)
        self.assertEqual(external, (target, receipt))
        target.write_text("user edited")
        with self.assertRaisesRegex(ValueError, "delivery changed"):
            self.history.delete(record, expected_outputs=external)
        self.assertTrue(path.exists())
        self.history.delete(record, expected_outputs=())
        self.assertEqual(target.read_text(), "user edited")
        self.assertTrue(receipt.exists())
        self.assertTrue(self.gt.exists())

    def test_confirmed_owned_delivery_removed_and_unknown_data_protected(self):
        target = self.root / "Exported.csv"
        path = self.create(delivery=target)
        target.write_text("complete")
        digest = sha(target)
        write(path / "status.json", state="completed", delivered_csv=str(target), csv_sha256=digest)
        receipt = target.with_suffix(".assisted.json")
        write(receipt, session_dir=str(path), csv_sha256=digest)
        unrelated = path / "My notes.txt"
        unrelated.write_text("keep")
        record = self.record(path)
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            self.history.delete(record)
        self.assertTrue(target.exists())
        unrelated.rename(self.root / "My notes.txt")
        (path / "engine").symlink_to(self.gt.parent, target_is_directory=True)
        self.history.delete(record, expected_outputs=(target, receipt))
        self.assertFalse(target.exists())
        self.assertFalse(receipt.exists())
        self.assertTrue(self.gt.exists())
        self.assertTrue((self.root / "My notes.txt").exists())
