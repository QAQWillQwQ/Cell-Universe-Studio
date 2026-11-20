from __future__ import annotations
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtWidgets
from celluniverse_napari_app.runtime import assisted_run_controller as module


class AssistedControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.controller = module.AssistedRunController()
        self.controller.session_dir = self.root
        self.controller._engine = self.root
        self.events = []
        self.controller.status_changed.connect(self.events.append)

    def tearDown(self):
        self.controller._timer.stop()
        self.controller.deleteLater()
        self.tmp.cleanup()

    def write(self, name, data):
        (self.root / name).write_text(json.dumps(data))

    def test_review_is_notified_once_and_keeps_request_binding(self):
        request = dict(request_id="r1", source_sha256="abc", frame=7, draft_csv="draft.csv")
        self.write("status.json", dict(state="needs_review", frame=7))
        self.write("request.json", request)
        with patch.object(self.controller, "_notify") as notify:
            self.controller.poll()
            self.controller.poll()
        notify.assert_called_once()
        self.assertEqual(self.controller.request["source_sha256"], "abc")

    def test_stale_review_cannot_approve_newer_request(self):
        self.controller.request = dict(request_id="old", source_sha256="old")
        self.write("status.json", dict(state="needs_review"))
        self.write("request.json", dict(request_id="new", source_sha256="new"))
        with patch.object(self.controller, "_short_command") as command:
            self.controller.resume("unused.csv")
        command.assert_not_called()
        self.assertIn("pending review changed", self.events[-1]["message"])

    def test_resume_requires_existing_saved_csv_and_explicit_review(self):
        self.controller.request = dict(request_id="r1", source_sha256="abc")
        self.write("status.json", dict(state="needs_review"))
        self.write("request.json", self.controller.request)
        with patch.object(self.controller, "_short_command") as command:
            self.controller.resume("")
        command.assert_not_called()
        self.assertEqual(self.events[-1]["state"], "needs_review")

    def test_approve_passes_paths_as_individual_arguments(self):
        self.controller.request = dict(request_id="r1", source_sha256="abc")
        self.write("status.json", dict(state="needs_review"))
        self.write("request.json", self.controller.request)
        csv = self.root / "my ' review.csv"
        csv.write_text("test")
        with patch.object(self.controller, "_short_command") as command:
            self.controller.resume(str(csv))
        self.assertEqual(command.call_args.args[0][-1], str(csv))
        self.assertIn("--source-sha256", command.call_args.args[0])

    def test_completed_session_cannot_be_restarted_as_paused(self):
        self.write("status.json", dict(state="completed"))
        with patch.object(self.controller, "_launch_worker") as launch:
            self.controller.resume()
        launch.assert_not_called()

    def test_paused_session_restarts_without_a_fabricated_correction(self):
        self.write("status.json", dict(state="paused"))
        with patch.object(self.controller, "_launch_worker") as launch:
            self.controller.resume()
        launch.assert_called_once()

    def test_missing_volume_cannot_create_a_system_disk_run(self):
        with patch.object(module.Path, "is_mount", return_value=False):
            with self.assertRaisesRegex(OSError, "not mounted"):
                module._require_external(self.root)

    def test_worker_death_never_emits_completed(self):
        self.write("status.json", dict(state="running", frame=9))
        self.controller._worker = Mock(returncode=137)
        self.controller._worker.poll.return_value = 137
        self.controller.poll()
        self.assertEqual(self.events[-1]["state"], "error")
        self.assertIn("137", self.events[-1]["message"])

    def test_cannot_switch_sessions_during_prepare_or_approval(self):
        self.controller._command = Mock()
        self.controller.load_run(self.root / "other")
        self.assertEqual(self.controller.session_dir, self.root)
        self.assertIn("current command", self.events[-1]["message"])

    def test_cannot_switch_sessions_during_live_worker(self):
        self.controller._worker = Mock()
        self.controller._worker.poll.return_value = None
        self.controller.load_run(self.root / "other")
        self.assertEqual(self.controller.session_dir, self.root)
        self.assertIn("safe pause", self.events[-1]["message"])

    def test_old_review_is_cleared_after_acceptance(self):
        self.controller.request = dict(request_id="old", source_sha256="abc")
        self.write("status.json", dict(state="running", frame=8))
        self.controller.poll()
        self.assertEqual(self.controller.request, {})


if __name__ == "__main__":
    unittest.main()
