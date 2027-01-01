from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from threading import Event
from unittest.mock import patch, Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtCore, QtTest, QtWidgets
from celluniverse_napari_app.runtime import assisted_run_controller as module


class AssistedControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.controller = module.AssistedRunController()
        self.controller.settings = QtCore.QSettings(str(self.root / "settings.ini"), QtCore.QSettings.IniFormat)
        self.controller.session_dir = self.root
        self.controller._engine = self.root
        self.events = []
        self.controller.status_changed.connect(self.events.append)
        self.notify_patch = patch.object(self.controller, '_notify')
        self.notify_patch.start()

    def tearDown(self):
        self.controller._timer.stop()
        self.controller.deleteLater()
        self.notify_patch.stop()
        self.tmp.cleanup()

    def poll(self):
        self.controller.poll()
        clock = QtCore.QElapsedTimer()
        clock.start()
        while self.controller._poll_task is not None and clock.elapsed() < 3000:
            QtTest.QTest.qWait(2)
        self.assertIsNone(self.controller._poll_task)

    def write(self, name, data):
        (self.root / name).write_text(json.dumps(data))

    def wait_until(self, condition):
        clock = QtCore.QElapsedTimer()
        clock.start()
        while not condition() and clock.elapsed() < 3000:
            QtTest.QTest.qWait(5)
        self.assertTrue(condition())

    def test_invalid_selected_yaml_identifies_problem_before_creating_run(self):
        from celluniverse_napari_app.runtime.full_pipeline_engine import bundled_engine_root

        root = bundled_engine_root()
        output = self.root / 'new session'
        config = dict(start=1, end=2, dataset='Sample', input_dir=str(self.root), output_root=str(output))
        import yaml
        valid = yaml.safe_load((root / module.ENGINE_PROFILE).read_text())
        for doc, error in (('bad: [', 'Cannot read Algorithm YAML'),
                           ('schema: segmentation', 'portable full workflow'),
                           (yaml.safe_dump(dict(valid, final_profile='celluniverse://config/missing.yaml')), 'final_profile')):
            path = self.root / 'selected.yaml'
            path.write_text(doc)
            with self.subTest(error=error), patch.object(self.controller, '_short_command') as prepare:
                self.controller.start(dict(config, engine_yaml=str(path)))
                self.assertEqual(self.events[-1]['state'], 'error')
                self.assertIn(error, self.events[-1]['message'])
                self.assertFalse(output.exists())
                prepare.assert_not_called()

    def test_manual_run_checks_seed_and_range_before_starting_worker(self):
        import numpy as np
        import tifffile
        from celluniverse_napari_app.runtime.full_pipeline_engine import bundled_engine_root

        root = bundled_engine_root()
        images = self.root / 'Pos4'
        images.mkdir()
        for frame in (1, 2):
            tifffile.imwrite(images / f't{frame:03d}.tif', np.zeros((2, 3, 4), np.uint8), photometric='minisblack')
        seed = self.root / 'start.csv'
        seed.write_text('file,name,x,y,z,aRadius,bRadius,cRadius,datasetName,datasetTiffFolder,'
                        'voxel_size_x,voxel_size_y,voxel_size_z,voxelCalibrationSource\n'
                        f't001.tif,A,5,5,5,2,2,2,Pos4,{images},0.3,0.3,0.6,manual\n')
        config = dict(mode='automatic', start=1, end=2, dataset='Pos4', reviewed_csv=str(seed),
                      input_dir=str(images), output_root=str(self.root / 'manual'), engine_yaml=str(root / module.ENGINE_PROFILE))
        from hashlib import sha256
        for change, message in (({'dataset':'Pos3'}, 'declares dataset'), ({'end':3}, 'missing'),
                                ({'start':2}, 'no records'), ({}, None)):
            with self.subTest(change=change), patch.object(QtCore.QProcess, 'start') as prepare:
                self.controller.start(dict(config, **change))
                timer = QtCore.QElapsedTimer()
                timer.start()
                while self.controller._command and not prepare.called and timer.elapsed() < 10000:
                    QtTest.QTest.qWait(5)
                if message:
                    self.assertIn(message, self.events[-1]['message'])
                    prepare.assert_not_called()
                    self.assertFalse(self.controller.is_busy())
                else:
                    prepare.assert_called_once()
                    config_path = self.controller.session_dir / module.SETUP_NAME
                    checked = json.loads(config_path.read_text())
                    self.assertEqual(checked['reviewed_csv_sha256'], sha256(seed.read_bytes()).hexdigest())
                    self.assertEqual(checked['voxel_calibration_source'], 'manual')
                    self.assertEqual(checked['voxel_spacing_xyz'], [0.3, 0.3, 0.6])

    def test_run_shortens_damaged_last_tiff_before_launch_without_another_drop(self):
        import numpy as np
        import tifffile
        from celluniverse_napari_app.diagnostics.assisted_monitor_panel import AssistedRunPanel
        from celluniverse_napari_app.runtime.full_pipeline_engine import bundled_engine_root

        images = self.root / 'Pos3'
        images.mkdir()
        tifffile.imwrite(images / 't141.tif', np.zeros((2, 3, 4), np.uint8), photometric='minisblack')
        tifffile.imwrite(images / 't142.tif', np.zeros((2, 3, 4), np.uint8), photometric='minisblack')
        tifffile.imwrite(images / 't143.tif', np.zeros((3, 4), np.uint8))
        panel = AssistedRunPanel()
        self.addCleanup(panel.deleteLater)
        self.controller.session_configured.connect(panel.show_run_config)
        self.controller.status_changed.connect(panel.set_status)
        logs = []
        self.controller.log_line.connect(logs.append)
        submitted = dict(start=141, end=143, input_dir=str(images), dataset='Pos3',
                         output_root=str(self.root / 'session'), manual_voxel_ratio='1:1:4',
                         engine_yaml=str(bundled_engine_root() / module.ENGINE_PROFILE))
        at_launch = []
        def capture_launch(*args):
            saved = json.loads((self.controller.session_dir / module.SETUP_NAME).read_text())
            at_launch.append((panel.end_frame.value(), panel.progress.maximum(), saved, list(logs)))
        with patch.object(QtCore.QProcess, 'start', side_effect=capture_launch) as launch:
            self.controller.start(submitted)
            clock = QtCore.QElapsedTimer()
            clock.start()
            while self.controller._command and not launch.called and clock.elapsed() < 5000:
                QtTest.QTest.qWait(5)
            launch.assert_called_once()
        end, total, manifest, messages = at_launch[0]
        self.assertEqual((end, total, manifest['end'], manifest['requested_end']), (142, 2, 142, 143))
        self.assertIn('t143.tif', manifest['input_notice'])
        self.assertIn(manifest['input_notice'], messages)

    def test_failed_preparation_can_retry_without_overwriting_evidence(self):
        original = self.root / 'failed'
        (original / 'engine').mkdir(parents=True)
        evidence = original / 'studio_session_input.json'
        evidence.write_text('old dataset evidence')
        inputs = dict(output_root=str(original), start=1, end=80,
                      input_dir='Pos2', engine_yaml='engine.yaml')
        with patch.object(module, 'discover_engine_root', return_value=self.root), \
             patch.object(module, '_require_external'), \
             patch.object(self.controller, '_select_python'), \
             patch.object(self.controller, '_short_command') as command:
            self.controller.start(inputs)
            first = self.controller.session_dir
            self.assertEqual(self.events[-1]['state'], 'preparing')
            self.assertNotEqual(first, original)
            config = json.loads((first / 'studio_session_input.json').read_text())
            self.assertEqual(config['output_root'], str(first))
            self.assertEqual(config['delivery_csv'], str(first / 'result.csv'))
            self.assertEqual(config['input_dir'], 'Pos2')
            self.assertEqual(config['mode'], 'automatic')
            self.assertEqual(command.call_args.args[0][2], str(first / 'studio_session_input.json'))
            self.controller.start(inputs)
            self.assertNotEqual(self.controller.session_dir, first)
        self.assertEqual(evidence.read_text(), 'old dataset evidence')
        self.assertTrue((original / 'engine').is_dir())

    def test_review_is_notified_once_and_keeps_request_binding(self):
        request = dict(request_id="r1", source_sha256="abc", frame=7, draft_csv="draft.csv")
        self.write("status.json", dict(state="needs_review", frame=7))
        self.write("request.json", request)
        with patch.object(self.controller, "_notify") as notify:
            self.poll()
            self.poll()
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
        self.write("session.json", dict(studio_supervised_frames=True))
        self.write("status.json", dict(state="paused"))
        with patch.object(self.controller, "_launch_worker") as launch:
            self.controller.resume()
        launch.assert_called_once()

    def test_pause_cancels_remaining_tiff_checks_and_never_starts_preparation(self):
        from celluniverse_napari_app.runtime import assisted_csv_start as inputs
        began, release = Event(), Event()
        def check_stack(path):
            began.set()
            release.wait(2)
        controller = self.controller
        controller._publish(dict(state='preparing'))
        config = dict(input_dir=str(self.root), start=91, end=142)
        frames = {frame: self.root / str(frame) for frame in range(91, 143)}
        check = module._RunInputCheck(config, self.root / 'manifest.json')
        with patch('celluniverse_napari_app.runtime.tiff_sequence_inputs.discover_frames', return_value=frames), \
             patch.object(inputs, '_check_stack', side_effect=check_stack) as scan, \
             patch.object(QtCore.QProcess, 'start') as launch:
            try:
                controller._short_command(['prepare'], controller._prepared, check_inputs=check)
                self.assertTrue(began.wait(2))
                controller.pause()
                self.assertEqual(controller.status['state'], 'pause_requested')
            finally:
                release.set()
            self.wait_until(lambda: not controller.is_busy())
            launch.assert_not_called()
            scan.assert_called_once_with(frames[91])
        self.assertEqual(controller.status['stage'], 'preparation_stopped')
        self.assertFalse((self.root / 'manifest.json').exists())

    def test_pause_during_hashing_waits_for_prepare_process_to_exit(self):
        from celluniverse_napari_app.runtime import assisted_csv_start as inputs
        script = self.root / module.ENGINE_SCRIPT
        script.parent.mkdir()
        script.write_text("from pathlib import Path\nimport time\nPath('started').touch()\ntime.sleep(10)\n")
        controller = self.controller
        controller._python = sys.executable
        controller._publish(dict(state='preparing'))
        check = module._RunInputCheck({}, self.root / 'manifest.json')
        success = Mock()
        with patch.object(inputs, 'check_run_inputs', return_value={}):
            controller._short_command(['prepare'], success, check_inputs=check)
            self.wait_until(lambda: (self.root / 'started').exists())
            pid = controller._command.processId()
            self.assertGreater(pid, 0)
            controller.pause()
            self.wait_until(lambda: not controller.is_busy())
        self.assertEqual(controller.status['stage'], 'preparation_stopped')
        self.assertTrue((self.root / 'manifest.json').is_file())
        success.assert_not_called()
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_pause_during_setup_reaches_worker_before_first_frame(self):
        controller = self.controller
        controller._publish(dict(state='preparing', start=55, end=149))
        controller.pause()
        marker = self.root / 'pause_requested.json'
        self.assertFalse(marker.exists())
        self.assertEqual(controller.status['state'], 'pause_requested')
        launches = []
        worker = Mock()
        worker.poll.return_value = None
        def launch(*args, **kwargs):
            launches.append(json.loads(marker.read_text()))
            return worker
        with patch.object(module.subprocess, 'Popen', side_effect=launch):
            controller._prepared()
            clock = QtCore.QElapsedTimer()
            clock.start()
            while not launches and clock.elapsed() < 3000:
                QtTest.QTest.qWait(2)
            self.assertEqual(len(launches), 1)
            self.assertIn('requested_unix', launches[0])
            self.assertEqual(controller.status['state'], 'pause_requested')
            self.write('status.json', dict(state='paused', accepted_frame=55))
            self.poll()
            self.assertEqual(controller.status['state'], 'pause_requested')
            worker.poll.return_value = 0
            self.poll()
            self.assertEqual(controller.status['state'], 'paused')
            self.assertFalse(controller.is_busy())
            self.assertFalse(controller._timer.isActive())

    def test_final_pause_waits_for_preview_then_stops_polling(self):
        preview = self.root / 'accepted91.csv'
        self.write('status.json', dict(state='paused', accepted_frame=91, accepted_csv=str(preview)))
        self.controller._timer.start()
        self.poll()
        self.assertTrue(self.controller._timer.isActive())
        self.assertEqual(self.events[-1]['checked_preview'], (str(preview), None))
        count = len(self.events)
        self.poll()
        self.assertEqual(len(self.events), count)
        preview.write_text('frame,name\n91,C1\n')
        self.poll()
        self.assertFalse(self.controller._timer.isActive())
        self.assertIsNotNone(self.events[-1]['checked_preview'][1])

    def test_external_session_waits_for_unlock_then_skips_unchanged_paused_data(self):
        from celluniverse_napari_app.runtime.run_history import _exclusive
        controller = self.controller
        controller._attached = True
        controller._timer.start()
        lock = self.root / 'session.lock'
        lock.touch()
        self.write('status.json', dict(state='paused', accepted_frame=91))
        with _exclusive(lock):
            self.poll()
            self.assertEqual(controller.status['state'], 'running')
            self.assertTrue(controller.is_busy())
            controller.pause()
            self.wait_until(lambda: controller._pause_task is None and controller._poll_task is None)
            self.assertEqual(controller.status['state'], 'pause_requested')
            self.assertFalse(any(event['state'] == 'paused' for event in self.events))
        self.poll()
        self.assertEqual(controller.status['state'], 'paused')
        self.assertFalse(controller.is_busy())
        self.assertTrue(controller._timer.isActive())
        self.assertEqual(controller._timer.interval(), module.POLL_MS)
        count = len(self.events)
        with patch.object(controller._timing_reader, 'collect') as timing, \
             patch.object(controller._log_tail, 'poll') as log:
            self.poll()
            self.assertEqual(len(self.events), count)
            timing.assert_not_called()
            log.assert_not_called()
        with _exclusive(lock):
            self.write('status.json', dict(state='running', frame=92))
            self.poll()
            self.assertTrue(controller.is_busy())

    @unittest.skipUnless(hasattr(os, 'killpg'), 'POSIX process groups')
    def test_old_snapshot_pause_waits_for_surviving_frame_group(self):
        controller = self.controller
        controller._worker = Mock()
        controller._worker.poll.return_value = None
        controller._publish(dict(state='running'))
        # Pause before the first UI poll. The frozen runner clears its PID in
        # the final status and exits while one of its descendants still exists.
        self.write('status.json', dict(state='running', frame=92, worker_pid=4242))
        controller.pause()
        self.wait_until(lambda: controller._pause_task is None and controller._poll_task is None)
        controller._worker.poll.return_value = 0
        self.write('status.json', dict(state='paused', accepted_frame=91, worker_pid=None))
        with patch.object(os, 'killpg') as probe:
            self.poll()
            probe.assert_called_with(4242, 0)
            self.assertTrue(controller.is_busy())
            self.assertEqual(controller.status['state'], 'pause_requested')
            probe.side_effect = ProcessLookupError()
            self.poll()
        self.assertFalse(controller.is_busy())
        self.assertEqual(controller.status['state'], 'paused')
        self.assertFalse(controller._timer.isActive())

    def test_failed_supervisor_cannot_reuse_previous_pause(self):
        self.write('status.json', dict(state='paused', accepted_frame=91))
        self.controller._worker = Mock()
        self.controller._worker.poll.return_value = 1
        self.controller._timer.start()
        self.poll()
        self.assertEqual(self.controller.status['state'], 'error')
        self.assertFalse(self.controller._timer.isActive())

    def test_attached_stale_running_record_does_not_confirm_pause(self):
        self.write('status.json', dict(state='running', frame=92))
        (self.root / 'session.lock').touch()
        self.controller._attached = True
        self.poll()
        self.controller.pause()
        self.wait_until(lambda: not self.controller.is_busy())
        self.assertIn('without confirming', self.controller.status['error'])
        self.assertFalse(self.controller._timer.isActive())
        self.assertFalse(any(event['state'] == 'paused' for event in self.events))

    def test_pause_and_confirmation_do_not_queue_behind_shared_pool(self):
        self.write('status.json', dict(state='running', frame=92))
        self.controller._publish(dict(state='running'))
        with patch.object(QtCore.QThreadPool, 'globalInstance', side_effect=AssertionError('pool busy')):
            self.controller.pause()
            self.wait_until(lambda: self.controller._pause_task is None and self.controller._poll_task is None)
            self.assertTrue((self.root / 'pause_requested.json').is_file())
            self.assertEqual(self.controller.status['state'], 'pause_requested')
            self.write('status.json', dict(state='paused', accepted_frame=91))
            self.wait_until(lambda: self.controller.status['state'] == 'paused')
        self.assertFalse(self.controller._timer.isActive())

    def test_repeated_resume_waits_for_worker_even_with_old_paused_status(self):
        self.write('status.json', dict(state='paused', accepted_frame=57))
        self.write('session.json', dict(studio_supervised_frames=True))
        worker = Mock()
        worker.poll.return_value = None
        with patch.object(module.subprocess, 'Popen', return_value=worker) as launch:
            self.controller.resume()
            self.poll()
            self.assertEqual(self.controller.status['state'], 'running')
            self.controller.resume()
            launch.assert_called_once()

    def test_pause_during_approval_is_preserved_when_legacy_session_migrates(self):
        self.controller._command = Mock()
        self.controller._publish(dict(state='approving'))
        self.write('status.json', dict(state='needs_review'))
        self.controller.pause()
        self.poll()
        self.assertEqual(self.controller.status['state'], 'pause_requested')
        self.assertFalse((self.root / 'pause_requested.json').exists())
        self.controller._command = None
        self.write('status.json', dict(state='ready'))
        self.write('session.json', dict(source_cpp=str(self.root), config=dict(
            dataset='Pos4', input_dir='/images', start=55, end=149)))
        self.write('ledger.json', dict(accepted_frame=57, accepted_csv='accepted57.csv', accepted_sha256='hash'))
        with patch.object(module, 'discover_engine_root', return_value=self.root), \
             patch.object(self.controller, '_select_python'), patch.object(self.controller, '_short_command'):
            self.controller._continue_checkpoint()
        self.assertNotEqual(self.controller.session_dir, self.root)
        self.assertEqual(self.controller._pause_session, self.controller.session_dir)
        self.assertEqual(self.controller.status['state'], 'pause_requested')

    def test_legacy_continue_starts_from_committed_checkpoint_in_a_new_folder(self):
        self.write('status.json', dict(state='paused'))
        self.write('session.json', dict(source_cpp=str(self.root/'old-engine'), config=dict(
            start=38, end=149, dataset='Pos4', input_dir='TIFF', mode='automatic',
            reviewed_csv='old.csv', delivery_csv=str(self.root/'result.csv'))))
        self.write('ledger.json', dict(accepted_frame=55, accepted_csv='accepted55.csv', accepted_sha256='digest'))
        with patch.object(self.controller, 'start') as start, patch.object(self.controller, '_launch_worker') as run:
            self.controller.resume()
        run.assert_not_called()
        config = start.call_args.args[0]
        self.assertEqual((config['start'], config['end'], config['reviewed_csv']), (55, 149, 'accepted55.csv'))
        self.assertEqual(config['resume_from_session'], str(self.root))
        self.assertEqual(config['reviewed_csv_sha256'], 'digest')
        self.assertNotIn('delivery_csv', config)
        self.assertNotEqual(Path(config['output_root']), self.root)
        self.assertEqual(json.loads((self.root/'status.json').read_text()), {'state': 'paused'})

    def test_missing_volume_cannot_create_a_system_disk_run(self):
        with patch.object(module.Path, "is_mount", return_value=False):
            with self.assertRaisesRegex(OSError, "not mounted"):
                module._require_external(Path('/Volumes/Unplugged/custom/session'))
        module._require_external(self.root / "my custom run folder")

    def test_standalone_session_uses_its_selected_volume(self):
        session = self.root / 'runs with spaces' / 'session'
        with patch.object(module.sys, 'frozen', True, create=True), \
             patch.object(module.os, 'environ', {'CELL_GENESIS_OUTPUT_DIR': str(self.root)}):
            self.assertEqual(Path(module.default_output_root(self.controller.settings)), self.root / 'Runs')
            module._require_external(session)
            with self.assertRaisesRegex(ValueError, 'application bundle'):
                module._require_external(self.root / 'Studio.app/Contents/run')
            with patch.object(module.Path, 'is_mount', return_value=False):
                with self.assertRaisesRegex(OSError, 'not mounted'):
                    module._require_external(Path('/Volumes/Disconnected/session'))

    def test_worker_death_never_emits_completed(self):
        self.write("status.json", dict(state="running", frame=9))
        self.controller._worker = Mock(returncode=137)
        self.controller._worker.poll.return_value = 137
        self.poll()
        self.assertEqual(self.events[-1]["state"], "error")
        self.assertIn("137", self.events[-1]["message"])
        self.poll()
        self.assertFalse(self.controller.is_busy())
        self.assertFalse(self.controller._timer.isActive())
        self.controller._notify.assert_called_once()

    def test_dead_worker_with_unreadable_status_unlocks_and_allows_a_new_run(self):
        self.controller._publish(dict(state="running", frame=61))
        self.controller._timer.start()
        (self.root / "status.json").write_bytes(b"\x00\xff")
        self.controller._worker = Mock()
        self.controller._worker.poll.return_value = 1
        self.poll()
        self.assertFalse(self.controller.is_busy())
        self.assertFalse(self.controller._timer.isActive())
        self.assertIn("final status could not be read", self.events[-1]["error"])
        self.controller._notify.assert_called_once()
        with patch.object(module, 'discover_engine_root', return_value=self.root), \
             patch.object(module, '_require_external'), patch.object(self.controller, '_select_python'), \
             patch.object(self.controller, '_short_command'):
            self.controller.start(dict(output_root=str(self.root/'retry'), engine_yaml='engine.yaml', mode='assisted'))
        self.assertEqual(self.events[-1]["state"], "preparing")
        config = json.loads((self.root / 'retry' / 'studio_session_input.json').read_text())
        self.assertEqual(config['mode'], 'assisted')
        self.assertEqual((self.root / "status.json").read_bytes(), b"\x00\xff")

    def test_one_background_read_and_pause_survives_older_heartbeat(self):
        from threading import Event
        began, release = Event(), Event()
        self.write("status.json", dict(state="running", frame=2))
        actual_collect = self.controller._timing_reader.collect

        def slow_read(*args):
            began.set()
            if not release.wait(2):
                raise RuntimeError("Test did not release the status read")
            return actual_collect(*args)

        ui_turns = []
        with patch.object(self.controller._timing_reader, "collect", side_effect=slow_read) as collect, \
             patch.object(self.controller, "_write_pause", wraps=self.controller._write_pause) as command:
            try:
                self.controller.poll()
                self.assertTrue(began.wait(1))
                self.controller.poll()
                self.controller.poll()
                QtCore.QTimer.singleShot(0, lambda: ui_turns.append(True))
                QtTest.QTest.qWait(10)
                self.controller.pause()
                self.controller.pause()
                command.assert_called_once()
                self.assertEqual(ui_turns, [True])
                self.assertEqual(collect.call_count, 1)
            finally:
                release.set()
            self.poll()
        self.assertEqual(self.controller.status["state"], "pause_requested")
        self.assertIn("requested_unix", json.loads((self.root/"pause_requested.json").read_text()))
        self.write("status.json", dict(state="paused", frame=2))
        self.poll()
        self.assertEqual(self.controller.status["state"], "paused")

    def test_unwritable_pause_remains_retryable_and_reports_the_error(self):
        self.write("status.json", dict(state="running", frame=2))
        self.poll()
        errors = []
        self.controller.alert_requested.connect(errors.append)
        with patch.object(module, "_write_json", side_effect=OSError("disk offline")):
            self.controller.pause()
            clock = QtCore.QElapsedTimer()
            clock.start()
            while self.controller._pause_task is not None and clock.elapsed() < 3000:
                QtTest.QTest.qWait(2)
        self.assertIn("disk offline", errors[-1]["message"])
        self.assertIsNone(self.controller._pause_session)
        self.assertEqual(self.controller.status["state"], "running")
        self.poll()

    def test_worker_writes_final_error_while_previous_status_is_visible(self):
        self.write("status.json", dict(state="running", frame=61))
        def exited():
            self.write("status.json", dict(state="failed", error="bad input", frame=61))
            return 1
        self.controller._worker = Mock()
        self.controller._worker.poll.side_effect = exited
        self.controller._timer.start()
        self.poll()
        self.assertEqual(self.events[-1]["error"], "bad input")
        self.assertFalse(self.controller.is_busy())
        self.assertFalse(self.controller._timer.isActive())
        self.controller._notify.assert_called_once()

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
        self.poll()
        self.assertEqual(self.controller.request, {})

    def test_frame_progress_separates_calculated_draft_from_accepted_result(self):
        status = module.present_status(dict(state='needs_review', start=91, end=95,
            first_prediction_frame=92, accepted_frame=93, frame=94, stage='awaiting_human'))
        progress = status['progress']
        self.assertEqual((progress['accepted_frames'], progress['completed_frames'], progress['total_frames']), (2, 3, 4))
        self.assertEqual((progress['accepted_percent'], progress['completed_percent']), (50., 75.))
        self.assertIsNone(progress['stage_fraction'])

    def test_frame_zero_counts_as_a_computed_observation(self):
        progress = module.present_status(dict(state='needs_review', start=0, end=1,
            first_prediction_frame=0, accepted_frame=-1, frame=0))['progress']
        self.assertEqual((progress['accepted_frames'], progress['completed_frames'], progress['total_frames']), (0, 1, 2))

    def test_preparation_locks_before_command_and_keeps_requested_frame_total(self):
        with patch.object(module, 'discover_engine_root', return_value=self.root), \
             patch.object(module, '_require_external'), patch.object(self.controller, '_select_python'), \
             patch.object(self.controller, '_short_command'):
            self.controller.start(dict(output_root=str(self.root/'new'), start=91, end=95,
                                       reviewed_csv='accepted.csv', engine_yaml='engine.yaml'))
        self.assertTrue(self.controller.is_busy())
        self.assertEqual(self.events[-1]['progress']['total_frames'], 4)
        self.assertEqual(self.events[-1]['progress']['accepted_frames'], 0)

    def test_coarse_activity_is_live_only_during_baseline(self):
        data = dict(state='running', stage='baseline', activity=dict(status='running', stage='scene_review'))
        self.assertEqual(module.present_status(data)['stage_label'], 'Scene review')
        data['stage'] = 'ownership'
        self.assertEqual(module.present_status(data)['stage_label'], 'Object ownership review')

    def test_attached_active_run_cannot_switch_or_unlock_on_rejected_command(self):
        self.write('status.json', dict(state='running', frame=9))
        self.poll()
        self.assertTrue(self.controller.is_busy())
        self.controller.load_run(self.root/'other')
        self.assertEqual(self.controller.session_dir, self.root)
        self.assertTrue(self.controller.is_busy())

    def test_busy_waits_for_worker_exit_even_after_review_status(self):
        self.controller._worker = Mock()
        self.controller._worker.poll.return_value = None
        self.controller._publish(dict(state='needs_review'))
        self.assertTrue(self.controller.is_busy())
        self.controller._worker.poll.return_value = 42
        self.controller._publish(dict(state='needs_review'))
        self.assertFalse(self.controller.is_busy())

    def test_review_popup_and_sound_dispatch_are_deduplicated(self):
        alerts = []
        self.controller.alert_requested.connect(alerts.append)
        self.write('status.json', dict(state='needs_review', frame=7))
        self.write('request.json', dict(request_id='r2', frame=7, dataset='Pos8'))
        self.poll(); self.poll()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]['kind'], 'review')
        self.controller._notify.assert_called_once()

    def test_failure_issues_one_alert_but_completion_does_not(self):
        alerts = []
        self.controller.alert_requested.connect(alerts.append)
        self.write('status.json', dict(state='failed', error='Incomplete scene review', updated_unix=123))
        self.poll(); self.poll()
        self.assertEqual(len(alerts), 1)
        self.write('status.json', dict(state='completed'))
        self.poll()
        self.assertEqual(len(alerts), 1)

    def test_macos_notification_uses_argument_safe_audio_and_notification_processes(self):
        with patch.object(module.sys, 'platform', 'darwin'), patch.object(self.controller, '_notification_process') as dispatch:
            module.AssistedRunController._notify(self.controller, {'message': 'A "quoted" dataset needs review'})
        self.assertEqual(dispatch.call_args_list[0].args[0], '/usr/bin/afplay')
        self.assertEqual(dispatch.call_args_list[1].args[0], '/usr/bin/osascript')
        self.assertIn('A "quoted" dataset needs review', dispatch.call_args_list[1].args[1])


if __name__ == "__main__":
    unittest.main()
