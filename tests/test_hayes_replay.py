import json
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')

import numpy as np
from qtpy import QtCore, QtWidgets
from celluniverse_napari_app.replay.hayes_replay import (
    HayesCommand, HayesReplayWindow, HayesRunRequest, TraceIndex,
    event_description, geometry_rings, validate_geometry,
    reconstruct_residual,
)


def geometry(cell='cell_A', x=10):
    return {'cell_id': cell, 'center_xyz': [x, 8, 3], 'shape_matrix': [[9, 0, 0], [0, 4, 0], [0, 0, 1]]}


def event(seq, frame=1, cell='cell_A'):
    return {'seq': seq, 'frame': frame, 'cell_id': cell, 'kind': 'perturb',
            'hypothesis_id': 'proposal_1', 'previous': [geometry(cell)],
            'proposed': [geometry(cell, 11)], 'accepted': [geometry(cell)],
            'cost_before': 4.25, 'cost_after': 3.1,
            'terms': {'residual': 2.1, 'complexity': 1, 'total': 3.1},
            'decision': 'accepted', 'reason': 'local objective improved; global assignment pending'}


def trace_folder(folder):
    import tifffile
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for frame in (1, 2):
        image = folder / f't{frame:03}.tif'
        tifffile.imwrite(image, np.full((8, 20, 30), frame, dtype=np.uint16))
        detection = folder / f'detections_{frame}.json'
        detection.write_text(json.dumps({'frame': frame, 'cells': [geometry()]}))
        frames.append({'frame': frame, 'image_path': image.name, 'image_sha256': hashlib.sha256(image.read_bytes()).hexdigest(),
                       'shape_zyx': [8, 20, 30],
                       'detections_path': detection.name})
    events = [event(0), event(1), event(2, 2, 'cell_B')]
    (folder / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    (folder / 'lineage.json').write_text(json.dumps({'frames': [
        {'frame': 1, 'cells': [geometry()]}, {'frame': 2, 'cells': [geometry('cell_B')]}]}))
    (folder / 'manifest.json').write_text(json.dumps({
        'schema': 'celluniverse_hayes_demo_v1',
        'coordinate_system': {'order': 'xyz', 'units': 'raw_voxel', 'spacing_xyz': [1, 1, 4]},
        'frames': frames, 'events_file': 'events.jsonl', 'lineage_file': 'lineage.json', 'status': 'complete'}))
    return folder / 'manifest.json'


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        self.path = trace_folder(self.folder)

    def tearDown(self):
        self.temporary.cleanup()

    def test_exact_order_filter_and_cost_survive_recording(self):
        trace = TraceIndex.load(self.path)
        self.assertEqual(trace.filter(None, None), [0, 1, 2])
        self.assertEqual(trace.filter(1, 'cell_A'), [0, 1])
        self.assertEqual(trace.filter(2, 'cell_A'), [])
        self.assertEqual(trace.event(1), event(1))
        self.assertEqual(trace.scale_zyx, (4, 1, 1))
        description = event_description(trace.event(1))
        self.assertIn('global assignment pending', description)
        self.assertIn('Cost after: 3.1', description)
        self.assertIn('Change (after minus before): -1.15', description)
        self.assertIn('not a confirmed division', description)

    def test_roi_identity_includes_cell_and_still_rejects_changed_cell_roi(self):
        first, second = event(0), event(1, cell='cell_B')
        first['roi'] = {'origin_xyz': [0, 0, 0]}
        second['roi'] = {'origin_xyz': [5, 0, 0]}
        data = self.folder / 'events.jsonl'
        data.write_text(''.join(json.dumps(e) + '\n' for e in (first, second)))
        trace = TraceIndex.load(self.path)
        self.assertEqual(len(trace.hypothesis_rois), 2)
        second['cell_id'] = first['cell_id']
        data.write_text(''.join(json.dumps(e) + '\n' for e in (first, second)))
        with self.assertRaisesRegex(ValueError, 'changed its fixed ROI'):
            TraceIndex.load(self.path)

    def test_raw_tensor_drawing_preserves_anisotropic_coordinates(self):
        angle = np.pi / 4
        rotation = np.asarray([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                               [-np.sin(angle), 0, np.cos(angle)]])
        shape = rotation @ np.diag([25, 9, 1]) @ rotation.T
        cell = geometry()
        cell['shape_matrix'] = shape.tolist()
        inverse = np.linalg.inv(shape)
        for ring in geometry_rings(cell):
            displacement = ring[:, ::-1] - np.asarray(cell['center_xyz'])
            distance = np.einsum('ni,ij,nj->n', displacement, inverse, displacement)
            np.testing.assert_allclose(distance, 1, rtol=2e-6, atol=2e-6)

    def test_corrupt_coordinate_and_event_order_are_rejected(self):
        cell = geometry()
        cell['shape_matrix'][2][2] = -1
        with self.assertRaisesRegex(ValueError, 'positive definite'):
            validate_geometry(cell)
        (self.folder / 'events.jsonl').write_text(json.dumps(event(2)) + '\n' + json.dumps(event(1)))
        with self.assertRaisesRegex(ValueError, 'strictly increase'):
            TraceIndex.load(self.path)

    def test_hash_validation_and_later_file_mutation_are_detected(self):
        manifest = json.loads(self.path.read_text())
        manifest['events_sha256'] = hashlib.sha256((self.folder / 'events.jsonl').read_bytes()).hexdigest()
        manifest['lineage_sha256'] = hashlib.sha256((self.folder / 'lineage.json').read_bytes()).hexdigest()
        self.path.write_text(json.dumps(manifest))
        trace = TraceIndex.load(self.path)
        with (self.folder / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(event(3)) + '\n')
        with self.assertRaisesRegex(ValueError, 'changed after opening'):
            trace.event(0)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            TraceIndex.load(self.path)
        manifest.pop('events_sha256')
        self.path.write_text(json.dumps(manifest))
        (self.folder / 'lineage.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Lineage file SHA256'):
            TraceIndex.load(self.path)

    def test_daughter_selection_includes_parent_competing_perturbations(self):
        daughter = geometry('daughter_A')
        daughter['parent_id'] = 'cell_A'
        lineage = {'frames': [{'frame': 2, 'cells': [daughter]}]}
        (self.folder / 'lineage.json').write_text(json.dumps(lineage))
        trials = [event(0, 1), event(1, 2), event(2, 2, 'cell_B'), event(3, 2)]
        trials[-1]['kind'] = 'decision'
        trials[-1]['accepted'] = [daughter]
        (self.folder / 'events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in trials))
        trace = TraceIndex.load(self.path)
        self.assertEqual(trace.filter(None, 'daughter_A'), [1, 3])

    def test_pixel_residual_reconstructs_known_model_and_refuses_wrong_or_sampled_cost(self):
        volume = np.arange(8 ** 3, dtype=np.uint16).reshape(8, 8, 8) % 17
        row = event(4)
        cell = geometry()
        cell['center_xyz'] = [3, 4, 4]
        row['proposed'] = [cell]
        roi = {'low_xyz': [1, 1, 1], 'high_xyz_exclusive': [7, 7, 7],
               'background': 5., 'intensity_scale': 10., 'full_voxels': 6 ** 3}
        observed = (volume[1:7, 1:7, 1:7].astype(float) - 5) / 10
        model = np.full(observed.shape, .2)
        inverse = np.linalg.inv(cell['shape_matrix'])
        for z in range(1, 7):
            for y in range(1, 7):
                for x in range(1, 7):
                    delta = np.array([x, y, z]) - cell['center_xyz']
                    if delta @ inverse @ delta <= 1:
                        model[z - 1, y - 1, x - 1] = .8
        mse = float(np.mean((observed - model) ** 2))
        row['terms'] = {'exact_full_roi': True, 'evaluated_voxels': 216,
                        'background_level': .2, 'foreground_level': .8, 'residual': mse}
        result = reconstruct_residual(volume, row, roi)
        self.assertAlmostEqual(result['mse'], mse)
        np.testing.assert_allclose(result['modeled'], model)
        np.testing.assert_allclose(result['signed'], observed - model, atol=1e-7)
        row['terms']['residual'] = mse + .1
        with self.assertRaisesRegex(ValueError, 'differs from logged'):
            reconstruct_residual(volume, row, roi)
        row['terms']['exact_full_roi'] = False
        with self.assertRaisesRegex(ValueError, 'sampled search'):
            reconstruct_residual(volume, row, roi)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        from celluniverse_napari_app.editor.initial_state_tool import _redirect_napari_appdirs_to_tmp
        _redirect_napari_appdirs_to_tmp()
        from napari.components import ViewerModel
        cls.viewer_factory = staticmethod(lambda: (ViewerModel(ndisplay=3), QtWidgets.QWidget()))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        self.path = trace_folder(self.folder / 'trace')
        self.window = HayesReplayWindow(viewer_factory=self.viewer_factory)

    def tearDown(self):
        if not self.window._closed:
            self.window.close()
        self.app.processEvents()
        self.temporary.cleanup()

    def until(self, predicate, timeout=10):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(predicate(), self.window.status.text())

    def open_trace(self):
        self.window.load_trace(self.path)
        self.until(lambda: self.window._image_frame == 1)

    def test_real_napari_layers_persist_during_seek_filter_and_reopen(self):
        self.open_trace()
        identities = {key: id(value) for key, value in self.window.layers.items()}
        self.window.step(1)
        self.window.step(1)
        self.until(lambda: self.window._image_frame == 2)
        self.assertEqual(self.window.slider.bubble_text(), "2")
        self.assertEqual(identities, {key: id(value) for key, value in self.window.layers.items()})
        self.assertEqual(self.window.layers['raw'].data[0, 0, 0], 2)
        self.window.frame_filter.setCurrentIndex(1)
        self.window.select_cell('cell_A')
        self.until(lambda: self.window._image_frame == 1)
        self.assertEqual(len(self.window.filtered), 2)
        self.assertEqual(self.window.cursor, 0)
        self.window.toggle_play()
        self.window._tick()
        self.assertEqual(self.window.cursor, 1)
        self.window._tick()
        self.assertFalse(self.window.timer.isActive())
        self.open_trace()
        self.assertEqual(identities, {key: id(value) for key, value in self.window.layers.items()})
        self.assertEqual(len(self.window.viewer.layers), 8)

    def test_single_record_explains_no_animation_and_history_expands_frames(self):
        self.open_trace()
        self.window.frame_filter.setCurrentIndex(2)
        self.window.select_cell('cell_B')
        self.assertEqual(len(self.window.filtered), 1)
        self.assertFalse(self.window.play_button.isEnabled())
        self.assertIn('Only one record', self.window.status.text())
        self.window.play_cell_history()
        self.assertIsNone(self.window.frame_filter.currentData())
        self.assertFalse(self.window.timer.isActive())

    def test_plot_click_seeks_recorded_event(self):
        self.open_trace()
        from qtpy.QtTest import QTest
        plot = self.window.cost_plot
        QTest.mouseClick(plot, QtCore.Qt.LeftButton, pos=QtCore.QPoint(plot.width()-12, 50))
        self.assertEqual(self.window.cursor, len(self.window.filtered)-1)

    def test_clicking_recorded_center_selects_cell_filter(self):
        self.open_trace()
        layer = self.window.layers['centers']
        with patch.object(layer, 'get_value', return_value=0):
            self.window._center_clicked(layer, SimpleNamespace(position=(3, 8, 10),
                                                              view_direction=None, dims_displayed=(0, 1, 2)))
        self.assertEqual(self.window.cell_filter.currentData(), 'cell_A')
        self.assertEqual(len(self.window.filtered), 2)
        self.window.cell_filter.setCurrentIndex(0)
        with (patch.object(layer, 'get_value', return_value=None),
              patch.object(self.window.layers['tracked'], 'get_value', return_value=0)):
            self.window._scene_clicked(self.window.viewer, SimpleNamespace(position=(3, 8, 10),
                                                                         view_direction=None, dims_displayed=(0, 1, 2)))
        self.assertEqual(self.window.cell_filter.currentData(), 'cell_A')

    def test_empty_geometry_and_missing_image_do_not_reuse_old_raw(self):
        self.open_trace()
        blank = event(4)
        blank['previous'], blank['proposed'], blank['accepted'] = [], [], []
        self.window._draw_event(blank)
        self.assertFalse(self.window.layers['centers'].visible)
        self.assertFalse(self.window.layers['proposed'].visible)
        self.window.trace.frames[2]['image_path'] = 'missing.tif'
        self.window.step(1)
        self.window.step(1)
        self.until(lambda: 'Cannot load image' in self.window.status.text())
        self.assertFalse(self.window.layers['raw'].visible)
        self.assertFalse(self.window.timer.isActive())

    def test_verified_pixel_diagnostic_reuses_one_layer_and_clears_on_step(self):
        row = event(0)
        row['roi'] = {'low_xyz': [0, 0, 0], 'high_xyz_exclusive': [30, 20, 8],
                      'background': 1., 'intensity_scale': 1., 'full_voxels': 4800}
        row['terms'] = {'exact_full_roi': True, 'evaluated_voxels': 4800,
                        'background_level': 0., 'foreground_level': 0., 'residual': 0.}
        (self.path.parent / 'events.jsonl').write_text(json.dumps(row) + '\n' + json.dumps(event(1)) + '\n')
        self.open_trace()
        self.assertTrue(self.window.residual_button.isEnabled())
        self.window.inspect_residual()
        self.until(lambda: self.window._residual_data is not None)
        layer = self.window.layers['residual']
        self.assertTrue(layer.visible)
        self.assertFalse(self.window.layers['raw'].visible)
        self.window.residual_mode.setCurrentIndex(1)
        self.window.residual_mode.setCurrentIndex(3)
        self.assertIs(layer, self.window.layers['residual'])
        self.assertEqual(len(self.window.viewer.layers), 9)
        self.window.step(1)
        self.assertFalse(layer.visible)
        self.assertTrue(self.window.layers['raw'].visible)
        self.assertFalse(self.window.residual_button.isEnabled())

    def test_modified_tiff_rejected_before_display_or_residual(self):
        (self.path.parent / 't001.tif').write_bytes(b'not the recorded file')
        self.window.load_trace(self.path)
        self.until(lambda: 'TIFF SHA256 differs' in self.window.status.text())
        self.assertNotIn('raw', self.window.layers)
        self.assertFalse(self.window.residual_button.isEnabled())

    def test_qprocess_failed_start_clears_worker(self):
        config = self.folder / 'test.yaml'
        config.write_text('hayes: true')
        request = HayesRunRequest(config, self.folder, 1, 2, self.folder / 'new_run')
        self.window.command_builder = lambda request: HayesCommand('/no/such/python', [])
        self.window.start_run(request)
        self.until(lambda: self.window.process is None)
        self.assertIn('Could not start run', self.window.status.text())

    def test_qprocess_cancel_and_close_stop_live_job(self):
        config = self.folder / 'test.yaml'
        config.write_text('hayes: true')
        request = HayesRunRequest(config, self.folder, 1, 2, self.folder / 'new_run')
        self.window.command_builder = lambda request: HayesCommand(sys.executable, ['-c', 'import time; time.sleep(30)'])
        self.window.start_run(request)
        self.until(lambda: self.window.process.state() == QtCore.QProcess.Running)
        self.window.close()
        self.until(lambda: self.window._closed)
        self.assertIsNone(self.window.process)


if __name__ == '__main__':
    unittest.main()
