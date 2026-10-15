"""Behavior checks for real geometry, residual evidence and lineage ownership."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

p = Path(__file__).resolve().parents[1] / 'hayes_demo_runtime.py'
s = importlib.util.spec_from_file_location('hayes_demo_runtime', p)
h = importlib.util.module_from_spec(s)
s.loader.exec_module(h)
SETTINGS = dict(roi_extent_multiplier=2., screen_voxels=10000,
                extra_body_penalty=.03, motion_weight=.01, volume_weight=.01,
                minimum_axis=.5)


class RuntimeTests(unittest.TestCase):
    def test_exact_residual_prefers_matching_geometry(self):
        shape = (21, 23, 25)
        z, y, x = np.indices(shape)
        tensor = np.diag([16., 25., 9.])
        cell = h.geometry('one', [12., 11., 10.], tensor)
        mask = ((x-12)**2/16 + (y-11)**2/25 + (z-10)**2/9) <= 1
        volume = np.where(mask, 120., 20.)
        domain = h.Domain(volume, cell, [], SETTINGS, np.ones(3))
        good = domain.score([cell], exact=True)
        bad = domain.score([h.geometry('one', [16., 11., 10.], tensor)], exact=True)
        self.assertLess(good['residual'], 1e-20)
        self.assertGreater(bad['residual'], good['residual'])
        self.assertTrue(good['exact_full_roi'])
        self.assertEqual(good['evaluated_voxels'], domain.description['full_voxels'])

    def test_all_three_geometry_operations_preserve_spd(self):
        cell = h.geometry('one', [10, 11, 12], np.diag([16., 25., 2.]))
        for op in ('translation', 'rotation', 'axis_scale'):
            for axis in range(3):
                changed = h.perturb(cell, op, axis, .2, np.array([1., 1., 4.]))
                self.assertGreater(np.linalg.eigvalsh(changed['shape_matrix']).min(), 0)
        moved = h.perturb(cell, 'translation', 2, 4., np.array([1., 1., 4.]))
        self.assertEqual(moved['center_xyz'][2], 13.)

    def test_sampled_pull_cannot_worsen_exact_seed(self):
        parent = h.geometry('one', [10., 10., 10.], np.diag([4., 9., 16.]))
        class FakeDomain:
            spacing = np.ones(3)
            description = {'test': True}
            def valid(self, cells):
                return True
            def score(self, cells, exact=False):
                same = (np.allclose(cells[0]['center_xyz'], parent['center_xyz']) and
                        np.allclose(cells[0]['shape_matrix'], parent['shape_matrix']))
                value = 1. if same else (2. if exact else .1)
                return dict(total=value, residual=value, exact_full_roi=exact)
        with tempfile.TemporaryDirectory() as directory:
            trace = h.Trace(directory)
            result, score = h.pull(FakeDomain(), [parent], trace, 2, parent, 'test', {'step_fractions': [.2]})
            trace.close()
            np.testing.assert_allclose(result[0]['center_xyz'], parent['center_xyz'])
            np.testing.assert_allclose(result[0]['shape_matrix'], parent['shape_matrix'])
            self.assertEqual(score['total'], 1.)
            self.assertIn('exact seed restored', (Path(directory) / 'events.jsonl').read_text())

    def test_native_calibration_requires_log_and_uses_raw_z(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cells.csv'
            path.write_text('file,name,x,y,z,majorRadius,bRadius,minorRadius,theta_x,theta_y,theta_z\nf.tif,c,1,2,3,14,7,7,0,0,0\n')
            cells, scale = h.read_native_csv(path, '[CellLumen Dataset] profile=pavac effective_z_scaling=7', 1)
            self.assertEqual(cells[0]['center_xyz'], [1, 2, 3])
            np.testing.assert_allclose(cells[0]['shape_matrix'], np.diag([196., 49., 1.]))
            with self.assertRaises(ValueError):
                h.read_native_csv(path, '', 1)

    def test_global_assignment_never_shares_candidate(self):
        cells = [h.geometry(str(i), [i, 1, 1], np.eye(3)) for i in range(2)]
        hypotheses = [dict(parent_index=i, source_indices=[0], cells=[cells[0]],
                           kind='continuation', hypothesis_id=str(i), terms=dict(total=.1+i*.1)) for i in range(2)]
        chosen, _ = h.solve_assignment(cells, cells, hypotheses, .8, 1.1)
        self.assertEqual(sum(0 in c['source_indices'] for c in chosen), 1)
        self.assertEqual(sum(1 in c['source_indices'] for c in chosen), 1)
        self.assertEqual(sum(c['parent_index'] == 0 for c in chosen), 1)
        self.assertEqual(sum(c['parent_index'] == 1 for c in chosen), 1)

    def test_brightness_override_covers_profiles_without_mutating_source(self):
        source = dict(cell_lumen=dict(neuralController=dict(enabled=True)), profiles=[dict(neuralController=dict(enabled=True))])
        changed = h.brightness_config(source)
        self.assertTrue(source['cell_lumen']['neuralController']['enabled'])
        self.assertFalse(changed['cell_lumen']['neuralController']['enabled'])
        self.assertFalse(changed['profiles'][0]['neuralController']['enabled'])

    def test_discovery_requires_unambiguous_contiguous_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'SPIMA_t001.tif').touch()
            with self.assertRaises(ValueError):
                h.discover_frames(root, 1, 2)
            (root / 'SPIMA_t002.tif').touch()
            self.assertEqual(list(h.discover_frames(root, 1, 2)), [1, 2])
            (root / 'other002.tif').touch()
            with self.assertRaises(ValueError):
                h.discover_frames(root, 1, 2)


if __name__ == '__main__':
    unittest.main()
