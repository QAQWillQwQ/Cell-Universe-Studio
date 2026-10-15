"""Evaluation bindings reject stale or substituted image/GT evidence."""
import contextlib
import csv
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0, str(SCRIPTS))
import bind_g2_uncapped_evaluation as binder
import evaluate_g2_recall_model as evaluator
from g2_numeric_feature_store import write_feature_store


def dump(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')
    return binder.sha(path)


class BindingFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.names = {k: [f'f_{k}_{i}' for i in range(n)] for k, n in [('node', 27), ('frame', 19), ('edge', 156)]}
        self.keys = ['pos0_f001', 'pos0_f002']
        self.raw = self.root/'raw.tif'; self.raw.write_bytes(b'synthetic raw bytes')
        self.gt = self.root/'GT.csv'; self.gt.write_text('name,x,y,z\ncell,0,0,0\n')
        annotation = dict(source_row=2, xyz_raw=[0, 0, 0], shape_tensor_raw=np.diag([4, 4, 4]).tolist(),
                          explicit_unknown=False, is_trash=False, original_row=dict(name='cell'))
        self.annotation = annotation
        self.inventory = self.root/'annotations.json'
        dump(self.inventory, dict(frames=[dict(key=k, source_sha256=binder.sha(self.gt), path=str(self.gt),
             annotations=[annotation], in_G2_training_frame_keys=False) for k in self.keys]))
        metadata = self.root/'nodes.csv.gz'
        self.points = np.array([[0, 0, 0], [1, 0, 0], [20, 0, 0]], float)
        with gzip.open(metadata, 'wt', newline='') as stream:
            w = csv.writer(stream)
            w.writerow(['candidate_id', 'x', 'y', 'z', 'is_original', 'original_row_1based'])
            for i, p in enumerate(self.points):
                w.writerow([i, *p, 0, 0])
        node = self.root/'nodes.npy'; np.save(node, np.zeros((3, 27), np.float32))
        ends = self.root/'endpoints.npy'; np.save(ends, np.array([[0, 1], [1, 2]], np.int64))
        store, spec = write_feature_store(np.zeros((2, 156), np.float32), self.root/'edges', self.names['edge'], chunk_rows=1)
        baseline = self.root/'baseline.csv'; baseline.write_text('x,y,z\n')
        self.entry = dict(raw=str(self.raw), raw_sha256=binder.sha(self.raw), candidates=3, edges=2,
            node_csv=str(metadata), node_sha256=binder.sha(metadata), node_features_npy=str(node), node_features_sha256=binder.sha(node),
            edge_endpoints_npy=str(ends), edge_endpoints_sha256=binder.sha(ends), edge_store=str(store), edge_sha256=binder.sha(store),
            edge_array_sha256=spec['array_sha256'], current_baseline_csv=str(baseline), current_baseline_sha256=binder.sha(baseline),
            storage_format='g2_lossless_numeric_graph_v1', node_feature_names=self.names['node'],
            edge_feature_names=self.names['edge'], frame_features=[0]*19)
        self.manifest = self.root/'images.json'
        dump(self.manifest, dict(status='completed', no_gt_inputs=True, gt_annotation_reads=0,
             selected_keys=self.keys, completed_frames=2, expected_frames=2, feature_names=self.names,
             frames=[dict(key=k, **self.entry) for k in self.keys]))
        self.old = self.root/'old.json'
        old_frames = [dict(key=k, raw=str(self.raw), raw_sha256=binder.sha(self.raw), GT_source=str(self.gt),
            GT_sha256=binder.sha(self.gt), annotations=[annotation], node_csv='old.csv', node_sha256='a'*64,
            edge_csv='old_edges.csv', edge_sha256='b'*64) for k in self.keys]
        dump(self.old, dict(frames=old_frames, frames_count=2, input_manifest='old_images.json', input_manifest_sha256='c'*64,
            annotation_manifest=str(self.inventory), annotation_manifest_sha256=binder.sha(self.inventory),
            source_GT_manifest='preserved historical annotation reference', original_new20_frame_keys=[self.keys[1]],
            explicit_version_decision={'pos6_f005': 'Later5cell GT per user'}))
        self.policy = self.root/'policy'; self.policy.mkdir()
        self.reference = self.root/'unknown_reference.json'; dump(self.reference, {'original': 'Unknown evidence'})
        outputs = {}
        outputs['manifest.json'] = dump(self.policy/'manifest.json', dict(input_manifest_sha256='c'*64,
            annotation_manifest_sha256=binder.sha(self.inventory)))
        outputs['effective_annotations.json'] = dump(self.policy/'effective_annotations.json', binder.read(self.inventory))
        outputs['unknown_policy_audit.json'] = dump(self.policy/'unknown_policy_audit.json',
            dict(reference=str(self.reference), reference_sha256=binder.sha(self.reference), exact_source_matches=[]))
        self.policy_receipt = self.policy/'preparation_receipt.json'
        dump(self.policy_receipt, dict(outputs=outputs))
        self.source = self.root/'inference.py'; self.source.write_text('# synthetic source\n')
        self.index = self.root/'prediction_index.json'
        receipt = dict(schema='g2_recall_image_only_prediction_v1', status='completed', gt_reads=0, denied_reads=[],
            manifest=str(self.manifest), manifest_sha256=binder.sha(self.manifest), selected_keys=self.keys,
            source_hashes={str(self.source): binder.sha(self.source)}, trained_frame_keys=[], training_keys_verified=True)
        for name in ('checkpoint', 'normalizer', 'protocol', 'reference_protocol'):
            path = self.root/(name+'.json'); dump(path, dict(fixture=name))
            receipt[name] = str(path); receipt[name+'_sha256'] = binder.sha(path)
        receipt['frames'] = []
        for key in self.keys:
            scores = self.root/(key+'_scores.npz')
            np.savez_compressed(scores, selection=np.array([1, 1, -1], np.float32), affinity=np.array([1, -1], np.float32),
                ownership=np.array([1, -1], np.float32), candidate_ids=np.arange(3, dtype=np.int64),
                endpoints=np.load(ends), manifest_sha256=receipt['manifest_sha256'], checkpoint_sha256=receipt['checkpoint_sha256'],
                **{k: self.entry[k] for k in binder.GRAPH_HASHES})
            pred_path = self.root/(key+'_prediction.json')
            pred = dict(key=key, raw=str(self.raw), raw_sha256=binder.sha(self.raw), candidates=3, edges=2, gt_reads=0,
                scores_sha256=binder.sha(scores), **{k: self.entry[k] for k in binder.GRAPH_HASHES},
                groups=[dict(candidate_ids=[0, 1], candidate_centers=self.points[:2].tolist(), x=.5, y=0, z=0)])
            dump(pred_path, pred)
            receipt['frames'].append(dict(key=key, prediction=str(pred_path), sha256=binder.sha(pred_path),
                scores=str(scores), scores_sha256=binder.sha(scores), count=1))
        dump(self.index, receipt)

    def bind(self, keys=None, **override):
        args = dict(predictions=self.index, predictions_sha256=binder.sha(self.index), old_bindings=self.old,
            old_bindings_sha256=binder.sha(self.old), annotation_policy_receipt=self.policy_receipt,
            annotation_policy_receipt_sha256=binder.sha(self.policy_receipt), keys=keys)
        args.update(override)
        return binder.bind(**args)

    def rewrite_score(self, name, value):
        index = binder.read(self.index); run = index['frames'][0]; path = Path(run['scores'])
        with np.load(path, allow_pickle=False) as source:
            data = {k: source[k] for k in source.files}
        data[name] = value; np.savez_compressed(path, **data)
        run['scores_sha256'] = binder.sha(path)
        pred = binder.read(run['prediction']); pred['scores_sha256'] = run['scores_sha256']
        run['sha256'] = dump(Path(run['prediction']), pred)
        dump(self.index, index)

    def test_unchanged_evaluator_consumes_new_binding(self):
        result = self.bind(); old = binder.read(self.old)
        self.assertEqual(result['original_new20_frame_keys'], old['original_new20_frame_keys'])
        self.assertEqual(result['source_GT_manifest'], old['source_GT_manifest'])
        self.assertEqual(result['annotation_manifest_sha256'], old['annotation_manifest_sha256'])
        self.assertEqual(result['frames'][0]['annotations'], old['frames'][0]['annotations'])
        self.assertNotIn('edge_csv', result['frames'][0])
        self.assertEqual(result['frames'][0]['previous_graph_binding']['edge_csv'], 'old_edges.csv')
        bindings = self.root/'bound.json'; dump(bindings, result)
        report = self.root/'metrics.json'
        argv = ['evaluate_g2_recall_model.py', '--predictions', str(self.index), '--inventory', str(self.policy/'effective_annotations.json'),
            '--bindings', str(bindings), '--annotation-policy-receipt', str(self.policy_receipt), '--output', str(report)]
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
            evaluator.main()
        totals = binder.read(report)['totals']['all']
        for mode in ('gt_ellipsoid', 'fixed18', 'neighbor'):
            self.assertEqual((totals[mode]['matched'], totals[mode]['missing'], totals[mode]['extra']), (2, 0, 0))

    def test_changed_raw_rejected(self):
        self.raw.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'raw image'):
            self.bind()

    def test_raw_hash_rebound_but_old_gt_not_rebound_rejected(self):
        data = binder.read(self.manifest); data['frames'][0]['raw_sha256'] = 'a'*64
        receipt = binder.read(self.index); receipt['manifest_sha256'] = dump(self.manifest, data); dump(self.index, receipt)
        with self.assertRaisesRegex(ValueError, 'Raw image differs'):
            self.bind()

    def test_incomplete_default_scope_rejected_but_explicit_probe_allowed(self):
        receipt = binder.read(self.index); receipt['frames'] = receipt['frames'][:1]; receipt['selected_keys'] = self.keys[:1]
        dump(self.index, receipt)
        with self.assertRaisesRegex(ValueError, 'scope mismatch'):
            self.bind()
        result = self.bind(keys=self.keys[:1])
        self.assertEqual(result['frame_scope']['mode'], 'explicit_subset')
        self.assertEqual(result['frames_count'], 1)

    def test_duplicate_keys_rejected(self):
        receipt = binder.read(self.index); receipt['frames'][1] = receipt['frames'][0]; dump(self.index, receipt)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.bind()

    def test_prediction_index_pin_rejected(self):
        with self.assertRaisesRegex(ValueError, 'prediction index'):
            self.bind(predictions_sha256='0'*64)

    def test_old_bindings_pin_rejected(self):
        with self.assertRaisesRegex(ValueError, 'old GT bindings'):
            self.bind(old_bindings_sha256='0'*64)

    def test_policy_receipt_pin_rejected(self):
        with self.assertRaisesRegex(ValueError, 'annotation policy receipt'):
            self.bind(annotation_policy_receipt_sha256='0'*64)

    def test_changed_gt_and_policy_output_rejected(self):
        self.gt.write_text('different GT')
        with self.assertRaisesRegex(ValueError, 'GT CSV'):
            self.bind()
        self.gt.write_text('name,x,y,z\ncell,0,0,0\n')
        dump(self.policy/'effective_annotations.json', dict(frames=[]))
        with self.assertRaisesRegex(ValueError, 'effective_annotations'):
            self.bind()

    def test_score_identity_and_endpoint_rebinding_rejected(self):
        for field, value in [('candidate_ids', np.array([1, 0, 2], np.int64)),
                             ('endpoints', np.array([[0, 2], [1, 2]], np.int64))]:
            with self.subTest(field=field):
                self.rewrite_score(field, value)
                with self.assertRaisesRegex(ValueError, 'IDs or endpoints'):
                    self.bind()
                self.rewrite_score('candidate_ids', np.arange(3, dtype=np.int64))
                self.rewrite_score('endpoints', np.array([[0, 1], [1, 2]], np.int64))

    def test_resealed_policy_cannot_change_geometry_or_invent_unknown(self):
        path = self.policy/'effective_annotations.json'
        for field, value, error in [('xyz_raw', [1, 0, 0], 'beyond verified Unknown'),
                                    ('explicit_unknown', True, 'Unverified Unknown')]:
            with self.subTest(field=field):
                effective = binder.read(self.inventory)
                effective['frames'][0]['annotations'][0][field] = value
                policy = binder.read(self.policy_receipt)
                policy['outputs']['effective_annotations.json'] = dump(path, effective)
                dump(self.policy_receipt, policy)
                with self.assertRaisesRegex(ValueError, error):
                    self.bind()

    def test_score_feature_binding_rejected(self):
        self.rewrite_score('node_features_sha256', '0'*64)
        with self.assertRaisesRegex(ValueError, 'Score input binding'):
            self.bind()

    def test_feature_chunk_tamper_rejected(self):
        store = binder.read(self.entry['edge_store']); chunk = Path(self.entry['edge_store']).parent/store['chunks'][0]['file']
        chunk.write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError, 'feature chunk changed'):
            self.bind()

    def test_source_change_rejected(self):
        self.source.write_text('# changed inference source')
        with self.assertRaisesRegex(ValueError, 'inference source'):
            self.bind()

    def test_unsealed_or_gt_read_receipt_rejected(self):
        receipt = binder.read(self.index); receipt['gt_reads'] = 1; dump(self.index, receipt)
        with self.assertRaisesRegex(ValueError, 'zero GT reads'):
            self.bind()

    def test_output_center_manipulation_rejected(self):
        receipt = binder.read(self.index); run = receipt['frames'][0]
        pred = binder.read(run['prediction']); pred['groups'][0]['x'] = 0
        run['sha256'] = dump(Path(run['prediction']), pred); dump(self.index, receipt)
        with self.assertRaisesRegex(ValueError, 'center differs'):
            self.bind()


if __name__ == '__main__':
    unittest.main()
