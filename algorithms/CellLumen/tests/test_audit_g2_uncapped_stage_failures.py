"""Synthetic support attribution and the actual sealed evaluation receipt chain."""
from copy import deepcopy
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import audit_g2_uncapped_stage_failures as audit
import bind_g2_uncapped_evaluation as binding
import evaluate_g2_recall_model as evaluator
import predict_g2_uncapped_model as prediction_runtime
import prepare_g2_recall_supervision as geometry
import prepare_g2_uncapped_supervision as supervision
import test_aggregate_g2_uncapped_evaluations as aggregate_fixtures

dump = aggregate_fixtures.dump


def annotation(center, axes=(2, 2, 2), row=1, unknown=False, trash=False):
    return dict(source_row=row, xyz_raw=list(center), shape_tensor_raw=np.diag(np.square(axes)).tolist(),
                explicit_unknown=unknown, is_trash=trash, original_row=dict(name='cell' + str(row)))


def case(points, logits, groups, annotations, endpoints=(), affinity=(), ownership=(), complete=True):
    points = np.asarray(points, float).reshape(-1, 3)
    ids = np.arange(len(points), dtype=np.int64) * 7 + 100
    score = dict(selection=np.asarray(logits, np.float32), endpoints=np.asarray(endpoints, np.int64).reshape(-1, 2),
                 affinity=np.asarray(affinity, np.float32), ownership=np.asarray(ownership, np.float32))
    pred = dict(groups=[dict(candidate_ids=ids[g].tolist(), candidate_centers=points[g].tolist(),
                            **dict(zip('xyz', points[g].mean(0).tolist()))) for g in groups])
    modes = {m: evaluator.center_metrics(pred['groups'], annotations, m) for m in audit.MODES}
    return (points, ids, score, pred, annotations, modes, complete)


class SupportAttributionTests(unittest.TestCase):
    def test_exact_geometry_matches_existing_policy_on_synthetic_only(self):
        ann = [annotation([0, 0, 0], (10, 5, 2)), annotation([16, 0, 0], (10, 5, 2), 2),
               annotation([40, 0, 0], (3, 3, 3), 3, unknown=True), annotation([60, 0, 0], row=4, trash=True)]
        points = np.array([[0, 0, 0], [7.5, 0, 0], [12, 0, 0], [40, 0, 0],
                           [60, 0, 0], [0, 4.4, 0], [0, 0, 2.1], [43.5, 0, 0]], float)
        for complete in (True, False):
            with self.subTest(complete=complete):
                expected = geometry.assign(points, ann, complete=complete)
                actual = audit.evaluation_support(points, ann, complete)
                for field in ('owner', 'unknown', 'overlap', 'boundary'):
                    np.testing.assert_array_equal(actual[field], expected[field])
                self.assertEqual([b.tolist() for b in actual['bags']], expected['bags'])
                self.assertFalse(set(actual) & {'target', 'weight', 'node_target', 'edge_target'})
                self.assertTrue(actual['unknown'][-1])  # Outside raw Unknown, inside expanded exclusion.
                self.assertTrue(actual['overlap'][1])
                self.assertTrue(actual['boundary'][6])
        rotated = annotation([3, 2, 1])
        rotated['shape_tensor_raw'] = [[4, 1, .2], [1, 2, .1], [.2, .1, 1]]
        points = np.random.default_rng(92).normal(size=(100, 3)) + [3, 2, 1]
        np.testing.assert_array_equal(audit.evaluation_support(points, [rotated])['owner'],
                                      geometry.assign(points, [rotated])['owner'])

    def test_absence_and_unary_zero_are_distinct(self):
        ann = [annotation([0, 0, 0])]
        absent = audit.analyze_frame(*case([[100, 0, 0]], [-1], [], ann))
        unary = audit.analyze_frame(*case([[0, 0, 0]], [0], [], ann))
        for mode in audit.MODES:
            self.assertEqual(absent['unmatched'][mode][0]['attribution_if_unmatched'], 'proposal_not_covered')
            self.assertEqual(unary['unmatched'][mode][0]['attribution_if_unmatched'], 'unary_removed')
        self.assertEqual(unary['counts']['selected_nodes'], 0)
        self.assertEqual(absent['unmatched']['neighbor'][0]['nearest_raw_candidate']['candidate_id'], 100)

    def test_mixed_emitted_support_is_merge_evidence(self):
        ann = [annotation([0, 0, 0], row=1), annotation([10, 0, 0], row=2)]
        result = audit.analyze_frame(*case([[0, 0, 0], [10, 0, 0]], [1, 1], [[0, 1]], ann,
                                         [[0, 1]], [1], [1]))
        self.assertEqual(result['counts']['mixed_groups'], 1)
        self.assertEqual([r['attribution_if_unmatched'] for r in result['unmatched']['gt_ellipsoid']],
                         ['relation_merge_support', 'relation_merge_support'])
        self.assertEqual(result['relation_evidence']['positive_cross_owner_edges_in_same_output_group'], 1)

    def test_latent_relation_does_not_override_unary_attribution(self):
        ann = [annotation([0, 0, 0]), annotation([50, 0, 0], row=2)]
        result = audit.analyze_frame(*case([[0, 0, 0], [50, 0, 0]], [-1, 1], [[1]], ann,
                                         [[0, 1]], [2], [3]))
        self.assertEqual(result['unmatched']['fixed18'][0]['attribution_if_unmatched'], 'unary_removed')
        evidence = result['relation_evidence']
        self.assertEqual(evidence['positive_cross_owner_edges'], 1)
        self.assertEqual(evidence['both_selected_positive_cross_owner_edges'], 0)
        self.assertEqual(evidence['positive_cross_owner_edges_in_same_output_group'], 0)

    def test_fragmented_support_and_extra_predictions_are_recorded_separately(self):
        ann = [annotation([0, 0, 0], (10, 10, 10))]
        result = audit.analyze_frame(*case([[-1, 0, 0], [1, 0, 0]], [1, 1], [[0], [1]], ann))
        self.assertTrue(result['objects'][0]['fragmented_support'])
        for mode in audit.MODES:
            self.assertEqual(result['unmatched'][mode], [])
            self.assertEqual(len(result['extra_groups'][mode]), 1)
            self.assertEqual(result['extra_groups'][mode][0]['fragmented_GT_indices'], [0])
        # Fragmented support can contain an Unknown-ignored group instead of an extra.
        ann = [annotation([0, 0, 0], (10, 10, 10)), annotation([12, 0, 0], row=2, unknown=True)]
        result = audit.analyze_frame(*case([[0, 0, 0], [8, 0, 0], [16, 0, 0]], [1, 1, 1], [[0], [1, 2]], ann))
        self.assertTrue(result['objects'][0]['fragmented_support'])
        self.assertEqual(result['extra_groups']['gt_ellipsoid'], [])
        self.assertEqual(len(result['ignored_unknown_groups']['gt_ellipsoid']), 1)

    def test_center_placement_is_distinct_from_assignment_competition(self):
        drift = audit.analyze_frame(*case([[0, 0, 0], [10, 0, 0]], [1, 1], [[0, 1]],
                                         [annotation([0, 0, 0])]))
        failed = drift['unmatched']['gt_ellipsoid'][0]
        self.assertEqual(failed['attribution_if_unmatched'], 'center_or_assignment_error')
        self.assertEqual(failed['center_evidence'], 'support_centers_outside_gate')
        self.assertEqual(drift['groups'][0]['background_members'], 1)
        self.assertEqual(drift['unmatched']['fixed18'], [])
        competing = audit.analyze_frame(*case([[0, 0, 0], [14, 0, 0]], [1, 1], [[0, 1]],
                                             [annotation([0, 0, 0]), annotation([10, 0, 0], row=2)]))
        failed = competing['unmatched']['fixed18'][0]
        self.assertEqual(failed['name'], 'cell1')
        self.assertEqual(failed['center_evidence'], 'support_center_assigned_to_other_GT')
        self.assertEqual(failed['supporting_group_details'][0]['matched_to_GT'], 'cell2')

    def test_pure_and_mixed_support_keeps_broad_center_attribution(self):
        ann = [annotation([0, 0, 0]), annotation([20, 0, 0], row=2)]
        result = audit.analyze_frame(*case([[0, 0, 0], [1, 0, 0], [20, 0, 0], [10, 0, 0]],
                                         [1, 1, 1, 1], [[0, 2], [1, 3]], ann))
        first = result['unmatched']['gt_ellipsoid'][0]
        self.assertTrue(first['mixed_group_indices'])
        self.assertTrue(first['pure_group_indices'])
        self.assertEqual(first['attribution_if_unmatched'], 'center_or_assignment_error')

    def test_empty_known_scope_and_empty_candidate_geometry_are_well_defined(self):
        unknown = [annotation([0, 0, 0], unknown=True)]
        result = audit.analyze_frame(*case([[0, 0, 0]], [1], [[0]], unknown))
        self.assertEqual(result['counts']['GT'], 0)
        self.assertEqual(len(result['ignored_unknown_groups']['neighbor']), 1)
        result = audit.analyze_frame(*case([], [], [], [annotation([0, 0, 0])]))
        self.assertIsNone(result['unmatched']['neighbor'][0]['nearest_raw_candidate'])

    def test_metric_and_group_identity_tampering_is_rejected(self):
        args = list(case([[0, 0, 0], [1, 0, 0]], [1, 1], [[0, 1]], [annotation([0, 0, 0])]))
        args[5]['fixed18']['matched'] = 0
        with self.assertRaisesRegex(ValueError, 'Metrics differ'):
            audit.analyze_frame(*args)
        args = list(case([[0, 0, 0], [1, 0, 0]], [1, 1], [[0]], [annotation([0, 0, 0])]))
        with self.assertRaisesRegex(ValueError, 'Incomplete selected'):
            audit.analyze_frame(*args)
        args = list(case([[0, 0, 0]], [1], [[0]], [annotation([0, 0, 0])]))
        args[3]['groups'][0]['candidate_ids'] = [999]
        with self.assertRaisesRegex(ValueError, 'group identities'):
            audit.analyze_frame(*args)


class FrozenReceiptAuditTests(unittest.TestCase):
    def setUp(self):
        # Reuse the real binder/evaluator/aggregator fixture, not mocked receipts.
        self.chain = aggregate_fixtures.AggregateEvaluationTests()
        self.chain.setUp()
        self.addCleanup(self.chain.doCleanups)
        self.root = self.chain.root
        self.aggregate_path = self.root/'aggregate.json'
        self.seal_aggregate()

    def seal_aggregate(self):
        self.aggregate_sha = dump(self.aggregate_path, self.chain.run_aggregate())

    def run_audit(self):
        return audit.audit(self.aggregate_path, self.aggregate_sha)

    def test_real_frozen_receipt_chain_is_read_only_and_never_calls_training_or_inference(self):
        before = {str(p): binding.sha(p) for p in self.root.rglob('*') if p.is_file()}
        with contextlib.ExitStack() as stack:
            for module, name in [(geometry, 'assign'), (geometry, 'relation_labels'),
                    (supervision, 'pack_targets'), (supervision, 'build'),
                    (prediction_runtime, 'replay'), (prediction_runtime, 'chunked_forward'),
                    (prediction_runtime, 'independent_forward'), (prediction_runtime, 'decode_complete')]:
                stack.enter_context(patch.object(module, name, side_effect=AssertionError('Forbidden call: ' + name)))
            result = self.run_audit()
        after = {str(p): binding.sha(p) for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(result['summary']['all']['counts']['GT'], 2)
        self.assertEqual(result['summary']['all']['counts']['selected_nodes'], 4)
        self.assertTrue(result['evaluation_only'])
        self.assertFalse(result['training_targets_written'])
        self.assertEqual((result['model_forward_calls'], result['decoder_calls']), (0, 0))
        self.assertEqual(result['summary']['training_overlap']['frames'], 2)
        self.assertEqual(result['summary']['no_old_G2_training_overlap']['frames'], 2)
        self.assertTrue(all(f['scores_sha256'] for f in result['frames']))

    def test_removed_feature_chunks_keep_sealed_evaluation_available(self):
        before = self.run_audit()
        self.chain.seal_cleanup()
        self.seal_aggregate()
        after = self.run_audit()
        self.assertEqual(before['summary'], after['summary'])
        self.assertTrue(all(f['numeric_edge_evidence']['state'] == 'previously_verified_then_removed'
                            for f in after['frames']))
        record = binding.read(self.chain.record_paths[0])
        index = binding.read(record['prediction_index'])
        Path(index['frames'][0]['scores']).unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_audit()

    def test_primary_receipts_can_audit_frames_outside_training_without_targets(self):
        training = ['pos1_f099']
        norm_path, reference_path, protocol_path = [self.root/name for name in
                                                  ('normalizer.json', 'reference.json', 'protocol.json')]
        norm = binding.read(norm_path)
        norm['training_keys'] = training
        norm_sha = dump(norm_path, norm)
        reference = binding.read(reference_path)
        reference.update(splits=dict(train=training), normalizer_sha256=norm_sha)
        reference_sha = dump(reference_path, reference)
        protocol = binding.read(protocol_path)
        protocol.update(training_frame_keys=training, run_kind='primary', normalizer_sha256=norm_sha,
                        reference_protocol_sha256=reference_sha)
        protocol_sha = dump(protocol_path, protocol)
        checkpoint = torch.load(self.chain.checkpoint, map_location='cpu', weights_only=True)
        checkpoint.update(training_frame_keys=training, normalizer_sha256=norm_sha, protocol_sha256=protocol_sha)
        torch.save(checkpoint, self.chain.checkpoint)
        checkpoint_sha = binding.sha(self.chain.checkpoint)
        completion_path = self.root/'completion.json'
        completion = binding.read(completion_path)
        completion.update(frames=1, checkpoint_sha256=checkpoint_sha)
        dump(completion_path, completion)
        for path in self.chain.record_paths:
            record = binding.read(path)
            index = binding.read(record['prediction_index'])
            index.update(trained_frame_keys=training, run_kind='primary', checkpoint_sha256=checkpoint_sha,
                         normalizer_sha256=norm_sha, protocol_sha256=protocol_sha,
                         reference_protocol_sha256=reference_sha)
            run = index['frames'][0]
            with np.load(run['scores'], allow_pickle=False) as source:
                arrays = {k: source[k] for k in source.files}
            arrays['checkpoint_sha256'] = checkpoint_sha
            np.savez_compressed(run['scores'], **arrays)
            run['scores_sha256'] = binding.sha(run['scores'])
            pred = binding.read(run['prediction'])
            pred['scores_sha256'] = run['scores_sha256']
            run['sha256'] = dump(Path(run['prediction']), pred)
            dump(Path(record['prediction_index']), index)
            self.chain.evaluate(Path(record['prediction_index']), Path(record['bindings']),
                                Path(record['metrics']), [record['key']])
            for name in ('prediction_index', 'bindings', 'metrics'):
                record[name + '_sha256'] = binding.sha(record[name])
            dump(path, record)
        self.chain.refresh()
        self.seal_aggregate()
        with patch.object(geometry, 'assign', side_effect=AssertionError('No heldout targets')), \
                patch.object(supervision, 'pack_targets', side_effect=AssertionError('No heldout targets')):
            result = self.run_audit()
        self.assertEqual(result['summary']['training_overlap']['frames'], 0)
        self.assertEqual(result['summary']['no_training_overlap']['frames'], 2)
        self.assertFalse(result['training_targets_written'])
        self.assertFalse(any(self.root.rglob('targets.npz')))

    def test_changed_scores_gt_and_policy_are_rejected(self):
        record = binding.read(self.chain.record_paths[0])
        index = binding.read(record['prediction_index'])
        for path in [Path(index['frames'][0]['scores']), self.chain.fixture.gt,
                     self.chain.fixture.policy/'effective_annotations.json']:
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b' ')
                with self.assertRaises(ValueError):
                    self.run_audit()
                path.write_bytes(original)

    def test_resealed_wrong_metrics_are_checked_by_original_evaluator(self):
        path = self.chain.record_paths[0]
        record = binding.read(path)
        metric = binding.read(record['metrics'])
        metric['frames'][0]['modes']['fixed18']['matched'] = 0
        record['metrics_sha256'] = dump(Path(record['metrics']), metric)
        dump(path, record)
        self.chain.refresh()
        forged = binding.read(self.aggregate_path)
        forged['evaluation_receipts_sha256'] = binding.sha(self.chain.receipts)
        self.aggregate_sha = dump(self.aggregate_path, forged)
        with self.assertRaisesRegex(ValueError, 'metrics differ'):
            self.run_audit()

    def test_aggregate_hash_scope_and_aggregate_totals_are_not_trusted(self):
        with self.assertRaisesRegex(ValueError, 'aggregate evaluation'):
            audit.audit(self.aggregate_path, '0' * 64)
        original = binding.read(self.aggregate_path)
        forged = deepcopy(original)
        forged['totals']['all']['fixed18']['matched'] = 999
        self.aggregate_sha = dump(self.aggregate_path, forged)
        with self.assertRaisesRegex(ValueError, 'Aggregate report differs'):
            self.run_audit()
        forged = dict(original, scope='all127_declared_frames')
        self.aggregate_sha = dump(self.aggregate_path, forged)
        with self.assertRaisesRegex(ValueError, 'declared127'):
            self.run_audit()

    def test_cleanup_must_be_sealed_by_aggregate(self):
        self.chain.seal_cleanup()
        with self.assertRaisesRegex(ValueError, 'evaluation receipt list'):
            self.run_audit()

    def test_cli_writes_only_new_audit_and_refuses_overwrite(self):
        output = self.root/'audit.json'
        argv = ['audit_g2_uncapped_stage_failures.py', '--aggregate', str(self.aggregate_path),
                '--aggregate-sha256', self.aggregate_sha, '--output', str(output)]
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
            audit.main()
        result = binding.read(output)
        self.assertEqual(result['schema'], 'g2_uncapped_stage_failure_audit_v1')
        self.assertFalse(any(self.root.rglob('targets.npz')))
        content = output.read_bytes()
        with patch.object(sys, 'argv', argv), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                audit.main()
        self.assertEqual(output.read_bytes(), content)


if __name__ == '__main__':
    unittest.main()
