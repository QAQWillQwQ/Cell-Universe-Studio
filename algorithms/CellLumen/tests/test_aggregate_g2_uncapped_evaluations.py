"""Sealed frame metrics retain identity and model scope across cache cleanup."""
from copy import deepcopy
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import aggregate_g2_uncapped_evaluations as aggregate
import bind_g2_uncapped_evaluation as binder
import evaluate_g2_recall_model as evaluator
import test_bind_g2_uncapped_evaluation as binding_tests
from test_g2_uncapped_prediction import checkpoint_fixture
dump = binding_tests.dump


class AggregateEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = binding_tests.BindingFixture()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        self.root, self.keys = f.root, f.keys
        manifest = binder.read(f.manifest)
        norm = dict(training_keys=self.keys, statistics={})
        _, cp, protocol, reference = checkpoint_fixture(self.root, manifest, norm, 'g2')
        cp['training_frame_keys'] = protocol['training_frame_keys'] = self.keys
        cp['protocol_sha256'] = dump(self.root/'protocol.json', protocol)
        self.checkpoint = self.root/'epoch_001.pt'
        torch.save(cp, self.checkpoint)
        checkpoint_sha = binder.sha(self.checkpoint)
        dump(self.root/'completion.json', dict(status='completed', checkpoint=str(self.checkpoint),
            checkpoint_sha256=checkpoint_sha, completed_epochs=1, frames=2, denied_reads=[]))
        receipt = binder.read(f.index)
        for name, path in [('checkpoint', self.checkpoint), ('normalizer', self.root/'normalizer.json'),
                           ('protocol', self.root/'protocol.json'), ('reference_protocol', self.root/'reference.json')]:
            receipt[name] = str(path)
            receipt[name+'_sha256'] = binder.sha(path)
        receipt.update(trained_frame_keys=self.keys, model_epoch=1, run_kind='benchmark')
        for run in receipt['frames']:
            with np.load(run['scores'], allow_pickle=False) as z:
                values = {k: z[k] for k in z.files}
            values['checkpoint_sha256'] = checkpoint_sha
            np.savez_compressed(run['scores'], **values)
            run['scores_sha256'] = binder.sha(run['scores'])
            pred = binder.read(run['prediction'])
            pred['scores_sha256'] = run['scores_sha256']
            run['sha256'] = dump(Path(run['prediction']), pred)
        dump(f.index, receipt)
        self.combined_metrics = self.evaluate(f.index, self.root/'combined_bindings.json', self.root/'combined_metrics.json')
        self.record_paths = []
        for key in self.keys:
            current = deepcopy(receipt)
            current['frames'] = [r for r in receipt['frames'] if r['key'] == key]
            current['selected_keys'] = [key]
            index = self.root/(key+'_index.json')
            bound = self.root/(key+'_binding.json')
            metrics = self.root/(key+'_metrics.json')
            dump(index, current)
            self.evaluate(index, bound, metrics, [key])
            record = dict(schema='g2_uncapped_frame_evaluation_v1', status='completed', key=key)
            for name, path in [('prediction_index', index), ('bindings', bound), ('metrics', metrics)]:
                record[name], record[name+'_sha256'] = str(path), binder.sha(path)
            record_path = self.root/(key+'_evaluation.json')
            dump(record_path, record)
            self.record_paths.append(record_path)
        self.receipts = self.root/'evaluations.json'
        self.refresh()

    def evaluate(self, index, bound, output, keys=None):
        f = self.fixture
        result = binder.bind(index, binder.sha(index), f.old, binder.sha(f.old),
                             f.policy_receipt, binder.sha(f.policy_receipt), keys)
        dump(bound, result)
        argv = ['evaluate_g2_recall_model.py', '--predictions', str(index),
                '--inventory', str(f.policy/'effective_annotations.json'), '--bindings', str(bound),
                '--annotation-policy-receipt', str(f.policy_receipt), '--output', str(output)]
        if keys:
            argv += ['--keys', *keys]
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
            evaluator.main()
        return binder.read(output)

    def refresh(self):
        dump(self.receipts, dict(schema='g2_uncapped_evaluation_receipts_v1', status='completed',
            expected_keys=self.keys, records=[dict(path=str(p), sha256=binder.sha(p)) for p in self.record_paths]))

    def run_aggregate(self, diagnostic=True):
        return aggregate.aggregate(self.receipts, binder.sha(self.receipts), self.root/'reference.json',
            binder.sha(self.root/'reference.json'), self.fixture.manifest, binder.sha(self.fixture.manifest),
            self.checkpoint, binder.sha(self.checkpoint), self.keys if diagnostic else None)

    def test_totals_and_frame_results_equal_unchanged_evaluator(self):
        result = self.run_aggregate()
        self.assertEqual(result['frames'], self.combined_metrics['frames'])
        self.assertEqual(result['totals'], self.combined_metrics['totals'])
        self.assertEqual(result['scope'], 'explicit_diagnostic_subset')
        self.assertTrue(all(e['numeric_edge_evidence']['state'] == 'currently_verified' for e in result['frame_evidence']))

    def test_missing_duplicate_and_unexpected_scope_rejected(self):
        document = binder.read(self.receipts)
        for records in (document['records'][:1], document['records']+[document['records'][0]]):
            with self.subTest(records=len(records)):
                dump(self.receipts, dict(document, records=records))
                with self.assertRaisesRegex(ValueError, 'Missing|Duplicate'):
                    self.run_aggregate()
        dump(self.receipts, dict(document, expected_keys=[self.keys[0]]))
        with self.assertRaisesRegex(ValueError, 'scope'):
            self.run_aggregate()

    def test_model_mixture_rejected_even_if_receipt_is_resealed(self):
        record = binder.read(self.record_paths[0])
        prediction = binder.read(record['prediction_index'])
        prediction['checkpoint_sha256'] = 'a'*64
        record['prediction_index_sha256'] = dump(Path(record['prediction_index']), prediction)
        dump(self.record_paths[0], record)
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'Mixed model'):
            self.run_aggregate()

    def test_noncompleted_model_and_full_scope_claim_rejected(self):
        with self.assertRaisesRegex(ValueError, 'declared127'):
            self.run_aggregate(diagnostic=False)
        completion = binder.read(self.root/'completion.json')
        dump(self.root/'completion.json', dict(completion, status='running'))
        with self.assertRaisesRegex(ValueError, 'not completed'):
            self.run_aggregate()

    def test_changed_metrics_and_gt_sources_rejected(self):
        metric_path = Path(binder.read(self.record_paths[0])['metrics'])
        original = metric_path.read_bytes()
        metric_path.write_bytes(original+b' ')
        with self.assertRaisesRegex(ValueError, 'metrics'):
            self.run_aggregate()
        metric_path.write_bytes(original)
        self.fixture.gt.write_text('different annotation data')
        with self.assertRaisesRegex(ValueError, 'GT source'):
            self.run_aggregate()

    def test_resealed_metrics_cannot_change_counts(self):
        record = binder.read(self.record_paths[0])
        metric = binder.read(record['metrics'])
        metric['frames'][0]['modes']['fixed18']['matched'] = 0
        record['metrics_sha256'] = dump(Path(record['metrics']), metric)
        dump(self.record_paths[0], record)
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'metrics differ'):
            self.run_aggregate()

    def seal_cleanup(self):
        entry = self.fixture.entry
        store = binder.read(entry['edge_store'])
        chunks = [dict(path=str(Path(entry['edge_store']).parent/c['file']), sha256=c['encoded_sha256'])
                  for c in store['chunks']]
        for row in chunks:
            Path(row['path']).unlink()
        for path in self.record_paths:
            record = binder.read(path)
            prediction = binder.read(record['prediction_index'])
            run = prediction['frames'][0]
            sealed = {str(Path(record[k]).resolve()): record[k+'_sha256']
                      for k in ('prediction_index', 'bindings', 'metrics')}
            sealed.update({str(Path(run['prediction']).resolve()): run['sha256'],
                           str(Path(run['scores']).resolve()): run['scores_sha256']})
            cleanup = dict(schema='g2_uncapped_edge_cache_cleanup_v1', status='completed', key=record['key'],
                edge_store=entry['edge_store'], edge_store_sha256=entry['edge_sha256'],
                removed_chunks=chunks, sealed_artifacts=sealed)
            cleanup_path = self.root/(record['key']+'_cleanup.json')
            record['edge_cleanup_receipt'] = str(cleanup_path)
            record['edge_cleanup_receipt_sha256'] = dump(cleanup_path, cleanup)
            dump(path, record)
        self.refresh()

    def test_cleanup_preserves_exact_metrics_without_claiming_current_verification(self):
        before = self.run_aggregate()
        self.seal_cleanup()
        after = self.run_aggregate()
        self.assertEqual(after['totals'], before['totals'])
        self.assertEqual(after['frames'], before['frames'])
        self.assertTrue(all(e['numeric_edge_evidence']['state'] == 'previously_verified_then_removed'
                            for e in after['frame_evidence']))

    def test_unrecorded_or_wrong_cleanup_rejected(self):
        self.seal_cleanup()
        path = self.record_paths[0]
        record = binder.read(path)
        original = deepcopy(record)
        del record['edge_cleanup_receipt']
        dump(path, record)
        self.refresh()
        with self.assertRaises(FileNotFoundError):
            self.run_aggregate()
        cleanup = binder.read(original['edge_cleanup_receipt'])
        cleanup['removed_chunks'][0]['sha256'] = '0'*64
        original['edge_cleanup_receipt_sha256'] = dump(Path(original['edge_cleanup_receipt']), cleanup)
        dump(path, original)
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'edge cleanup'):
            self.run_aggregate()


if __name__ == '__main__':
    unittest.main()
