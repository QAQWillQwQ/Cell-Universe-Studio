"""Prevent duplicated or omitted frames from silently changing recall totals."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/evaluate_g2_recall_model.py'
SPEC = importlib.util.spec_from_file_location('recall_evaluation', SCRIPT)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


class EvaluationScopeTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.manifest = Path(self.directory.name) / 'inputs.json'
        self.write_manifest(['pos1_f001', 'pos2_f001'])

    def write_manifest(self, keys):
        self.manifest.write_text(json.dumps({'frames': [{'key': k} for k in keys]}))

    def receipt(self, keys):
        return {'manifest': str(self.manifest),
                'manifest_sha256': hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
                'frames': [{'key': k} for k in keys]}

    def test_complete_scope_accepts_arbitrary_order(self):
        result = evaluation.verified_frame_scope(self.receipt(['pos2_f001', 'pos1_f001']))
        self.assertEqual(result['mode'], 'all_input_frames')
        self.assertEqual(result['expected_frame_count'], 2)
        self.assertEqual(result['evaluated_frame_keys'], result['expected_frame_keys'])

    def test_duplicate_predictions_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate frame keys in prediction'):
            evaluation.verified_frame_scope(self.receipt(['pos1_f001', 'pos1_f001']))

    def test_missing_frame_rejected_by_default(self):
        with self.assertRaisesRegex(ValueError, 'missing='):
            evaluation.verified_frame_scope(self.receipt(['pos1_f001']))

    def test_unexpected_frame_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unexpected='):
            evaluation.verified_frame_scope(self.receipt(['pos1_f001', 'pos2_f001', 'pos9_f001']))

    def test_duplicate_raw_keys_rejected(self):
        self.write_manifest(['pos1_f001', 'pos1_f001'])
        with self.assertRaisesRegex(ValueError, 'duplicate frame keys in raw'):
            evaluation.verified_frame_scope(self.receipt(['pos1_f001']))

    def test_changed_manifest_rejected(self):
        receipt = self.receipt(['pos1_f001', 'pos2_f001'])
        self.write_manifest(['pos1_f001'])
        with self.assertRaisesRegex(ValueError, 'manifest changed'):
            evaluation.verified_frame_scope(receipt)

    def test_subset_requires_exact_declared_keys(self):
        receipt = self.receipt(['pos1_f001'])
        result = evaluation.verified_frame_scope(receipt, ['pos1_f001'])
        self.assertEqual(result['mode'], 'explicit_subset')
        self.assertEqual(result['evaluated_frame_count'], 1)
        with self.assertRaisesRegex(ValueError, 'scope mismatch'):
            evaluation.verified_frame_scope(receipt, ['pos2_f001'])

    def test_invalid_requested_keys_rejected(self):
        receipt = self.receipt(['pos1_f001'])
        for keys in ([], ['pos1_f001', 'pos1_f001'], ['pos9_f001']):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                evaluation.verified_frame_scope(receipt, keys)

    def test_empty_manifest_or_predictions_rejected(self):
        with self.assertRaises(ValueError):
            evaluation.verified_frame_scope(self.receipt([]))
        self.write_manifest([])
        with self.assertRaises(ValueError):
            evaluation.verified_frame_scope(self.receipt(['pos1_f001']))

    def document(self, key):
        path = Path(self.directory.name) / 'prediction.json'
        path.write_text(json.dumps({'key': key, 'groups': []}))
        return {'key': key, 'prediction': str(path),
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

    def test_duplicate_document_rejected(self):
        run = self.document('pos1_f001')
        seen = set()
        evaluation.verified_prediction_document(run, seen)
        with self.assertRaisesRegex(ValueError, 'Duplicate frame key in prediction documents'):
            evaluation.verified_prediction_document(run, seen)

    def test_document_key_mismatch_rejected(self):
        run = self.document('pos1_f001')
        run['key'] = 'pos2_f001'
        with self.assertRaisesRegex(ValueError, 'document key differs'):
            evaluation.verified_prediction_document(run, set())

    def test_changed_document_rejected(self):
        run = self.document('pos1_f001')
        Path(run['prediction']).write_text(json.dumps({'key': 'pos2_f001', 'groups': []}))
        with self.assertRaisesRegex(ValueError, 'document changed'):
            evaluation.verified_prediction_document(run, set())


if __name__ == '__main__':
    unittest.main()
