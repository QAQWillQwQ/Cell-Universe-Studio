"""Optional real artifact regression; unit fixtures remain portable."""
import json
import unittest
from pathlib import Path
from celluniverse_napari_app.replay.hayes_replay import TraceIndex
from celluniverse_napari_app.replay.replay_review import GTReview

RUN = Path(__file__).resolve().parents[2] / 'C++/output/hayes_demo_20261012_verified'

@unittest.skipUnless((RUN / 'evaluation/evaluation.json').is_file(), 'sealed Pos1 artifact not available')
class SavedReviewTests(unittest.TestCase):
    def test_all_matching_modes_and_native_baseline_agree_with_sealed_report(self):
        expected = json.loads((RUN / 'evaluation/evaluation.json').read_text())
        if not Path(expected['gt_path']).is_file():
            self.skipTest('sealed GT not available')
        trace = TraceIndex.load(RUN / 'manifest.json')
        review = GTReview(trace, expected['gt_path'])
        for mode, value in expected['results'].items():
            self.assertEqual(review.results[mode]['totals'], value['totals'])
            self.assertEqual(review.results[mode]['lineage'], value['lineage'])
            for actual, old in zip(review.results[mode]['frames'], value['frames']):
                self.assertEqual(actual['extra_predictions'], old['extra_predictions'])
                self.assertEqual(actual['missing_gt'], old['missing_gt'])
                for a, b in zip(actual['pairs'], old['pairs']):
                    self.assertEqual(a['prediction'],b['prediction'])
                    self.assertEqual(a['gt'],b['gt'])
                    self.assertAlmostEqual(a['center_distance'],b['center_distance'],places=9)
            for frame in expected['brightness_baseline']['results'][mode]['frames']:
                baseline=review.baseline[frame['frame']][mode]
                for key in ('matched','missing','extra','ignored_prediction_count'):
                    self.assertEqual(baseline[key],frame[key])
        self.assertEqual(review.findings[0].frame,4)
        missing=next(f for f in review.findings if f.title=='Missing GT cell' and f.frame==4)
        self.assertEqual(trace.event(missing.event_index)['seq'],4135)
        self.assertEqual(trace.event(missing.event_index)['decision'],'accepted')
        self.assertEqual(len(trace.filter(None,'d0001_0008')),1151)

    def test_delayed_division_is_not_a_center_failure(self):
        expected = json.loads((RUN / 'evaluation/evaluation.json').read_text())
        if not Path(expected['gt_path']).is_file():
            self.skipTest('sealed GT not available')
        trace = TraceIndex.load(RUN / 'manifest.json')
        review = GTReview(trace, expected['gt_path'])
        self.assertEqual(review.states[(4, 'cell_00002')], 'wrong')
        for cell in ('cell_00014', 'cell_00015'):
            self.assertIn((5, cell), review.matched)
            self.assertEqual(review.states[(5, cell)], 'lineage')
