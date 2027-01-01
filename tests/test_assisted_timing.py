import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from celluniverse_napari_app.runtime.assisted_timing import AssistedTimingReader


class AssistedTimingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.reader=AssistedTimingReader()
    def tearDown(self):self.tmp.cleanup()
    def write(self,name,value):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    def frame(self,status='complete',**extra):
        return dict(frame=2,status=status,completed=status=='complete',compute_seconds=12.,observed_unix=100,current_stage_seconds=3.,active_component='perturbation',timing_complete=status=='complete',components=[dict(key='perturbation',exclusive_seconds=2.,inclusive_seconds=4.,calls=2,status='running' if status=='running' else 'completed')],**extra)
    def test_missing_legacy_times_and_zero_prediction_seed_are_distinct(self):
        self.assertFalse(self.reader.collect(self.root,{},now=100)['available'])
        self.write('session.json',dict(config=dict(initial_accepted_csv='seed.csv',start=80,end=80),created_unix=10))
        result=self.reader.collect(self.root,dict(state='completed',updated_unix=20),now=100)
        self.assertEqual(result['total_compute_seconds'],0.)
        self.assertEqual(result['total_elapsed_seconds'],10.)
    def test_cached_history_not_reparsed_and_review_wait_never_added_to_compute(self):
        self.write('timing/index.json',dict(frames=[self.frame()],review_wait_seconds=5,review_request_ids=[]))
        self.write('session.json',dict(created_unix=0))
        status=dict(state='needs_review',request=dict(request_id='r',created_unix=90))
        result=self.reader.collect(self.root,status,now=100)
        self.assertEqual(result['total_compute_seconds'],12)
        self.assertEqual(result['total_review_wait_seconds'],15)
        with patch.object(Path,'read_text',side_effect=AssertionError('Should use unchanged cache')):
            result=self.reader.collect(self.root,status,now=101)
        self.assertEqual(result['total_review_wait_seconds'],16)
        self.assertEqual(result['total_compute_seconds'],12)
    def test_accepted_pending_request_wait_is_not_counted_twice(self):
        self.write('timing/index.json',dict(frames=[self.frame()],review_wait_seconds=10,review_request_ids=['r']))
        result=self.reader.collect(self.root,dict(state='needs_review',request=dict(request_id='r',created_unix=90)),now=101)
        self.assertEqual(result['total_review_wait_seconds'],10)
    def test_current_clock_advances_only_with_fresh_worker_heartbeat(self):
        self.write('timing/current.json',self.frame(status='running'))
        result=self.reader.collect(self.root,dict(state='running',frame=2,updated_unix=101),now=103)
        self.assertEqual(result['current_frame_seconds'],15)
        self.assertEqual(result['current_stage_seconds'],6)
        self.assertEqual(result['components'][0]['exclusive_seconds'],2)
        stale=self.reader.collect(self.root,dict(state='running',frame=2,updated_unix=101),now=120)
        self.assertTrue(stale['heartbeat_stale']);self.assertEqual(stale['current_frame_seconds'],12)
    def test_failure_freezes_clock_and_marks_active_component_failed(self):
        self.write('timing/current.json',self.frame(status='running'))
        result=self.reader.collect(self.root,dict(state='failed',frame=2,updated_unix=103),now=300)
        self.assertIsNone(result['active_component']);self.assertEqual(result['current_frame_seconds'],12)
        self.assertEqual(result['components'][0]['status'],'failed')

    def test_reopening_paused_run_keeps_the_checkpoint_time(self):
        self.write('session.json', dict(created_unix=100))
        status = dict(state='paused', frame=91, updated_unix=543.25)
        for now in (544, 1800):
            result = self.reader.collect(self.root, status, now=now)
            self.assertEqual(result['total_elapsed_seconds'], 443.25)
            self.assertIsNone(result['active_component'])

    def test_component_solver_failure_in_completed_frame_is_only_a_call_count(self):
        frame = self.frame()
        frame['components'][0].update(key='scene_review', status='failed', failures=1)
        self.write('timing/index.json', dict(frames=[frame]))
        result = self.reader.collect(self.root, dict(state='running', frame=3))
        for row in (result['frames'][0]['components'][0], result['components'][0]):
            self.assertEqual((row['status'], row['failures']), ('completed', 1))

if __name__=='__main__':unittest.main()
