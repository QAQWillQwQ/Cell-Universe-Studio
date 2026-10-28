import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from test_hayes_replay import trace_folder, geometry, event
from celluniverse_napari_app.replay.hayes_replay import TraceIndex
from celluniverse_napari_app.replay.replay_review import GTReview, COLORS


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = trace_folder(self.root)
        a = geometry('cell_A'); a['source_candidate_ids']=['d0001_0000']
        final = geometry('cell_A', 11)
        extra = geometry('cell_B', 100)
        lineage = dict(coordinate_system=dict(order='xyz', units='raw_voxel'),
            frames=[dict(frame=1, cells=[a]), dict(frame=2, cells=[final, extra])],
            edges=[dict(from_frame=1, from_cell_id='cell_A', to_frame=2, to_cell_id='cell_A', kind='continuation')])
        (self.root/'lineage.json').write_text(json.dumps(lineage))
        manifest=json.loads(self.path.read_text())
        manifest['lineage_sha256']=hashlib.sha256((self.root/'lineage.json').read_bytes()).hexdigest()
        self.path.write_text(json.dumps(manifest))
        init=event(0); init.update(kind='initialization', proposed=[geometry('d0001_0000')], accepted=[a])
        trial=event(1,2)
        selected=event(2,2); selected.update(kind='decision',accepted=[final])
        rejected=event(3,2); rejected.update(kind='decision', decision='rejected', accepted=[], hypothesis_id='losing_option')
        birth=event(4,2,'cell_B');birth.update(kind='birth',accepted=[extra])
        self.events=[init,trial,selected,rejected,birth]
        (self.root/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in self.events))
        self.gt=self.root/'gt.csv'
        fields=['file','nodeId','x','y','z','aRadius','bRadius','cRadius','voxel_size_x','voxel_size_y','voxel_size_z']
        with self.gt.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for frame,x in [(1,10),(2,11)]:
                w.writerow(dict(file=f'SPIMA_t{frame:03}.tif',nodeId='GT_A',x=x,y=8,z=12,aRadius=3,bRadius=2,cRadius=4,voxel_size_x=1,voxel_size_y=1,voxel_size_z=4))
        self.trace=TraceIndex.load(self.path)

    def test_initial_candidate_selects_track_not_only_initialization(self):
        self.assertEqual(self.trace.canonical_cell('d0001_0000',1),'cell_A')
        self.assertEqual(self.trace.filter(None,'d0001_0000'),[0,1,2,3])

    def test_rejected_global_alternative_cannot_replace_final_decision(self):
        review=GTReview(self.trace,self.gt)
        self.assertEqual(review.decisions[(2,'cell_A')][0],2)
        self.assertEqual(review.results['gt_ellipsoid']['totals']['extra'],1)
        self.assertEqual(review.findings[0].frame,2)
        self.assertEqual(review.findings[0].event_index,4)
        self.assertEqual(review.event_color(self.events[1],'accepted'),COLORS['unverified'])
        self.assertEqual(review.event_color(self.events[2],'accepted'),COLORS['correct'])
        self.assertEqual(review.event_color(self.events[4],'accepted'),COLORS['wrong'])

    def test_changed_lineage_is_rejected_before_gt_coloring(self):
        (self.root/'lineage.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'verified lineage hash'):
            GTReview(self.trace,self.gt)

    def test_gt_comparison_never_modifies_recording(self):
        before={p:p.read_bytes() for p in self.root.iterdir() if p.is_file()}
        GTReview(self.trace,self.gt)
        self.assertEqual(before,{p:p.read_bytes() for p in before})
