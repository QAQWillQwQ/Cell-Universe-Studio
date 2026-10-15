"""Numeric labels preserve full SPD geometry, ambiguity and balanced weights."""
import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_g2_uncapped_supervision import pack_targets,validate_targets,write_npz,training_keys
from prepare_g2_recall_supervision import assign,relation_labels


def annotation(center,axes,name,unknown=False):
    return dict(xyz_raw=center,shape_tensor_raw=np.diag(np.square(axes)).tolist(),is_trash=False,explicit_unknown=unknown,source_row=1,original_row={'name':name})


class SupervisionTest(unittest.TestCase):
    def test_exact_legacy_assignment_with_rotated_shape(self):
        a=annotation([0,0,0],[10,5,2],'one');angle=.37;R=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
        a['shape_tensor_raw']=(R@np.diag([100,25,4])@R.T).tolist()
        gt=[a,annotation([16,0,0],[10,5,2],'two'),annotation([40,0,0],[3,3,3],'unknown',True)]
        points=np.array([[0,0,0],[8,0,0],[12,0,0],[40,0,0],[60,0,0],[0,4,0],[0,0,2.1]])
        edges=np.array([[0,5],[0,2],[0,1],[0,3],[0,4]])
        arrays,_=pack_targets(points,np.arange(len(points)),edges,gt,True);legacy=assign(points,gt,complete=True)
        for name,old in [('node_gt_owner','owner'),('node_target','target'),('node_weight','weight'),('normalized_radius','radius')]:self.assertEqual(arrays[name].tobytes(),legacy[old].tobytes())
        validate_targets(arrays);self.assertEqual(arrays['node_gt_owner'][3],-1);self.assertEqual(arrays['node_gt_owner'][4],0)
        self.assertTrue(np.array_equal(arrays['bag_indices'],np.concatenate([np.array(b,np.int64) for b in legacy['bags']])))

    def test_empty_bags_do_not_change_balancing(self):
        gt=[annotation([0,0,0],[2,2,2],'a'),annotation([100,0,0],[2,2,2],'empty')]
        arrays,_=pack_targets(np.array([[0,0,0],[1,0,0],[10,0,0]]),[4,3,2],[[0,1],[0,2]],gt,True)
        np.testing.assert_array_equal(arrays['bag_offsets'],[0,2,2]);np.testing.assert_array_equal(arrays['selection_weight'],[.25,.25,.5]);np.testing.assert_array_equal(arrays['relation_weight'],[1,0])

    def test_pair_weights_match_old_direct_formula(self):
        gt=[annotation([0,0,0],[2,2,2],'a'),annotation([10,0,0],[2,2,2],'b')]
        points=np.array([[0,0,0],[1,0,0],[10,0,0],[11,0,0],[30,0,0]])
        edges=np.array([[0,1],[2,3],[0,2],[0,3],[1,2],[0,4]])
        arrays,_=pack_targets(points,np.arange(5),edges,gt,True)
        np.testing.assert_array_equal(arrays['relation_weight'],np.array([.25,.25,1/6,1/6,1/6,0],np.float32))
        self.assertAlmostEqual(float(arrays['edge_weight'].sum()),2.);self.assertAlmostEqual(float(arrays['relation_weight'].sum()),1.)

    def test_partial_annotations_never_create_background(self):
        arrays,_=pack_targets(np.array([[0,0,0],[100,0,0]]),[0,1],[[0,1]],[annotation([0,0,0],[1,1,1],'a')],False)
        np.testing.assert_array_equal(arrays['node_gt_owner'],[1,-1]);self.assertEqual(arrays['selection_weight'][1],0)

    def test_npz_roundtrip_deterministic_and_no_pickle(self):
        arrays,_=pack_targets(np.array([[0,0,0],[10,0,0]]),[0,1],[[0,1]],[annotation([0,0,0],[1,1,1],'a')],True)
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a.npz',Path(tmp)/'b.npz';write_npz(a,arrays);write_npz(b,arrays);self.assertEqual(a.read_bytes(),b.read_bytes())
            with np.load(a,allow_pickle=False) as saved:
                validate_targets(saved)
                for key in arrays:self.assertEqual(arrays[key].tobytes(),saved[key].tobytes())


if __name__=='__main__':unittest.main()
