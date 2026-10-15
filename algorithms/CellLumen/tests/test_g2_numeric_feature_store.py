"""Research graph storage must preserve every float32 bit and reject damage."""
import copy,csv,gzip,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from g2_numeric_feature_store import write_feature_store,iter_feature_chunks,load_graph,sha


class NumericFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.values=np.array([[0.,-0.,np.nextafter(np.float32(0),np.float32(1))],[np.finfo(np.float32).max,np.finfo(np.float32).tiny,-np.finfo(np.float32).max],[1.,-1.,1/3]],np.float32)

    def tearDown(self):self.tmp.cleanup()

    def store(self):return write_feature_store(self.values,self.root/'edge',['a','b','c'],chunk_rows=2)

    def test_all_float32_bits_roundtrip(self):
        path,_=self.store();value=np.concatenate([chunk for _,chunk in iter_feature_chunks(path)])
        self.assertEqual(value.tobytes(),self.values.tobytes())

    def test_encoded_corruption_is_rejected(self):
        path,record=self.store();part=path.parent/record['chunks'][0]['file'];data=bytearray(part.read_bytes());data[len(data)//2]^=1;part.write_bytes(data)
        with self.assertRaisesRegex(ValueError,'Encoded feature chunk changed'):list(iter_feature_chunks(path))

    def test_missing_chunk_is_rejected(self):
        path,record=self.store();record['chunks']=record['chunks'][1:];path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,'Missing, repeated or out-of-order'):list(iter_feature_chunks(path))

    def test_no_implicit_float64_quantization(self):
        with self.assertRaisesRegex(ValueError,'float32'):write_feature_store(self.values.astype(np.float64),self.root/'edge',['a','b','c'])

    def test_graph_loader_preserves_row_order(self):
        nodes=np.arange(81,dtype=np.float32).reshape(3,27);endpoints=np.array([[0,2],[0,1],[1,2]],np.int64)
        node=self.root/'nodes.npy';ep=self.root/'endpoints.npy';metadata=self.root/'nodes.csv.gz'
        np.save(node,nodes);np.save(ep,endpoints)
        with gzip.open(metadata,'wt',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['candidate_id','x','y','z','is_original','original_row_1based']);writer.writerows([[7,1,2,3,1,1],[3,4,5,6,0,-1],[9,7,8,9,1,2]])
        edges=np.tile(self.values,(1,52)).astype(np.float32);names=[str(i) for i in range(156)]
        store,_=write_feature_store(edges,self.root/'edge',names,2)
        entry=dict(storage_format='g2_lossless_numeric_graph_v1',node_csv=str(metadata),node_sha256=sha(metadata),node_features_npy=str(node),node_features_sha256=sha(node),edge_endpoints_npy=str(ep),edge_endpoints_sha256=sha(ep),edge_store=str(store),edge_sha256=sha(store),candidates=3,edges=3,node_feature_names=[str(i) for i in range(27)],edge_feature_names=names,frame_features=[0.]*19)
        graph=load_graph(entry,self.root/'scratch.npy')
        self.assertEqual(graph['node_features'].tobytes(),nodes.tobytes());self.assertEqual(graph['edge_features'].tobytes(),edges.tobytes())
        np.testing.assert_array_equal(graph['edge_endpoints'],endpoints);np.testing.assert_array_equal(graph['candidate_ids'],[7,3,9]);np.testing.assert_array_equal(graph['original_row_1based'],[1,-1,2])
        graph['edge_features']._mmap.close()


if __name__=='__main__':unittest.main()
