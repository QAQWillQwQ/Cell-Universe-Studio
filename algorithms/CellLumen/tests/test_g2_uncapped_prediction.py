"""Whole-graph replay parity, identity binding and image-only read isolation."""
from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0, str(SCRIPTS))
from predict_g2_uncapped_model import (ARCHITECTURE, HEADS, RUNTIME, ImageReadGuard,
    chunked_forward, decode_complete, independent_forward, load_numeric,
    normalize, replay, sha, validate_checkpoint, validate_manifest,
    verify_bound_sources, write_json)
sys.path.insert(0, str(RUNTIME))
from cell_lumen_selection_v2.model import SelectionModel
from g2_proposal_context_ablation import ProposalContextAblation, variant_metadata
from g2_numeric_feature_store import write_feature_store
from evaluate_g2_recall_model import verified_frame_scope, verified_prediction_document


def names():
    # Literal metadata are sufficient for synthetic shape/order checks. Actual
    # replay additionally binds feature names to the trained protocol.
    return {kind: ['f_'+kind+'_'+str(i) for i in range(count)]
            for kind, count in [('node', 27), ('frame', 19), ('edge', 156)]}


def fixture(directory):
    rng = np.random.default_rng(92)
    nodes = rng.normal(size=(13, 27)).astype(np.float32)
    context = rng.normal(size=19).astype(np.float32)
    endpoints = np.array([[i, j] for i in range(13) for j in range(i+1, 13) if (i+j)%3], np.int64)
    edges = rng.normal(size=(len(endpoints), 156)).astype(np.float32)
    feature_names = names()
    np.save(directory/'nodes.npy', nodes)
    np.save(directory/'endpoints.npy', endpoints)
    store, spec = write_feature_store(edges, directory/'edges', feature_names['edge'], chunk_rows=7)
    rows = [dict(candidate_id=100+i, x=str(i), y=str(i%3), z='0', is_original=int(i==0),
                 original_row_1based=int(i==0)) for i in range(13)]
    with gzip.open(directory/'nodes.csv.gz', 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    baseline = [{'x': '0', 'y': '0', 'z': '0'}]
    with (directory/'baseline.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(baseline[0])); writer.writeheader(); writer.writerows(baseline)
    (directory/'raw.tif').write_bytes(b'synthetic raw identity only; no raw image parsing in replay')
    entry = dict(storage_format='g2_lossless_numeric_graph_v1', key='pos0_f001', candidates=len(nodes),
                 edges=len(edges), node_feature_names=feature_names['node'], edge_feature_names=feature_names['edge'],
                 frame_features=context.tolist(), edge_array_sha256=spec['array_sha256'])
    for field, filename, digest in [('node_csv','nodes.csv.gz','node_sha256'),
            ('node_features_npy','nodes.npy','node_features_sha256'),
            ('edge_endpoints_npy','endpoints.npy','edge_endpoints_sha256'),
            ('edge_store','edges/store.json','edge_sha256'),
            ('current_baseline_csv','baseline.csv','current_baseline_sha256'),('raw','raw.tif','raw_sha256')]:
        entry[field] = str(directory/filename); entry[digest] = sha(directory/filename)
    norm = dict(training_keys=['pos0_f001', 'pos1_f001'], statistics={
        kind+'_features': dict(mean=(rng.normal(size=count)*.2).tolist(), scale=rng.uniform(.7, 1.7, count).tolist())
        for kind, count in [('node',27),('frame',19),('edge',156)]})
    manifest = dict(status='completed', no_gt_inputs=True, gt_annotation_reads=0, frames=[entry],
                    selected_keys=[entry['key']], expected_frames=1, completed_frames=1, feature_names=feature_names)
    return entry, norm, manifest, rows, baseline, nodes, context, edges, endpoints


def checkpoint_fixture(directory, manifest, norm, variant):
    torch.manual_seed(67)
    model = (SelectionModel if variant == 'g2' else ProposalContextAblation)(**ARCHITECTURE).eval()
    norm_path = directory/'normalizer.json'
    manifest_path = directory/'images.json'
    norm_sha = write_json(norm_path, norm); write_json(manifest_path, manifest)
    reference = dict(splits=dict(train=norm['training_keys']), normalizer_sha256=norm_sha,
                     feature_names=manifest['feature_names'])
    reference_path = directory/'reference.json'; reference_sha = write_json(reference_path, reference)
    bound = [RUNTIME/'cell_lumen_selection_v2/model.py', RUNTIME/'cell_lumen_selection_v2/decode.py',
             SCRIPTS/'g2_numeric_feature_store.py', SCRIPTS/'g2_proposal_context_ablation.py']
    protocol = dict(schema='g2_uncapped_training_v1', architecture=ARCHITECTURE,
                    model_variant=variant, feature_names=manifest['feature_names'], training_frame_keys=['pos0_f001'],
                    source_hashes={str(p):sha(p) for p in bound}, normalizer_sha256=norm_sha,
                    reference_protocol=str(reference_path), reference_protocol_sha256=reference_sha,
                    run_kind='benchmark', planned_epochs=1, decoder_changed=False, production_eligible=False)
    cp = dict(schema='g2_uncapped_recall_checkpoint_v1', state_dict=model.state_dict(),
              **{k:protocol[k] for k in ('architecture','model_variant','feature_names','training_frame_keys',
                                       'source_hashes','normalizer_sha256')},
              next_epoch=2, next_frame_index=0, permutation=[], epoch_losses=[], history=[dict(epoch=1)],
              production_eligible=False)
    if variant != 'g2':
        for document in (cp, protocol):
            document.update(variant_metadata=variant_metadata(),
                            variant_source_sha256=sha(SCRIPTS/'g2_proposal_context_ablation.py'))
    cp['protocol_sha256'] = write_json(directory/'protocol.json', protocol)
    torch.save(cp, directory/'epoch_001.pt')
    return model, cp, protocol, reference


def canonical_groups(groups):
    return sorted((tuple(sorted(g['candidate_ids'])), g['representative_candidate_id'],
                   tuple(round(g[k], 12) for k in 'xyz')) for g in groups)


class UncappedPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_full_score_and_decode_parity_both_architectures(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry, norm, manifest, rows, baseline, nodes, context, edges, endpoints = fixture(Path(tmp))
            data = load_numeric(entry, manifest['feature_names'], norm, Path(tmp)/'scratch.npy')
            np.testing.assert_array_equal(data['edge_features'], normalize(edges, 'edge_features', norm))
            x = torch.from_numpy(data['node_features']); c = torch.from_numpy(data['frame_features'])
            ep = torch.from_numpy(endpoints)
            for variant in ('g2', 'proposal_context_ablation_v1'):
                torch.manual_seed(67)
                model = (SelectionModel if variant=='g2' else ProposalContextAblation)(**ARCHITECTURE).eval()
                with torch.inference_mode():
                    direct = {k:v.numpy() for k,v in model(x,c,torch.tensor(np.array(data['edge_features'])),ep).items()}
                direct_groups = decode_complete(rows, direct, endpoints, baseline)
                self.assertGreater(len(direct_groups[0]), 0)
                for chunk in (1,7,4096):
                    function = chunked_forward if variant=='g2' else independent_forward
                    actual = {k:v.numpy() for k,v in function(model,x,c,data['edge_features'],ep,chunk).items()}
                    for name in HEADS:
                        np.testing.assert_allclose(actual[name], direct[name], rtol=1e-5, atol=5e-6)
                        np.testing.assert_array_equal(actual[name]>0, direct[name]>0)
                    decoded = decode_complete(rows, actual, endpoints, baseline)
                    self.assertEqual(decoded[0], direct_groups[0]); self.assertEqual(decoded[2], direct_groups[2])
            data['edge_features']._mmap.close()

    def test_joint_node_reordering_preserves_identity_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry,norm,manifest,rows,baseline,nodes,context,edges,endpoints = fixture(Path(tmp))
            x=torch.from_numpy(normalize(nodes,'node_features',norm)); c=torch.from_numpy(normalize(context,'frame_features',norm))
            edge=normalize(edges,'edge_features',norm); perm=np.random.default_rng(3).permutation(len(nodes)); inverse=np.argsort(perm)
            for cls,forward in [(SelectionModel,chunked_forward),(ProposalContextAblation,independent_forward)]:
                torch.manual_seed(67); model=cls(**ARCHITECTURE).eval()
                first={k:v.numpy() for k,v in forward(model,x,c,edge,torch.from_numpy(endpoints),5).items()}
                reordered=inverse[endpoints]
                other={k:v.numpy() for k,v in forward(model,x[perm],c,edge,torch.from_numpy(reordered),5).items()}
                for key in HEADS:
                    np.testing.assert_allclose(first[key], other[key][inverse] if key in HEADS[:4] else other[key],rtol=1e-5,atol=5e-6)
                g1=decode_complete(rows,first,endpoints,baseline)[0]
                g2=decode_complete([rows[i] for i in perm],other,reordered,baseline)[0]
                self.assertEqual(canonical_groups(g1),canonical_groups(g2))

    def test_file_and_feature_reordering_tampering_rejected(self):
        for kind in ('metadata','endpoints','features','chunk','canonical'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                directory=Path(tmp); entry,norm,manifest,*_=fixture(directory)
                if kind=='metadata':
                    with gzip.open(entry['node_csv'],'rt') as stream: lines=stream.readlines()
                    with gzip.open(entry['node_csv'],'wt') as stream: stream.writelines(lines[:1]+lines[:0:-1])
                elif kind=='endpoints':
                    np.save(entry['edge_endpoints_npy'],np.load(entry['edge_endpoints_npy'])[::-1])
                elif kind=='features':
                    entry['node_feature_names']=entry['node_feature_names'][::-1]
                elif kind=='canonical': entry['edge_array_sha256']='0'*64
                else:
                    chunk=directory/'edges/000000000.f32.zlib'; chunk.write_bytes(chunk.read_bytes()[:-1]+b'x')
                with self.assertRaises(ValueError):load_numeric(entry,manifest['feature_names'],norm,directory/'scratch.npy')

    def test_checkpoint_boundary_scope_normalizer_and_sources_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp); _,norm,manifest,*_=fixture(directory)
            _,cp,protocol,reference=checkpoint_fixture(directory,manifest,norm,'proposal_context_ablation_v1')
            def validate(saved=cp, plan=protocol, kind='benchmark'):
                return validate_checkpoint(saved,plan,reference,norm,manifest,sha(directory/'protocol.json'),
                    sha(directory/'normalizer.json'),sha(directory/'reference.json'),kind)
            self.assertEqual(validate(),1) # One benchmark key, two normalization keys is intentional.
            for field,value in [('next_frame_index',1),('next_epoch',3),('normalizer_sha256','0'*64),
                                ('training_frame_keys',['pos8_f001']),('protocol_sha256','0'*64),('schema','old')]:
                changed=deepcopy(cp); changed[field]=value
                with self.subTest(field=field),self.assertRaises(ValueError):validate(changed)
            with self.assertRaises(ValueError):validate(kind='primary')
            changed=deepcopy(cp); changed['source_hashes'][str(RUNTIME/'cell_lumen_selection_v2/decode.py')]='0'*64
            with self.assertRaises(ValueError):verify_bound_sources(changed,RUNTIME)

    def test_partial_scope_and_annotation_fields_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,_,manifest,*_=fixture(Path(tmp)); validate_manifest(manifest,['pos0_f001'])
            for field,value in [('status','running'),('expected_frames',2),('selected_keys',['pos0_f002']),('no_gt_inputs',False)]:
                changed=deepcopy(manifest);changed[field]=value
                with self.assertRaises(ValueError):validate_manifest(changed)
            changed=deepcopy(manifest);changed['frames'][0]['targets_npz']='not allowed'
            with self.assertRaises(ValueError):validate_manifest(changed)
            with self.assertRaises(ValueError):validate_manifest(manifest,['pos0_f002'])

    def test_zlib_and_gt_reads_need_explicit_allowlist(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp); allowed=directory/'allowed.zlib'; forbidden=directory/'targets.npz'
            allowed.write_bytes(b'ok');forbidden.write_bytes(b'GT must not enter inference')
            with ImageReadGuard([allowed]) as guard:
                self.assertEqual(allowed.read_bytes(),b'ok')
                with self.assertRaises(RuntimeError):forbidden.read_bytes()
            self.assertEqual(guard.reads,{str(allowed.resolve())});self.assertEqual(guard.denied,[str(forbidden.resolve())])
            with ImageReadGuard([]):
                with self.assertRaises(RuntimeError):allowed.read_bytes()

    def test_empty_selection_keeps_provenance_validation(self):
        rows=[dict(candidate_id=1,x='0',y='0',z='0',is_original=1,original_row_1based=1)]
        scores=dict(selection=np.array([-1.],np.float32),affinity=np.empty(0,np.float32),ownership=np.empty(0,np.float32))
        baseline=[dict(x='0',y='0',z='0')]; endpoints=np.empty((0,2),np.int64)
        groups,rejected,stats=decode_complete(rows,scores,endpoints,baseline)
        self.assertEqual(groups,[]);self.assertEqual(rejected[0]['candidate_id'],1);self.assertTrue(stats['empty_selection'])
        rows[0]['x']='1'
        with self.assertRaises(ValueError):decode_complete(rows,scores,endpoints,baseline)

    def test_synthetic_cli_receipt_compatible_with_evaluator(self):
        for variant in ('g2','proposal_context_ablation_v1'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                directory=Path(tmp); entry,norm,manifest,*_=fixture(directory)
                checkpoint_fixture(directory,manifest,norm,variant)
                args=SimpleNamespace(manifest=directory/'images.json',checkpoint=directory/'epoch_001.pt',
                    normalizer=directory/'normalizer.json',protocol=None,output=directory/'predictions',
                    runtime=RUNTIME,run_kind='benchmark',keys=['pos0_f001'],edge_chunk_rows=5)
                receipt=replay(args)
                self.assertEqual(receipt['model_epoch'],1);self.assertTrue(receipt['training_keys_verified'])
                self.assertEqual(receipt['gt_reads'],0);self.assertEqual(receipt['denied_reads'],[])
                self.assertEqual(verified_frame_scope(receipt)['evaluated_frame_count'],1)
                prediction=verified_prediction_document(receipt['frames'][0],set())
                self.assertEqual(prediction['candidates'],entry['candidates']);self.assertEqual(prediction['edges'],entry['edges'])
                score_path=Path(receipt['frames'][0]['scores']);self.assertEqual(sha(score_path),receipt['frames'][0]['scores_sha256'])
                with np.load(score_path,allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved['candidate_ids'],np.arange(100,113))
                    np.testing.assert_array_equal(saved['endpoints'],np.load(entry['edge_endpoints_npy']))
                    self.assertEqual(str(saved['node_sha256']),entry['node_sha256'])
                self.assertFalse(list((directory/'predictions/pos0_f001').glob('normalized_edges_*')))


if __name__ == '__main__':
    unittest.main()
