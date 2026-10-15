"""Synthetic only: no real checkpoint, manifest, raw image, GT or deployment bounds."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import copy, json, tempfile, unittest, hashlib, os
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parent
RUNTIME=HERE.parent/'runtime/cell_lumen_neural_stage'
OUTPUT=Path(os.environ['CELL_NEURAL_TEST_OUTPUT']).resolve()
OUTPUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(RUNTIME))
sys.path.insert(0,str(HERE.parent/'scripts'))
from prepare_neural_stage_package import construct_domain, validate_request
from view_binding import validate_checkpoint_design
from training_domain import check_frame, compare_model_vector, normalize_frame, sha
from domain_preflight import preflight
import native_runtime


def fixture():
    logical=[f'logical_{i}' for i in range(71)];views=logical+[f'wide_{i}' for i in range(4)]
    names={k:[('f_' if k=='frame' else k+'_')+str(i) for i in range(n)] for k,n in [('node',27),('edge',156),('frame',19)]}
    bind=dict(checkpoint_sha256='a'*64,normalizer_sha256='b'*64,training_input_manifest_sha256='c'*64,
        normalizer_input_manifest_sha256='d'*64,model_source_sha256='e'*64,checkpoint_protocol_sha256='f'*64,endpoint_marker_sha256='1'*64,training_source_freeze_sha256='2'*64,
        train_keys=logical,training_view_keys=views,normalizer_training_keys=logical)
    norm=dict(input_manifest_sha256='d'*64,training_keys=logical,
        statistics=dict(frame_features=dict(observations=71,mean=[1.]*19,scale=[2.]*19)))
    protocol=dict(input_manifest_sha256='c'*64,normalizer_sha256='b'*64,source_hashes={'model.py':'e'*64},
        epochs=60,source_freeze_sha256='2'*64,training_keys=logical,training_view_keys=views,dimensions={'node':27,'edge':156,'frame':19},pair_loss_weights=[.5,.5])
    design=dict(checkpoint_protocol=copy.deepcopy(protocol),input_manifest_sha256='c'*64,normalizer_sha256='b'*64,
        model_sha256='e'*64,train_keys=logical,dimensions=protocol['dimensions'],feature_names=names,training_views=75,independent_frames=71)
    original=dict(feature_names=names,node_dim=27,edge_dim=156,frame_dim=19,
        frames=[dict(key=k,frame_features=[float(i)]*19) for i,k in enumerate(logical)])
    augmented=copy.deepcopy(original);augmented['source_input_manifest_sha256']='d'*64
    augmented['frames'] += [dict(key=k,frame_features=[float(71+i)]*19) for i,k in enumerate(views[71:])]
    augmented['frames'][-1]['frame_features'][0]=150.
    return original,augmented,design,protocol,norm,bind


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.o,self.a,self.d,self.p,self.n,self.b=fixture()
    def build(self):return construct_domain(self.o,self.a,self.d,self.p,self.n,self.b)
    def test_all75_and_extreme_contribute(self):
        domain=self.build();self.assertEqual(domain['maximum'][0],74.5)
        for row in self.a['frames']:self.assertTrue(check_frame(row['frame_features'],domain['feature_names'],domain,self.b)['controller_allowed'])
        self.assertEqual(self.n['statistics']['frame_features']['observations'],71)
    def test_weights_not_applied(self):
        first=self.build();self.p['pair_loss_weights']=[.01,.99];self.d['checkpoint_protocol']=copy.deepcopy(self.p)
        self.assertEqual(first,self.build())
    def test_original_normalizer_chain(self):
        self.assertNotEqual(self.n['input_manifest_sha256'],self.d['input_manifest_sha256']);self.build()
    def test_wrong_provenance_and_completeness(self):
        mutations={
          'truncated71':lambda:self.a['frames'].__delitem__(slice(71,None)),
          'duplicate_view':lambda:self.b['training_view_keys'].__setitem__(74,self.b['training_view_keys'][73]),
          'unlisted_view':lambda:self.a['frames'][-1].__setitem__('key','other'),
          'missing_logical':lambda:self.b['train_keys'].__setitem__(0,'unseen'),
          'norm_refitted75':lambda:self.n['statistics']['frame_features'].__setitem__('observations',75),
          'norm_provenance_lie':lambda:self.n.__setitem__('input_manifest_sha256','c'*64),
          'aug_source_lie':lambda:self.a.__setitem__('source_input_manifest_sha256','a'*64),
          'original_changed':lambda:self.a['frames'][0]['frame_features'].__setitem__(0,999.),
          'model_hash':lambda:self.d.__setitem__('model_sha256','a'*64),
          'embedded_protocol':lambda:self.d['checkpoint_protocol'].__setitem__('extra',1),
          'view_protocol':lambda:self.p['training_view_keys'].__setitem__(74,'unseen'),
          'feature_order':lambda:self.o['feature_names']['frame'].reverse(),
          'wrong_dim':lambda:self.a.__setitem__('frame_dim',18),
          'zero_scale':lambda:self.n['statistics']['frame_features']['scale'].__setitem__(0,0),
          'negative_scale':lambda:self.n['statistics']['frame_features']['scale'].__setitem__(0,-1),
          'nonfinite_view':lambda:self.a['frames'][-1]['frame_features'].__setitem__(0,float('nan')),
          'nonfinite_scale':lambda:self.n['statistics']['frame_features']['scale'].__setitem__(0,float('inf')),
          'unresolved_sha':lambda:self.b.__setitem__('checkpoint_sha256','UNRESOLVED')}
        for name,mutate in mutations.items():
            with self.subTest(name=name):
                self.setUp();mutate()
                with self.assertRaises((AssertionError,ValueError)):self.build()
    def test_exact_bounds_adjacent_float32(self):
        domain=self.build();names=domain['feature_names']
        for bound,toward in [('minimum',-np.inf),('maximum',np.inf)]:
            vector=np.asarray(domain[bound],dtype=np.float32)
            self.assertTrue(compare_model_vector(vector,names,domain,self.b)['controller_allowed'])
            vector[0]=np.nextafter(vector[0],np.float32(toward))
            self.assertFalse(compare_model_vector(vector,names,domain,self.b)['controller_allowed'])
    def test_coherent_view_permutation_extrema(self):
        first=self.build();order=list(range(71))+[74,73,72,71]
        self.a['frames']=[self.a['frames'][i] for i in order]
        keys=[row['key'] for row in self.a['frames']]
        self.b['training_view_keys']=keys;self.p['training_view_keys']=keys;self.d['checkpoint_protocol']=copy.deepcopy(self.p)
        second=self.build()
        self.assertEqual(first['minimum'],second['minimum']);self.assertEqual(first['maximum'],second['maximum'])
    def test_old_schema_and_wrong_columns_failclosed(self):
        domain=self.build();names=domain['feature_names'];raw=self.a['frames'][1]['frame_features']
        old=copy.deepcopy(domain);old['schema']='all_frame_features_float32_training_range_v1'
        for value,columns in [(old,names),(domain,names[::-1]),(domain,names[:-1])]:
            result=check_frame(raw,columns,value,self.b)
            self.assertFalse(result['controller_allowed']);self.assertEqual(result['required_action'],'preserve_complete_baseline')
    def test_unresolved_request_before_reads(self):
        req=dict(schema='experimental_actual_views_package_request_v1',deployment_use='UNRESOLVED')
        with patch('builtins.open',side_effect=AssertionError('must not read artifacts')):
            with self.assertRaisesRegex(AssertionError,'stage_use_required'):validate_request(req)
    def test_runtime_preflight_exact_artifact_pins(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_domain_',dir=OUTPUT) as temp:
            root=Path(temp);write=lambda name,obj:(root/name).write_text(json.dumps(obj))
            (root/'checkpoint').write_bytes(b'SYNTHETIC_NO_TENSORS');(root/'model.py').write_text('# synthetic')
            self.b['checkpoint_sha256']=sha(root/'checkpoint');self.b['model_source_sha256']=sha(root/'model.py')
            self.d['model_sha256']=self.p['source_hashes']['model.py']=self.b['model_source_sha256']
            write('normalizer',self.n);self.b['normalizer_sha256']=sha(root/'normalizer')
            write('endpoint_marker',dict(epoch=60,checkpoint_sha256=self.b['checkpoint_sha256']));self.b['endpoint_marker_sha256']=sha(root/'endpoint_marker')
            write('training_source_freeze',{});self.b['training_source_freeze_sha256']=sha(root/'training_source_freeze')
            self.p['source_freeze_sha256']=self.b['training_source_freeze_sha256']
            self.d['normalizer_sha256']=self.p['normalizer_sha256']=self.b['normalizer_sha256']
            write('checkpoint_protocol',self.p);self.b['checkpoint_protocol_sha256']=sha(root/'checkpoint_protocol')
            self.d['checkpoint_protocol']=copy.deepcopy(self.p)
            write('domain_bindings',self.b);write('training_domain',self.build())
            pins={name:dict(path=str(root/name),sha256=sha(root/name)) for name in ['checkpoint','normalizer','checkpoint_protocol','domain_bindings','training_domain','endpoint_marker','training_source_freeze']}
            raw=self.a['frames'][1]['frame_features'];names=self.a['feature_names']['frame']
            good=preflight(pins,raw,names,root/'model.py');self.assertTrue(good['controller_allowed'])
            for name in pins:
                bad=copy.deepcopy(pins);bad[name]['sha256']='0'*64
                with self.subTest(artifact=name):self.assertFalse(preflight(bad,raw,names,root/'model.py')['controller_allowed'])
            self.assertFalse(preflight(pins,[1e9]*19,names,root/'model.py')['controller_allowed'])
    def test_synthetic_assembly_no_forward(self):
        import torch, subprocess
        with tempfile.TemporaryDirectory(prefix='synthetic_assembly_',dir=OUTPUT) as temp:
            root=Path(temp)
            write=lambda name,value:(root/name).write_text(json.dumps(value))
            write('original_inputs.json',self.o)
            self.a['source_input_manifest_sha256']=sha(root/'original_inputs.json')
            self.n['input_manifest_sha256']=sha(root/'original_inputs.json')
            write('augmented_inputs.json',self.a);write('normalizer.json',self.n)
            self.p['input_manifest_sha256']=sha(root/'augmented_inputs.json')
            self.p['normalizer_sha256']=sha(root/'normalizer.json')
            self.p['source_hashes']['model.py']=sha(RUNTIME/'model.py')
            self.d.update(checkpoint_protocol=copy.deepcopy(self.p),input_manifest_sha256=self.p['input_manifest_sha256'],
                normalizer_sha256=self.p['normalizer_sha256'],model_sha256=self.p['source_hashes']['model.py'])
            write('training_source_freeze.json',{})
            self.p['source_freeze_sha256']=sha(root/'training_source_freeze.json')
            self.d['checkpoint_protocol']=copy.deepcopy(self.p)
            write('checkpoint_protocol.json',self.p)
            torch.save(dict(epoch=60,design=self.d,state_dict={}),root/'checkpoint.pt')
            write('endpoint_marker.json',dict(epoch=60,checkpoint_sha256=sha(root/'checkpoint.pt')))
            (root/'ledger_engine').write_text('SYNTHETIC_NOT_EXECUTABLE')
            (root/'native_binary').write_text('SYNTHETIC_NOT_EXECUTABLE')
            pins={key:dict(path=str(root/name),sha256=sha(root/name)) for key,name in
                [('checkpoint','checkpoint.pt'),('normalizer','normalizer.json'),('original_inputs','original_inputs.json'),
                 ('augmented_inputs','augmented_inputs.json'),('checkpoint_protocol','checkpoint_protocol.json'),
                 ('endpoint_marker','endpoint_marker.json'),('training_source_freeze','training_source_freeze.json')]}
            req=dict(schema='experimental_actual_views_package_request_v1',deployment_use='experimental_stage',production_eligible=False,
                authorization=dict(kind='user_requested_stage_visualization',reference='SYNTHETIC_UNIT_FIXTURE_NOT_A_REAL_MODEL'),
                artifacts=pins,expected_counts=dict(logical_frames=71,actual_views=75,normalizer_fit_frames=71,frame_features=19),output_directory=str(root/'bundle'))
            write('request.json',req)
            result=subprocess.run([sys.executable,'-B',str(HERE.parent/'scripts/prepare_neural_stage_package.py'),'--request',str(root/'request.json')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            report=json.loads((root/'bundle/assembly_report.json').read_text())
            self.assertEqual(report['model_forward_calls'],0);self.assertTrue(report['normalizer_byte_identical'])
            self.assertEqual(report['training_views'],75)
            self.assertFalse(json.loads((root/'bundle/package_manifest.json').read_text())['production_eligible'])
            reads=set(report['python_read_paths'])
            self.assertTrue(str(root/'original_inputs.json') in reads)
            self.assertFalse(any('targets' in item for item in reads))
    def test_parent_abstention_preserves_baseline_and_sidecar(self):
        import audit
        from types import SimpleNamespace
        from training_domain import _decision
        with tempfile.TemporaryDirectory(prefix='synthetic_parent_',dir=OUTPUT) as temp:
            out=Path(temp)
            baseline=b'name,x,y,z\na,1,2,3\nb,4,5,6\n';sidecar=b'unchanged fine shape metadata\n'
            (out/'baseline.csv').write_bytes(baseline);(out/'fine_shape.json').write_bytes(sidecar)
            for name in ['raw','checkpoint','normalizer','ledger','training_domain']:(out/name).write_text('synthetic')
            (out/'marker').write_text(json.dumps(dict(epoch=60,checkpoint_sha256=sha(out/'checkpoint'))))
            (out/'shape').write_text(json.dumps(dict(settings={'z_scale':4})))
            for name in ['training_domain_bindings.json','checkpoint_protocol.json','training_source_freeze.json']:(out/name).write_text('{}')
            (out/'package.json').write_text(json.dumps(dict(schema='native_neural_package_actual_views_v3',deployment_use='experimental_stage',production_eligible=False,
                files={name:sha(out/name) for name in ['training_domain_bindings.json','checkpoint_protocol.json','training_source_freeze.json']})))
            req=dict(enabled=True,schema='cell_lumen_native_request_v1',selected_profile='PAVAC_V3_DEFAULT',active_profile='PAVAC_V3_DEFAULT',eligible_profile='PAVAC_V3_DEFAULT',
                selection_reason='unique_exact_evidence_match',selection_ambiguous=False,selection_fresh=True,internal_z_scale=7,physical_z_scale=4,
                runtime_sha256=sha(native_runtime.__file__),package_manifest_path=str(out/'package.json'),package_manifest_sha256=sha(out/'package.json'),
                raw=str(out/'raw'),baseline=str(out/'baseline.csv'),baseline_count=2,shape_settings_path=str(out/'shape'),shape_settings_sha256=sha(out/'shape'),timeout_seconds=1)
            for prefix,name in [('checkpoint','checkpoint'),('normalizer','normalizer'),('endpoint_marker','marker'),('ledger','ledger'),('training_domain','training_domain')]:
                req[prefix+'_path']=str(out/name);req[prefix+'_sha256']=sha(out/name)
            def fake_worker(*args,**kwargs):
                (out/'worker_report.json').write_text(json.dumps(dict(status='abstained',model_forward_calls=0,
                    training_domain_decision=_decision('abstain_outside_training_bounds','synthetic_fixture_outside'))))
                return SimpleNamespace(returncode=0,stdout='',stderr='')
            # Only parent control flow is exercised here. Existing guard is unchanged;
            # its separate tests/review are inherited, not claimed as this mock result.
            with patch.object(native_runtime,'HERE',out),patch.object(audit,'guard',return_value=([],[],[])),patch.object(native_runtime.subprocess,'run',side_effect=fake_worker):
                response=native_runtime.execute(req,out)
            self.assertEqual(response['status'],'abstained');self.assertEqual(response['model_forward_calls'],0)
            self.assertEqual((out/'baseline.csv').read_bytes(),baseline);self.assertEqual((out/'fine_shape.json').read_bytes(),sidecar)
            for name in ['corrected.csv','mapping.json','shape_report.json','merge_decisions.json']:self.assertFalse((out/name).exists())
    def test_native_disabled_no_artifact_access(self):
        with patch('native_runtime.sha',side_effect=AssertionError('disabled must not read')):
            self.assertEqual(native_runtime.execute({'enabled':False},Path('/no-output'))['status'],'bypassed')

    def test_wrong_profile_stale_or_ambiguous_no_artifact_access(self):
        req=dict(enabled=True,schema='cell_lumen_native_request_v1',
            eligible_profile='PAVAC_V3_DEFAULT',selected_profile='PAVAC_V3_DEFAULT',
            active_profile='PAVAC_V3_DEFAULT',selection_reason='unique_exact_evidence_match',
            selection_ambiguous=False,selection_fresh=True)
        for field,value in [('eligible_profile','OTHER'),('selected_profile','OTHER'),
                            ('active_profile','OTHER'),('selection_fresh',False),
                            ('selection_ambiguous',True),('selection_reason','cached')]:
            changed=dict(req);changed[field]=value
            with self.subTest(field=field),patch('native_runtime.sha',side_effect=RuntimeError('must not read')):
                with self.assertRaises(AssertionError):native_runtime.execute(changed,Path('/no-output'))

    def test_production_claim_rejected_before_artifact_reads(self):
        req=dict(schema='experimental_actual_views_package_request_v1',deployment_use='experimental_stage',production_eligible=True)
        with patch('builtins.open',side_effect=RuntimeError('must not read')):
            with self.assertRaisesRegex(AssertionError,'production_acceptance_not_established'):validate_request(req)

if __name__=='__main__':
    (OUTPUT).mkdir(exist_ok=True)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    (OUTPUT/'results.json').write_text(json.dumps(dict(synthetic_only=True,tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),successful=result.wasSuccessful(),
        real_checkpoint_reads=0,raw_reads=0,GT_reads=0,real_domain_built=False,model_forward_calls=0),indent=2)+'\n')
    sys.exit(not result.wasSuccessful())
