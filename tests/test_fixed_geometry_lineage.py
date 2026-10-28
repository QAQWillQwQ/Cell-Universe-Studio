"""Frozen geometry and predictive lineage behavior, no dataset-specific tuning."""
from dataclasses import replace
from pathlib import Path
import ast
import copy
import importlib
import sys
import math
import numpy as np
import pytest

from test_auto_lineage import Cell
from celluniverse_napari_app.tracking import _lineage_predictive as p
from celluniverse_napari_app.tracking.fixed_geometry_lineage import (
    FixedLineageOptions, LineageCancelled, _assign, _body, _options,
    _prefix_edges, propose_lineage,
)


def test_fixed_input_and_prefix_unchanged_and_predictions_are_not_human_trusted():
    original = {1: [Cell('A', manual_lineage_linked=True, lineage_root_id='family',
                         lineage_color_rgb=(.1, .3, .7), cell_labels=('founder',))],
                2: [Cell('A', x=.1, manual_lineage_linked=True, lineage_root_id='family',
                         lineage_color_rgb=(.1, .3, .7))],
                3: [Cell('ignored future name', x=.2, theta_x=.1, theta_y=.2, theta_z=.3,
                         notes='specific target note', cell_labels=('target',))]}
    before = copy.deepcopy(original)
    result = propose_lineage(original, 2)
    assert original == before
    assert result.cells_by_frame[1] == before[1]
    assert result.cells_by_frame[2] == before[2]
    actual, expected = result.cells_by_frame[3][0], before[3][0]
    for field in ('x','y','z','a','b','c','theta_x','theta_y','theta_z','notes','object_category',
                  'source_csv_row','source_template_csv_row','extra_geometry','finalized'):
        assert getattr(actual, field) == getattr(expected, field)
    assert actual.source_node_id == 'A'
    assert not actual.manual_lineage_linked
    assert actual.lineage_color_mode == 'family'
    assert actual.lineage_color_rgb == (.1, .3, .7)
    assert actual.cell_labels == ('founder', 'target')
    assert result.summary['prefix_trusted_edges'] == 1
    assert result.summary['algorithm_id'] == 'fixed_geometry_main_v1'


def test_future_identity_and_labels_cannot_change_inference():
    seed = [Cell('A', x=-5), Cell('B', x=5)]
    targets = [Cell('rawA', x=-4.9), Cell('rawB', x=5.1)]
    a = propose_lineage({1: seed, 2: targets}, 1)
    changed = [replace(c, source_node_id='malicious'+str(i), source_parent_id='B',
                       lineage_root_id='B', lineage_color_rgb=(1., 0., 0.),
                       cell_labels=('division',), pair_id='known GT') for i,c in enumerate(targets)]
    b = propose_lineage({1: seed, 2: changed}, 1)
    assert [(e.kind,e.parent_index,e.child_indices,e.score) for e in a.events] == [
        (e.kind,e.parent_index,e.child_indices,e.score) for e in b.events]


def test_all_daughter_pairs_including_more_than_eight_candidates_are_available():
    S = np.eye(3)
    parents = [_body(Cell('A'), 0, np.ones(3))]
    children = [_body(Cell(str(i), x=i-6), i, np.ones(3)) for i in range(12)]
    motion = p.motion_posterior([dict(frame=1,cells=parents)], [], S)
    model = dict(event_probabilities=[.1,.7,.2], division_scale=1.,birth_rate=.1,
                 motion_predictive=motion,appearance_predictive=None)
    options = _options(parents, children, S, model, 1e6, {})
    pairs = [o for o in options if o['kind']=='division']
    assert len(pairs) == math.comb(12, 2)
    assert any(o['source_indices']==[0,11] for o in pairs)
    assert len([o for o in options if o['kind']=='continuation'])==12


def test_overlapping_fixed_bodies_remain_observations_not_deleted_or_refit():
    values = {1: [Cell('A',x=-.1),Cell('B',x=.1)],
              2: [Cell('X',x=-.1),Cell('Y',x=.1)]}
    result = propose_lineage(values, 1)
    assert len(result.cells_by_frame[2])==2
    assert [(c.x,c.a,c.b,c.c) for c in result.cells_by_frame[2]] == [(-.1,4,4,4),(.1,4,4,4)]
    linked = [i for e in result.events for i in e.child_indices]
    assert sorted(linked)==[0,1]
    assert len({c.source_node_id for c in result.cells_by_frame[2]})==2


def test_unknown_annotation_retained_without_becoming_cell_division_evidence():
    values={1:[Cell('A'),Cell('U',x=9,object_category='Unknown spheroid')],
            2:[Cell('B',x=.1),Cell('U2',x=10,object_category='Unknown spheroid')]}
    result=propose_lineage(values,1)
    assert len(result.cells_by_frame[2])==2
    assert result.summary['continuation']==1
    unknown=result.cells_by_frame[2][1]
    assert unknown.x==10 and not unknown.source_parent_id and not unknown.manual_lineage_linked
    assert any(e.evidence.get('eligible_cell') is False for e in result.events)


def test_unique_global_assignment_prevents_two_mothers_owning_same_observation():
    candidates=[dict(parent_index=0,source_indices=[0],cost=0),
                dict(parent_index=1,source_indices=[0],cost=0),
                dict(parent_index=0,source_indices=[1],cost=1),
                dict(parent_index=1,source_indices=[1],cost=4)]
    selected, report=_assign(candidates,2,2,5)
    assert selected==[1,2]
    assert report['optimal'] and report['every_observation_once']


def test_real_texture_uses_a_volume_and_changes_with_off_axis_signal():
    shape=(20,20,20)
    z,y,x=np.indices(shape)
    volume=np.exp(-((x-10)**2+(y-10)**2+(z-10)**2)/12)
    body=_body(Cell('A',x=10,y=10,z=10,a=3,b=3,c=3),0,np.ones(3))
    source=p.texture_descriptor(volume,body,[],np.ones(3))
    altered=volume.copy()
    altered[13:16,12:15,11:14]+=1
    target=p.texture_descriptor(altered,body,[],np.ones(3))
    assert len(source[0])==21**3
    assert p.texture_affinity(source,source)['normalized_residual']==pytest.approx(0)
    assert p.texture_affinity(source,target)['normalized_residual']>.001
    result=propose_lineage({1:[Cell('A',x=10,y=10,z=10)],2:[Cell('B',x=10,y=10,z=10)]},1,
                           volume_loader=lambda f: volume if f==1 else altered)
    assert result.summary['image_evidence']=='3D texture residual'
    assert result.summary['transitions_detail'][0]['volume_source']=='TIFF field of view'


def test_known_edges_need_trust_and_never_read_after_anchor():
    values={1:[Cell('A',manual_lineage_linked=False)],2:[Cell('A',manual_lineage_linked=False)],3:[Cell('B')]}
    result=propose_lineage(values,2)
    assert result.summary['prefix_trusted_edges']==0
    # Explicit family color alone does not count as reviewed identity.
    for cells in values.values():
        cells[0].lineage_color_rgb=(.1,.2,.3)
    assert propose_lineage(values,2).summary['prefix_trusted_edges']==0


def test_cancellation_invalid_sequence_and_read_failure_do_not_mutate_inputs():
    values={1:[Cell('A')],2:[Cell('B',x=.1)]}
    before=copy.deepcopy(values)
    with pytest.raises(LineageCancelled):
        propose_lineage(values,1,cancelled=lambda: True)
    with pytest.raises(ValueError,match='continuous'):
        propose_lineage({1:[Cell('A')],3:[Cell('B')]},1)
    with pytest.raises(ValueError,match='finite 3D'):
        propose_lineage(values,1,volume_loader=lambda f:np.ones((3,3)))
    assert values==before


def test_empty_frames_and_all_unknown_frames_preserve_rows():
    result=propose_lineage({1:[],2:[Cell('Unknown',object_category='Debris')],3:[]},1)
    assert [len(result.cells_by_frame[f]) for f in (1,2,3)]==[0,1,0]


def test_main_predictive_equations_have_not_drifted():
    main=Path(__file__).resolve().parents[2]/'C++'/'scripts'/'hayes_tracking'
    if not main.is_dir():
        pytest.skip('Main repo parity check is available in the integration checkout')
    import inspect
    for filename in ('temporal_evidence.py','temporal_linkage.py'):
        tree=ast.parse((main/filename).read_text())
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and hasattr(p,node.name):
                local=ast.parse(inspect.getsource(getattr(p,node.name))).body[0]
                assert ast.dump(node,include_attributes=False)==ast.dump(local,include_attributes=False), node.name


def test_option_costs_match_main_choose_without_spatial_filter(monkeypatch):
    main=Path(__file__).resolve().parents[2]/'C++'/'scripts'
    if not main.is_dir():
        pytest.skip('Main repo parity check is available in the integration checkout')
    sys.path.insert(0,str(main))
    try:
        main_link=importlib.import_module('hayes_tracking.temporal_linkage')
        parents=[_body(Cell('A',x=1),0,np.ones(3))]
        children=[_body(Cell('B',x=0),0,np.ones(3)),_body(Cell('C',x=2),1,np.ones(3))]
        frames=[dict(frame=1,cells=parents)]
        current=dict(parents=['observation_0'],children=['observation_0','observation_1'],
                     values=[[dict(positive_correlation=.5,gain=1),dict(positive_correlation=.6,gain=.8)]])
        monkeypatch.setattr(main_link,'solve_options',lambda parents,children,options:(options,{}))
        chosen,_,model=main_link.choose(parents,children,frames,[],np.eye(3),1e5,{2:current},2)
        own=_options(parents,children,np.eye(3),model,1e5,current)
        assert len(own)==len(chosen)
        for a,b in zip(own,chosen):
            assert a['parent_index']==b['parent_index']
            assert a['source_indices']==b['source_indices']
            assert a['cost']==pytest.approx(b['terms']['total'],abs=1e-12)
    finally:
        sys.path.remove(str(main))


def test_explicit_prefix_confirmation_can_override_stale_unreviewed_metadata():
    values={1:[Cell('A', manual_lineage_linked=True)],
            2:[Cell('A',x=.1,manual_lineage_linked=True)],3:[Cell('B',x=.2)]}
    values[2][0].auto_lineage_review_status='not_reviewed'
    before=copy.deepcopy(values)
    assert propose_lineage(values,2).summary['prefix_trusted_edges']==0
    result=propose_lineage(values,2,trusted_prefix=True)
    assert result.summary['prefix_trusted_edges']==1
    assert result.summary['prefix_trust_authorization']=='User confirmed the selected prefix'
    assert result.cells_by_frame[2][0].auto_lineage_review_status=='not_reviewed'
    assert not result.cells_by_frame[3][0].manual_lineage_linked
    assert values==before


def test_solver_retries_get_more_time_without_accepting_unproven_solution(monkeypatch):
    from types import SimpleNamespace
    from celluniverse_napari_app.tracking import fixed_geometry_lineage as module
    intervals=[]
    def solve(*args, **kwargs):
        intervals.append(kwargs['options']['time_limit'])
        if len(intervals)<3:
            return SimpleNamespace(success=False,status=1,x=np.ones(1),fun=0,message='deadline')
        return SimpleNamespace(success=True,status=0,x=np.ones(1),fun=0,message='optimal')
    monkeypatch.setattr(module,'milp',solve)
    chosen,report=module._assign([dict(parent_index=0,source_indices=[0],cost=0)],1,1,30)
    assert chosen==[0] and report['attempts']==3
    assert intervals==[.5,2.,8.]


def test_cancel_after_solver_attempt_does_not_publish_incumbent(monkeypatch):
    from types import SimpleNamespace
    from celluniverse_napari_app.tracking import fixed_geometry_lineage as module
    stopped=[False]
    def solve(*args, **kwargs):
        stopped[0]=True
        return SimpleNamespace(success=False,status=1,x=np.ones(1),fun=0,message='deadline')
    monkeypatch.setattr(module,'milp',solve)
    with pytest.raises(LineageCancelled):
        module._assign([dict(parent_index=0,source_indices=[0],cost=0)],1,1,30,
                       cancelled=lambda: stopped[0])


def test_unresolved_observations_and_endings_have_specific_review_explanations():
    result=propose_lineage({1:[],2:[Cell('new')],3:[]},1)
    birth=next(e for e in result.events if e.kind=='birth')
    death=next(e for e in result.events if e.kind=='death')
    assert 'No previous parent' in birth.reason
    assert 'not a confirmed biological birth' in birth.reason
    assert 'does not establish cell death' in death.reason
