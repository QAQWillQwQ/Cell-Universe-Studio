"""Object labels are seeded identity annotations, never descendant traits."""
import copy
from dataclasses import replace
import numpy as np
import pytest

from test_auto_lineage import Cell
from celluniverse_napari_app.tracking.auto_lineage import LineageProposal, LineageEvent, LineageCancelled
from celluniverse_napari_app.tracking.fixed_geometry_lineage import FixedLineageOptions, propose_lineage
from celluniverse_napari_app.annotations.seeded_object_annotations import annotate_seeded_objects, LABEL


def proposal(cells, anchor=None, events=()):
    return LineageProposal(copy.deepcopy(cells),tuple(events),
        {'prefix_trust_authorization':'User confirmed the selected prefix'},
        FixedLineageOptions(),max(cells) if anchor is None else anchor)


def without_labels(cells):
    result=copy.deepcopy(cells)
    for frame in result.values():
        for cell in frame:
            cell.cell_labels=()
    return result


def test_only_explicit_initial_abnormal_labels_seed_and_all_other_metadata_stays():
    cells={1:[Cell('A',x=0,cell_labels=(LABEL,),object_category='Unknown Spheroid',manual_lineage_linked=True),
              Cell('U',x=20,object_category='Unknown Spheroid',manual_lineage_linked=True),
              Cell('normal',x=40,manual_lineage_linked=True)],
           2:[Cell('A',x=.1,manual_lineage_linked=True,cell_labels=('target label',)),
              Cell('U',x=20,manual_lineage_linked=True),Cell('normal',x=40,manual_lineage_linked=True)]}
    before=copy.deepcopy(cells)
    p=proposal(cells)
    result=annotate_seeded_objects(p,cells)
    assert result.cells_by_frame[2][0].cell_labels==('target label',LABEL)
    assert result.cells_by_frame[2][1].cell_labels==()
    assert result.cells_by_frame[2][2].cell_labels==()
    assert without_labels(result.cells_by_frame)==without_labels(before)
    assert p.cells_by_frame==before and cells==before
    assert result.events==p.events
    report=result.summary['object_annotations']
    assert len(report['seeds'])==1 and report['changed_observations']==1
    assert report['changes'][0]['seed_node_id']=='A'
    assert report['changes'][0]['review_status']=='needs_review'
    assert result.cells_by_frame[2][0].object_category==before[2][0].object_category


def test_id_gap_uses_predictive_comparison_without_a_distance_gate():
    cells={1:[Cell('seed',x=0,cell_labels=(LABEL,),manual_lineage_linked=True),Cell('normal',x=20)],
           2:[Cell('seed',x=.1,manual_lineage_linked=True),Cell('normal',x=20)],
           3:[Cell('renamed',x=.2),Cell('another',x=20)]}
    result=annotate_seeded_objects(proposal(cells),cells)
    assert result.cells_by_frame[3][0].cell_labels==(LABEL,)
    assert result.cells_by_frame[3][1].cell_labels==()
    change=next(c for c in result.summary['object_annotations']['changes'] if c['frame']==3)
    assert change['method']=='predictive object bridge' and change['margin']>0
    assert change['evidence']['matched_cost']<change['evidence']['null_cost']


def test_equal_global_alternatives_do_not_automatically_label_either_body():
    cells={1:[Cell('seed',cell_labels=(LABEL,))],
           2:[Cell('left',x=-.1),Cell('right',x=.1)]}
    result=annotate_seeded_objects(proposal(cells),cells)
    assert all(not c.cell_labels for c in result.cells_by_frame[2])
    assert result.summary['object_annotations']['changes']==[]
    assert any('equally good' in s['reason'] for s in result.summary['object_annotations']['suggestions'])


def test_no_forced_match_to_unrelated_far_body_and_no_fabricated_observation():
    cells={1:[Cell('seed',cell_labels=(LABEL,))],2:[],3:[Cell('unrelated',x=1000)]}
    result=annotate_seeded_objects(proposal(cells),cells)
    assert [len(result.cells_by_frame[f]) for f in (1,2,3)]==[1,0,1]
    assert result.cells_by_frame[3][0].cell_labels==()
    assert len(result.summary['object_annotations']['suggestions'])==2
    assert result.summary['object_annotations']['unobserved_bodies_created']==0


def test_division_is_a_stop_for_object_label_not_family_inheritance():
    cells={1:[Cell('seed',cell_labels=(LABEL,'founder'))],
           2:[Cell('seed0',x=-2,source_parent_id='seed'),Cell('seed1',x=2,source_parent_id='seed')]}
    e=LineageEvent(1,2,'division',parent='seed',children=('seed0','seed1'),parent_index=0,child_indices=(0,1))
    result=annotate_seeded_objects(proposal(cells,anchor=1,events=[e]),cells)
    assert all(not c.cell_labels for c in result.cells_by_frame[2])
    assert any('division' in s['reason'] for s in result.summary['object_annotations']['suggestions'])
    # The biological linker also must not distribute an object label to either
    # continuation or daughter descendants as a founder-family property.
    generated=propose_lineage({1:[Cell('A',cell_labels=(LABEL,'founder'))],2:[Cell('B',x=.1)]},1)
    assert generated.cells_by_frame[2][0].cell_labels==('founder',)


def test_two_seeds_cannot_claim_same_observation():
    cells={1:[Cell('A',x=-5,cell_labels=(LABEL,)),Cell('B',x=5,cell_labels=(LABEL,))],
           2:[Cell('left',x=-4.9),Cell('right',x=5.1)]}
    result=annotate_seeded_objects(proposal(cells),cells)
    observations=[o for o in result.summary['object_annotations']['observations'] if o['frame']==2]
    assert len(observations)==2 and len({o['cell_index'] for o in observations})==2
    assert {o['seed_node_id'] for o in observations}=={'A','B'}


def test_no_seeds_never_classifies_stationary_normal_cells_or_reads_tiff():
    cells={1:[Cell('normal',x=1)],2:[Cell('normal',x=1)]}
    def forbidden_reader(frame):
        raise AssertionError('No seeded objects require image reads')
    result=annotate_seeded_objects(proposal(cells),cells,volume_loader=forbidden_reader)
    assert result.cells_by_frame==cells
    assert result.summary['object_annotations']['seeds']==[]


def test_real_volume_evidence_and_cancellation_are_separate_from_lineage():
    cells={1:[Cell('seed',x=8,y=8,z=8,a=2,b=2,c=2,cell_labels=(LABEL,))],
           2:[Cell('newid',x=8.1,y=8,z=8,a=2,b=2,c=2)]}
    z,y,x=np.indices((20,20,20))
    volume=np.exp(-((x-8)**2+(y-8)**2+(z-8)**2)/4)
    reads=[]
    def reader(frame):
        reads.append(frame)
        return volume
    p=proposal(cells)
    result=annotate_seeded_objects(p,cells,volume_loader=reader)
    assert reads==[1,2]
    assert result.summary['object_annotations']['image_evidence']=='real 3D texture'
    assert result.cells_by_frame[2][0].cell_labels==(LABEL,)
    assert result.events==p.events
    with pytest.raises(LineageCancelled):
        annotate_seeded_objects(p,cells,cancelled=lambda:True)
    assert p.cells_by_frame==cells
