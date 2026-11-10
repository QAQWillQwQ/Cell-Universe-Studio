from celluniverse_napari_app.editor.lineage_frame_graph import build_frame_graph


def track(*records, abnormal=()):
    return {'records': list(records), 'abnormal_records': list(abnormal)}


def test_continuing_cell_has_a_node_and_link_for_every_recorded_frame():
    source = {'A': track((0, 0), (1, 0), (2, 0), (3, 0), abnormal=((2, 0),))}
    graph = build_frame_graph(source, {}, [1, 2, 3, 4])
    assert list(graph['nodes']) == [('A', i, 0) for i in range(4)]
    assert [e['kind'] for e in graph['edges']] == ['continuation'] * 3
    assert [e['source'] for e in graph['edges']] == [('A', i, 0) for i in range(3)]
    assert [e['target'] for e in graph['edges']] == [('A', i, 0) for i in range(1, 4)]
    assert graph['nodes'][('A', 2, 0)]['abnormal'] is True
    assert not graph['nodes'][('A', 1, 0)]['abnormal']
    assert not graph['gaps'] and not graph['issues']
    assert source['A']['records'] == [(0, 0), (1, 0), (2, 0), (3, 0)]


def test_division_uses_last_parent_and_first_children_without_dropping_lifetimes():
    graph = build_frame_graph({'M': track((0, 0), (1, 0)),
                               'A': track((2, 0), (3, 0)),
                               'B': track((2, 1), (3, 1))}, {'M': ['A', 'B']}, [1, 2, 3, 4])
    assert len(graph['nodes']) == 6
    relations = {(e['source'], e['target']) for e in graph['edges'] if e['kind'] == 'parent'}
    assert relations == {(('M', 1, 0), ('A', 2, 0)), (('M', 1, 0), ('B', 2, 1))}
    assert len(graph['edges']) == 5
    assert not graph['gaps']


def test_gaps_remain_explicit_for_missing_annotations_and_missing_tiffs():
    graph = build_frame_graph({'A': track((0, 0), (2, 0)),
                               'B': track((3, 0), (4, 0))}, {'A': ['B']}, [1, 2, 4, 7, 8])
    assert len(graph['nodes']) == 4
    assert {(e['relation'], e['missing_frames']) for e in graph['gaps']} == {
        ('continuation', (2, 3)), ('parent', (5, 6))}
    assert [e['kind'] for e in graph['edges']] == ['gap', 'continuation', 'gap']
    # A missing TIFF is a gap even when the sequence indices are adjacent.
    adjacent = build_frame_graph({'X': track((0, 0), (1, 0))}, {}, [10, 12])
    assert adjacent['gaps'][0]['missing_frames'] == (11,)


def test_duplicate_identity_records_stay_visible_without_arbitrary_connections():
    graph = build_frame_graph({'M': track((0, 0)),
                               'A': track((1, 0), (1, 1), (2, 0), (3, 0))},
                              {'M': ['A']}, [1, 2, 3, 4])
    assert len(graph['nodes']) == 5
    assert graph['nodes'][('A', 1, 0)]['ambiguous']
    assert graph['nodes'][('A', 1, 1)]['ambiguous']
    assert [(e['source'], e['target']) for e in graph['edges']] == [(('A', 2, 0), ('A', 3, 0))]
    assert any('2 records share frame 2' in issue for issue in graph['issues'])


def test_nonincreasing_actual_frame_numbers_are_not_linked():
    for numbers in ([2, 2], [3, 2]):
        graph = build_frame_graph({'A': track((0, 0), (1, 0))}, {}, numbers)
        assert len(graph['nodes']) == 2
        assert not graph['edges']
        assert any('not increasing' in issue for issue in graph['issues'])
