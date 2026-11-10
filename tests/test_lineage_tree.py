import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
from types import SimpleNamespace
import pytest
from PyQt5 import QtWidgets, QtGui
from celluniverse_napari_app.editor.lineage_tree import lineage_tracks, division_selection, LineageTreeWindow


def cell(name, parent='', linked=True):
    return SimpleNamespace(name=name, source_node_id=name, source_parent_id=parent, manual_lineage_linked=linked)


def test_complete_track_and_gapped_division():
    tracks, children, warnings = lineage_tracks({0: [cell('M')], 1: [cell('M')], 4: [cell('A','M'),cell('B','M')], 5: [cell('A','M'),cell('B','M')]})
    assert not warnings
    assert division_selection(tracks, children, 'M') == ((1,0),[(4,0),(4,1)])
    assert division_selection(tracks, children, 'A') == division_selection(tracks, children, 'M')
    assert len(tracks['A']['records']) == 2


def test_unlinked_names_are_not_inferred_tracks():
    a, b = cell('same',linked=False), cell('same',linked=False)
    a.source_node_id = b.source_node_id = ''
    tracks, children, _ = lineage_tracks({0:[a],1:[b]})
    assert len(tracks) == 2 and not children
    with pytest.raises(ValueError): division_selection(tracks, children, '@0:0')


def test_conflicting_and_missing_parents_are_not_inferred():
    tracks, children, warnings = lineage_tracks({0:[cell('M')],1:[cell('A','M')],2:[cell('A','missing'),cell('B','missing')]})
    assert not children and len(warnings) == 2


def test_labels_fit_cards_and_cards_never_overlap():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    owner = QtWidgets.QWidget()
    long_name = 'Daughter with a very long scientific label ' * 4
    owner._sequence_editable_cells_by_index = {0:[cell('Mother')],1:[cell(long_name,'Mother'),cell('B','Mother')]}
    owner.volume_paths = [Path('f1.tif'),Path('f2.tif')]
    owner._sequence_store = object()
    owner._gallery_csv_sources = [Path('example.csv')]
    owner._store_sequence_editable_cells = lambda: None
    window = LineageTreeWindow(owner)
    cards = [i for i in window.scene.items() if i.data(0) is not None]
    assert len(cards) == 3
    for card in cards:
        for label in card.childItems():
            assert card.boundingRect().contains(label.mapRectToParent(label.boundingRect()))
        for other in cards:
            if other is not card:
                assert not card.sceneBoundingRect().intersects(other.sceneBoundingRect())
    window.close(); owner.close()


def test_explicit_csv_relationship_does_not_require_manual_confirmation():
    tracks, children, warnings = lineage_tracks({0:[cell('M',linked=False)],1:[cell('A','M',False),cell('B','M',False)]})
    assert not warnings
    assert division_selection(tracks, children, 'M') == ((0,0),[(1,0),(1,1)])


def test_radial_overview_uses_all_quadrants_without_label_collisions():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    owner = QtWidgets.QWidget()
    grouped = {}
    for family in range(4):
        current = [(f'Family{family}', '')]
        for depth in range(4):
            grouped.setdefault(depth, []).extend(cell(name, parent) for name, parent in current)
            current = [(name + suffix, name) for name, _ in current for suffix in ('a','b')]
    owner._sequence_editable_cells_by_index = grouped
    owner.volume_paths = [Path(f'f{i+1}.tif') for i in range(4)]
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    window = LineageTreeWindow(owner)
    window.show(); app.processEvents(); window.fit()
    labels = window.label_rects
    assert len(labels) == 60
    assert {(r.center().x() > 0, r.center().y() > 0) for r in labels} == {(False,False),(False,True),(True,False),(True,True)}
    for i, rect in enumerate(labels):
        assert all(not rect.intersects(other) for other in labels[i+1:])
    bounds = window.scene.sceneRect()
    assert .8 < bounds.width() / bounds.height() < 1.25
    assert len(set(window.display_labels.values())) == len(window.tracks)
    assert 20 * window.view.transform().m11() >= 10
    window.close(); owner.close()


def test_isolated_abnormal_track_can_jump_without_inventing_division():
    from unittest.mock import Mock
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    owner = QtWidgets.QWidget()
    abnormal = cell('lone')
    abnormal.cell_labels = ['Abnormal Spheroid']
    owner._sequence_editable_cells_by_index = {0: [cell('lone')], 3: [abnormal]}
    owner.volume_paths = [Path(f'f{i+1}.tif') for i in range(4)]
    owner.current_volume_index = 2
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    owner.show_lineage_record = Mock()
    window = LineageTreeWindow(owner)
    assert window.display_labels['lone'] == '?1'
    assert 'frames: 4' in window.cards['lone'].toolTip()
    window.cards['lone'].setSelected(True)
    owner.show_lineage_record.assert_called_once_with(3, 0)
    assert not window.relationship_items
    window.close(); owner.close()


def test_consecutive_divisions_have_distinct_nodes_and_only_saved_edges():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    owner = QtWidgets.QWidget()
    owner._sequence_editable_cells_by_index = {
        0: [cell('C6')], 1: [cell('C13', 'C6'), cell('C14', 'C6')],
        2: [cell('C15', 'C14'), cell('C16', 'C14')]}
    owner.volume_paths = [Path(f'f{i+1}.tif') for i in range(3)]
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    window = LineageTreeWindow(owner)
    edges = [i.data(2) for i in window.relationship_items]
    assert set(edges) == {('C6','C13'), ('C6','C14'), ('C14','C15'), ('C14','C16')}
    assert len(edges) == len(set(edges))
    assert window.node_depths['C13'] == window.node_depths['C14'] == 1
    assert window.node_depths['C15'] == window.node_depths['C16'] == 2
    import math
    radius = lambda key: math.hypot(window.node_rects[key].center().x(), window.node_rects[key].center().y())
    assert math.isclose(radius('C13'), radius('C14'))
    assert radius('C13') < radius('C15')
    # Every visible line is a saved relationship, never a label leader.
    assert sum(i.data(1) == 'relationship' for i in window.scene.items()) == 4
    for edge in window.relationship_items:
        endpoints = edge.data(2)
        for key, rect in window.node_rects.items():
            if key not in endpoints:
                stroker = QtGui.QPainterPathStroker(); stroker.setWidth(2.5)
                assert not stroker.createStroke(edge.path()).intersects(rect)
    for key, rect in window.node_rects.items():
        assert window.cards[key].boundingRect().contains(rect.center())
    window.close(); owner.close()


def test_three_recorded_children_are_preserved_and_flagged_not_silently_repaired():
    tracks, children, warnings = lineage_tracks({0:[cell('M')], 1:[cell('A','M'),cell('B','M'),cell('C','M')]})
    assert len(children['M']) == 3
    assert any('3 recorded children' in w for w in warnings)
    with pytest.raises(ValueError, match='not a binary division'):
        division_selection(tracks, children, 'M')


def test_pending_single_record_waits_for_frame_and_rechecks_identity():
    from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
    from unittest.mock import Mock
    store = object()
    c = cell('target'); c.z, c.y, c.x = 1, 2, 3
    owner = SimpleNamespace(_sequence_store=store, volume_paths=['f1','f2'],
        current_volume_index=1, _loaded_volume_index=0, cells=[c], napari_viewer=None,
        _select_existing_cell=Mock())
    pending = (store, ('f1','f2'), 1, 0, ('target','target'))
    owner._pending_lineage_record = pending
    InitialStateBuilder._apply_pending_lineage_record(owner)
    owner._select_existing_cell.assert_not_called()
    owner._loaded_volume_index = 1
    InitialStateBuilder._apply_pending_lineage_record(owner)
    owner._select_existing_cell.assert_called_once_with(0)
    owner._select_existing_cell.reset_mock()
    owner._pending_lineage_record = pending
    owner.cells = [cell('different')]
    InitialStateBuilder._apply_pending_lineage_record(owner)
    owner._select_existing_cell.assert_not_called()


def test_saved_family_colors_and_late_disconnected_branch_remain_honest():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    owner = QtWidgets.QWidget()
    mother = cell('M'); mother.lineage_color_rgb = (1., 71 / 255, 232 / 255)
    late = cell('late'); late.lineage_color_rgb = (1., 71 / 255, 194 / 255)
    owner._sequence_editable_cells_by_index = {0: [mother], 1: [cell('M')],
        2: [cell('A', 'M'), cell('B', 'M')], 45: [late],
        48: [cell('L1', 'late'), cell('L2', 'late')]}
    owner.volume_paths = [Path(f't{i+1:03}.tif') for i in range(49)]
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    window = LineageTreeWindow(owner)
    assert window.cards['M'].pen().color().name() == '#ff47e8'
    assert window.cards['A'].pen().color().name() == '#ff47e8'
    assert window.cards['late'].pen().color().name() == '#ff47c2'
    assert window.late_roots == {'late'}
    assert window.frame_ranges['M'] == (1, 2)
    assert 'Branching roots at first annotated frame: 1' in window.caption.text()
    assert 'Later unconnected branches: 1' in window.caption.text()
    assert 'f46' in window.notice.text()
    assert 'not confirmed new founder families' in window.notice.text()
    assert all(edge.data(2) != ('M', 'late') for edge in window.relationship_items)
    for card in window.cards.values():
        for label in card.childItems():
            assert card.boundingRect().contains(label.mapRectToParent(label.boundingRect()))
    window.close(); owner.close()


def test_first_frame_navigation_does_not_confuse_division_with_track_birth():
    from unittest.mock import Mock
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    owner = QtWidgets.QWidget()
    owner._sequence_editable_cells_by_index = {i: [cell('M')] for i in range(5)}
    owner._sequence_editable_cells_by_index[5] = [cell('A', 'M'), cell('B', 'M')]
    owner.volume_paths = [Path(f't{i+1:03}.tif') for i in range(6)]
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    owner.open_synced_review = Mock(); owner._synced_review_window = Mock()
    owner.show_lineage_record = Mock()
    window = LineageTreeWindow(owner)
    window.cards['M'].setSelected(True)
    owner._synced_review_window.show_lineage_event.assert_called_once_with((4, 0), [(5, 0), (5, 1)])
    assert 'Track frames 1–5' in window.status.text()
    assert window.first_button.isEnabled()
    window.first_button.click()
    owner.show_lineage_record.assert_called_once_with(0, 0)
    window.last_button.click()
    assert owner.show_lineage_record.call_args.args == (4, 0)
    owner._sequence_store = object()
    window.first_button.click()
    assert owner.show_lineage_record.call_count == 2
    window.scene.clearSelection()
    assert window.selected_key is None
    assert not window.first_button.isEnabled()
    window.close(); owner.close()


def test_single_successor_and_parent_link_show_boundary_not_other_division():
    from unittest.mock import Mock
    import copy
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    owner = QtWidgets.QWidget()
    grouped = {i: [cell('C36')] for i in range(45, 48)}
    grouped.update({i: [cell('C61', 'C36')] for i in range(48, 57)})
    grouped[57] = [cell('C64', 'C61'), cell('C65', 'C61')]
    before = copy.deepcopy(grouped)
    owner._sequence_editable_cells_by_index = grouped
    owner.volume_paths = [Path(f't{i+1:03}.tif') for i in range(58)]
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    owner.open_synced_review = Mock(); owner._synced_review_window = Mock()
    owner.show_lineage_record = Mock()
    window = LineageTreeWindow(owner)
    window.cards['C36'].setSelected(True)
    show = owner._synced_review_window.show_lineage_event
    show.assert_called_once_with((47, 0), [(48, 0)])
    assert 'Recorded link: 48 → 49' in window.status.text()
    assert not window.parent_button.isEnabled()
    window.scene.clearSelection()
    window.cards['C61'].setSelected(True)
    assert show.call_args.args == ((56, 0), [(57, 0), (57, 1)])
    assert 'Recorded division: 57 → 58' in window.status.text()
    window.parent_button.click()
    assert show.call_args.args == ((47, 0), [(48, 0)])
    assert 'Selected parent link: 48 → 49' in window.status.text()
    assert grouped == before
    window.close(); owner.close()
