import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
from types import SimpleNamespace
import pytest
from PyQt5 import QtWidgets, QtGui, QtCore
from celluniverse_napari_app.editor.lineage_tree import lineage_tracks, division_selection, LineageTreeWindow


@pytest.fixture(scope='session', autouse=True)
def lineage_application():
    # Qt supports one application lifetime per process. Local references in
    # individual tests must not repeatedly destroy and recreate QApplication
    # while deferred widgets from earlier tests still exist.
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app
    for widget in app.topLevelWidgets():
        widget.close()
        widget.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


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


def test_actual_size_centers_a_record_instead_of_empty_radial_center():
    from unittest.mock import Mock
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    owner = QtWidgets.QWidget()
    owner._sequence_editable_cells_by_index = {i: [cell('A'), cell('B')] for i in range(80)}
    owner.volume_paths = [Path(f'f{i+1}.tif') for i in range(80)]
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    owner.show_lineage_record = Mock()
    window = LineageTreeWindow(owner); window.show(); app.processEvents(); window.fit()
    window.actual_size(); app.processEvents()
    assert window.view.viewport().rect().contains(window.view.mapFromScene(window.positions[('A', 0, 0)]))
    target = ('B', 79, 1)
    window.cards[target].setSelected(True)
    window.actual_size(); app.processEvents()
    assert window.view.viewport().rect().contains(window.view.mapFromScene(window.positions[target]))
    window.close(); owner.close()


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
    cards = list(window.cards.values())
    assert len(cards) == 3
    for card in cards:
        metrics = QtGui.QFontMetricsF(card.font)
        assert card.card_rect.width() >= metrics.horizontalAdvance(card.label)
        assert card.card_rect.height() >= metrics.height()
        assert card.boundingRect().contains(card.card_rect)
        rect = card.mapRectToScene(card.card_rect)
        for other in cards:
            if other is not card:
                assert not rect.intersects(other.mapRectToScene(other.card_rect))
    assert long_name in window.cards[(long_name, 1, 0)].toolTip()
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
    labels = list(window.node_rects.values())
    assert len(window.cards) == sum(map(len, grouped.values())) == 60
    assert {(r.center().x() > 0, r.center().y() > 0) for r in labels} == {(False,False),(False,True),(True,False),(True,True)}
    for i, rect in enumerate(labels):
        assert all(not rect.intersects(other) for other in labels[i+1:])
    bounds = window.scene.sceneRect()
    assert .8 < bounds.width() / bounds.height() < 1.25
    assert all(card.isVisible() for card in window.cards.values())
    assert len(set(window.record_labels.values())) == 60
    assert window.view.transform().m11() > 0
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
    owner.show_lineage_record = Mock(); owner.open_synced_review = Mock()
    window = LineageTreeWindow(owner)
    assert window.record_labels[('lone', 0, 0)].startswith('C')
    assert window.record_labels[('lone', 3, 0)].startswith('?')
    assert set(window.cards) == {('lone', 0, 0), ('lone', 3, 0)}
    window.cards[('lone', 3, 0)].setSelected(True)
    owner.show_lineage_record.assert_called_once_with(3, 0)
    owner.open_synced_review.assert_not_called()
    assert all(edge.data(1) == 'gap' for edge in window.relationship_items)
    assert not window.event_button.isEnabled()
    window.show_abnormal.setChecked(False)
    assert set(window.cards) == {('lone', 0, 0)} and not window.relationship_items
    window.show_abnormal.setChecked(True)
    assert set(window.cards) == {('lone', 0, 0), ('lone', 3, 0)}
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
    edges = [(tuple(i.data(2)[0]), tuple(i.data(2)[1])) for i in window.relationship_items]
    expected = {
        (('C6',0,0), ('C13',1,0)), (('C6',0,0), ('C14',1,1)),
        (('C14',1,1), ('C15',2,0)), (('C14',1,1), ('C16',2,1))}
    assert set(edges) == expected
    assert len(edges) == len(set(edges))
    import math
    radius = lambda key: math.hypot(window.positions[key].x(), window.positions[key].y())
    assert math.isclose(radius(('C13',1,0)), radius(('C14',1,1)))
    assert radius(('C13',1,0)) < radius(('C15',2,0))
    assert all(i.data(1) == 'parent' for i in window.relationship_items)
    for edge in window.relationship_items:
        endpoints = tuple(tuple(k) for k in edge.data(2))
        for key, rect in window.node_rects.items():
            if key not in endpoints:
                stroker = QtGui.QPainterPathStroker(); stroker.setWidth(2.5)
                assert not stroker.createStroke(edge.path()).intersects(rect)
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
    assert window.cards[('M',0,0)].color.name() == '#ff47e8'
    assert window.cards[('A',2,0)].color.name() == '#ff47e8'
    review_color = window.cards[('late',45,0)].color.name()
    assert review_color not in ('#ff47c2', '#ff47e8')
    assert window.cards[('L1',48,0)].color.name() == review_color
    assert 'Unconnected branch' in window.cards[('L1',48,0)].toolTip()
    assert late.lineage_color_rgb == (1., 71 / 255, 194 / 255)
    assert window.late_roots == {'late'}
    assert window.frame_ranges['M'] == (1, 2)
    assert all(tuple(edge.data(2)[0])[0] != 'M' or tuple(edge.data(2)[1])[0] != 'late'
               for edge in window.relationship_items)
    assert window.frame_radii[46] > window.frame_radii[3]
    window.close(); owner.close()


def test_detached_components_get_distinct_stable_colors_and_rejoin_the_family():
    from celluniverse_napari_app.editor.lineage_tree import component_review_colors
    from copy import deepcopy
    tracks = {key: {'color': color} for key, color in (
        ('founderA', (0., 1., .82)), ('founderB', (1., 0., .82)),
        ('persistentA', (.2, .47, 1.)), ('persistentB', (.6, 1., 0.)),
        ('lateA', (0., 1., .82)), ('lateB', (0., 1., .82)),
        ('lateC', (1., 0., .82)), ('lateD', (1., 0., .82)))}
    before = deepcopy(tracks)
    late = {'lateA', 'lateB', 'lateC', 'lateD'}
    colors = component_review_colors(tracks, list(tracks), late)
    assert len(set(colors.values())) == len(tracks)
    assert colors == component_review_colors(dict(reversed(list(tracks.items()))), list(reversed(tracks)), late)
    for a in late:
        for b in colors:
            if a != b:
                rgb1 = QtGui.QColor(colors[a]).getRgbF()[:3]
                rgb2 = QtGui.QColor(colors[b]).getRgbF()[:3]
                assert sum((x-y)**2 for x,y in zip(rgb1,rgb2)) ** .5 > .3
    assert tracks == before

    owner = QtWidgets.QWidget()
    a, late_cell = cell('A'), cell('late')
    a.lineage_color_rgb = late_cell.lineage_color_rgb = (0., 1., .82)
    owner._sequence_editable_cells_by_index = {0:[a], 1:[late_cell], 2:[cell('daughter','late')]}
    owner.volume_paths = [Path(f'f{i+1}.tif') for i in range(3)]
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    window = LineageTreeWindow(owner)
    independent = window.cards[('late',1,0)].color.name()
    assert independent != window.cards[('A',0,0)].color.name()
    assert window.cards[('daughter',2,0)].color.name() == independent
    window.rebuild()
    assert window.cards[('late',1,0)].color.name() == independent
    # A confirmed parent link removes the review override on the next refresh.
    late_cell.source_parent_id = 'A'
    window.rebuild()
    assert not window.late_roots
    assert {card.color.name() for card in window.cards.values()} == {'#00ffd1'}
    window.close(); owner.close()


def test_record_click_and_explicit_division_preserve_all_track_frames():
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
    assert set(window.cards) == {('M',i,0) for i in range(5)} | {('A',5,0),('B',5,1)}
    window.cards[('M',2,0)].setSelected(True)
    owner.show_lineage_record.assert_called_once_with(2,0)
    owner.open_synced_review.assert_not_called()
    assert window.event_button.isEnabled()
    window.event_button.click()
    owner._synced_review_window.show_lineage_event.assert_called_once_with((4,0), [(5,0),(5,1)])
    window.first_button.click()
    assert owner.show_lineage_record.call_args.args == (0,0)
    window.last_button.click()
    assert owner.show_lineage_record.call_args.args == (4,0)
    owner._sequence_store = object()
    window.first_button.click()
    assert owner.show_lineage_record.call_count == 3
    window.scene.clearSelection()
    assert window.selected_key is None
    assert not window.first_button.isEnabled()
    window.close(); owner.close()


@pytest.mark.parametrize("panel_width", [300, 550])
def test_embedded_record_controls_show_labels_and_open_selected_parent(panel_width):
    from unittest.mock import Mock
    from celluniverse_napari_app.diagnostics.live_monitor_views import LiveMonitorViews
    app = QtWidgets.QApplication.instance()
    owner = QtWidgets.QWidget()
    owner.volume_paths = [Path('t001.tif'), Path('t002.tif')]
    owner._sequence_editable_cells_by_index = {0: [cell('M')], 1: [cell('A', 'M'), cell('B', 'M')]}
    owner._sequence_store = object()
    owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    owner.show_monitor_connection = Mock()
    QtWidgets.QVBoxLayout(owner)
    tree = LineageTreeWindow(owner, embedded=True)
    LiveMonitorViews._replace(owner, tree)
    owner.resize(panel_width, 360)
    owner.show()
    app.processEvents()
    try:
        assert not tree.parent_button.isEnabled()
        tree.cards['A', 1, 0].setSelected(True)
        app.processEvents()
        for button in tree.record_buttons:
            assert button.isVisible()
            assert button.width() >= button.fontMetrics().horizontalAdvance(button.text()) + 8
            assert tree.rect().contains(button.geometry())
        tree.parent_button.click()
        owner.show_monitor_connection.assert_called_once_with((0, 0), [(1, 0)])
    finally:
        owner.close()


def test_single_successor_and_parent_link_are_separate_from_exact_record_click():
    from unittest.mock import Mock
    import copy
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    owner = QtWidgets.QWidget()
    grouped = {i: [cell('C36')] for i in range(45,48)}
    grouped.update({i: [cell('C61','C36')] for i in range(48,57)})
    grouped[57] = [cell('C64','C61'), cell('C65','C61')]
    before = copy.deepcopy(grouped)
    owner._sequence_editable_cells_by_index = grouped
    owner.volume_paths = [Path(f't{i+1:03}.tif') for i in range(58)]
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    owner.open_synced_review = Mock(); owner._synced_review_window = Mock()
    owner.show_lineage_record = Mock()
    window = LineageTreeWindow(owner)
    window.cards[('C36',45,0)].setSelected(True)
    owner.show_lineage_record.assert_called_once_with(45,0)
    show = owner._synced_review_window.show_lineage_event
    show.assert_not_called()
    window.event_button.click()
    show.assert_called_once_with((47,0), [(48,0)])
    assert not window.parent_button.isEnabled()
    window.scene.clearSelection()
    window.cards[('C61',51,0)].setSelected(True)
    assert owner.show_lineage_record.call_args.args == (51,0)
    window.event_button.click()
    assert show.call_args.args == ((56,0), [(57,0),(57,1)])
    window.parent_button.click()
    assert show.call_args.args == ((47,0), [(48,0)])
    assert grouped == before
    window.close(); owner.close()


def test_nondividing_tracks_show_every_frame_on_shared_time_rings():
    from unittest.mock import Mock
    import math
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    owner = QtWidgets.QWidget()
    grouped = {i: [cell('persistent'), cell('normal')] for i in range(8)}
    owner._sequence_editable_cells_by_index = grouped
    owner.volume_paths = [Path(f't{i+1:03}.tif') for i in range(8)]
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    owner.show_lineage_record = Mock(); owner.open_synced_review = Mock()
    window = LineageTreeWindow(owner)
    expected = {('persistent',i,0) for i in range(8)} | {('normal',i,1) for i in range(8)}
    assert set(window.cards) == expected
    assert len(window.relationship_items) == 14
    assert all(edge.data(1) == 'continuation' for edge in window.relationship_items)
    for i in range(8):
        a,b = window.positions[('persistent',i,0)],window.positions[('normal',i,1)]
        assert math.isclose(math.hypot(a.x(),a.y()), math.hypot(b.x(),b.y()))
        assert math.isclose(math.hypot(a.x(),a.y()), window.frame_radii[i+1])
    for edge in window.relationship_items:
        source,target = edge.data(2)
        assert source[0] == target[0]
        assert target[1] == source[1]+1
    window.cards[('persistent',4,0)].setSelected(True)
    owner.show_lineage_record.assert_called_once_with(4,0)
    owner.open_synced_review.assert_not_called()
    window.show(); app.processEvents(); window.fit()
    assert all(card.isVisible() for card in window.cards.values())
    window.close(); owner.close()


@pytest.mark.parametrize('change', ['reorder', 'delete', 'duplicate'])
def test_record_click_rechecks_identity_after_edits(change):
    from unittest.mock import Mock
    import copy
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    owner = QtWidgets.QWidget()
    owner._sequence_editable_cells_by_index = {
        0: [cell('M')], 1: [cell('A','M'), cell('B','M')]}
    owner.volume_paths = [Path('t001.tif'), Path('t002.tif')]
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    owner.show_lineage_record = Mock()
    window = LineageTreeWindow(owner)
    replacement = {'reorder': [cell('B','M'), cell('A','M')],
                   'delete': [cell('A','M')],
                   'duplicate': [cell('A','M'), cell('B','M'), cell('B','M')]}[change]
    owner._sequence_editable_cells_by_index[1] = replacement
    before = copy.deepcopy(owner._sequence_editable_cells_by_index)
    window.cards[('B',1,1)].setSelected(True)
    if change == 'reorder':
        owner.show_lineage_record.assert_called_once_with(1,0)
    else:
        owner.show_lineage_record.assert_not_called()
        assert 'removed' in window.status.text() or 'duplicate' in window.status.text()
    assert owner._sequence_editable_cells_by_index == before
    window.close(); owner.close()


def test_3d_branch_colors_match_tree_and_restore_after_link():
    from celluniverse_napari_app.editor.lineage_tree import BranchReviewColors, component_review_colors
    from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
    from celluniverse_napari_app.editor.synced_review import SynchronizedReviewWindow
    a, b, detached, daughter = cell('A'), cell('B'), cell('D'), cell('E', 'D')
    for c in (a, detached, daughter): c.lineage_color_rgb = (0., 1., 1.)
    b.lineage_color_rgb = (1., 0., 1.)
    grouped = {0: [a, b], 2: [detached], 3: [daughter]}
    cache = BranchReviewColors()
    assert cache.update(grouped)
    tracks, _, _ = lineage_tracks(grouped)
    expected = QtGui.QColor(component_review_colors(tracks, ['A','B','D'], {'D'})['D']).getRgbF()[:3]
    assert cache.color(detached) == cache.color(daughter) == expected
    assert cache.color(a) is None and not cache.update(grouped)
    owner = SimpleNamespace(_branch_review_colors=cache)
    owner._branch_review_color = lambda c: cache.color(c)
    assert InitialStateBuilder._rgba_for_cell(owner, detached, alpha=.6) == (*expected, .6)
    review = SimpleNamespace(_frame_numbers_by_index=[1,2,3,4], sequence_indices=[0,2,3], review_cells=grouped, _review_color_palette=None,
                             editor=SimpleNamespace(_sequence_editable_cells_by_index=grouped))
    assert SynchronizedReviewWindow.color_for_cell(review, detached, 2) == expected
    detached.source_parent_id = 'A'
    assert cache.update(grouped)
    assert cache.color(detached) is None and cache.color(daughter) is None
    assert detached.lineage_color_rgb == (0., 1., 1.)


def test_early_endpoints_exclude_divisions_final_records_and_abnormal_ends():
    from celluniverse_napari_app.editor.lineage_tree import early_terminal_tracks
    tracks = {k: dict(records=[(f, 0)], abnormal_records=[]) for k, f in [('mother',0),('early',2),('final',4),('abnormal',1)]}
    tracks['abnormal']['abnormal_records'] = [(1,0)]
    assert early_terminal_tracks(tracks, {'mother':['early']},4) == {'early':(2,0)}


def test_reverse_navigation_focuses_exact_frame_without_editor_callback(lineage_application):
    from unittest.mock import Mock
    app = lineage_application
    owner = QtWidgets.QWidget()
    owner._sequence_editable_cells_by_index = {i: [cell('A'), cell('B')] for i in range(80)}
    owner.volume_paths = [Path(f'f{i+1}.tif') for i in range(80)]
    owner._sequence_store = object(); owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    owner.show_lineage_record = Mock()
    window = LineageTreeWindow(owner)
    try:
        window.show()
        assert window.focus_record(79, 1)
        # The queued initial fit must not override this explicit focus.
        app.processEvents()
        target = ('B', 79, 1)
        assert window.selected_record == target
        assert window.scene.selectedItems() == [window.cards[target]]
        assert window.view.viewport().rect().contains(window.view.mapFromScene(window.positions[target]))
        assert window.view.transform().m11() == 1
        assert any(label['key'] == target for label in window.view.screen_callouts())
        owner.show_lineage_record.assert_not_called()
        assert not window.focus_record(80, 1)
        assert window.selected_record == target
        window.cards[('A', 0, 0)].setSelected(True)
    finally:
        window.close(); owner.close()


def test_linked_abnormal_merge_and_split_share_a_sector_and_color():
    from celluniverse_napari_app.editor.synced_review import SynchronizedReviewWindow
    from celluniverse_napari_app.editor.lineage_tree import BranchReviewColors

    def marked(name, obs, sources=()):
        c = cell(name)
        c.cell_labels = ('Abnormal Spheroid',)
        c.abnormal_observation_id = obs
        c.abnormal_sources = sources
        return c

    a, b = marked('M004', 'a'), marked('M005', 'b')
    merged = marked('merged', 'm', ('a', 'b'))
    left, right = marked('left', '', ('m',)), marked('right', '', ('m',))
    other = marked('independent', 'z')
    grouped = {0: [a, cell('normal'), other, b], 1: [merged, cell('normal')],
               2: [left, cell('normal'), right]}
    owner = QtWidgets.QWidget()
    owner.volume_paths = [Path(f'f{i}.tif') for i in (10, 11, 12)]
    owner._sequence_editable_cells_by_index = grouped
    owner._sequence_store = object()
    owner._gallery_csv_sources = []
    owner._store_sequence_editable_cells = lambda: None
    window = LineageTreeWindow(owner)
    review = SimpleNamespace(_frame_numbers_by_index=[10,11,12], sequence_indices=[0,1,2],
                             review_cells=grouped, _review_color_palette=None)
    rgb = SynchronizedReviewWindow.color_for_cell(review, a, 0)
    color = QtGui.QColor.fromRgbF(*rgb).name()
    family_angles, outside_angles = [], []
    for key, item in window.cards.items():
        _, frame, row = key
        c = grouped[frame][row]
        if c in (a,b,merged,left,right):
            family_angles.append(window.node_angles[key])
            assert SynchronizedReviewWindow.color_for_cell(review, c, frame) == rgb
            assert QtGui.QColor(item.color).name() == color
        else:
            outside_angles.append(window.node_angles[key])
    assert all(angle < min(family_angles) or angle > max(family_angles) for angle in outside_angles)
    abnormal = [item for item in window.relationship_items if item.data(1) == 'abnormal']
    assert len(abnormal) == 4 and all(item.pen().color().name() == color for item in abnormal)
    cache = BranchReviewColors()
    cache.update(grouped, [10,11,12])
    merged.abnormal_sources = ('a',)
    assert cache.update(grouped, [10,11,12])
    assert cache.color(b) != cache.color(a) == cache.color(right)
    window.close()
