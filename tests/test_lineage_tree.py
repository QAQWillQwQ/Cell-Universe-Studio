import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
from types import SimpleNamespace
import pytest
from PyQt5 import QtWidgets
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
