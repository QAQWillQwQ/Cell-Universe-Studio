"""Shared model updates must not write stale editor data or move tree view."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_DISABLE_GLASS', '1')

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.editor.lineage_tree import LineageTreeWindow


@pytest.fixture(scope='module')
def app():
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield application
    application.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def cell(name, row, parent=''):
    return SimpleNamespace(name=name, source_node_id=name, source_parent_id=parent,
        manual_lineage_linked=True, source_csv_row=row, source_template_csv_row=row,
        x=1., y=2., z=3., a=4., cell_labels=(), object_category='', description='')


@pytest.fixture
def tree(app):
    owner = QtWidgets.QWidget()
    owner._sequence_editable_cells_by_index = {0: [cell('M', 10)],
        1: [cell('A', 11, 'M'), cell('B', 12, 'M')]}
    owner.volume_paths = [Path('f1.tif'), Path('f2.tif')]
    owner._sequence_store = object()
    owner._gallery_csv_sources = [Path('example.csv')]
    owner._store_sequence_editable_cells = Mock()
    owner.show_lineage_record = Mock()
    window = LineageTreeWindow(owner)
    window.show()
    app.processEvents()
    yield owner, window
    window.close(); owner.close()
    owner.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def forbid_editor_writes(owner):
    owner._store_sequence_editable_cells = Mock(side_effect=AssertionError('Observer wrote stale editor cells'))
    owner.show_lineage_record.reset_mock()


def test_return_to_unchanged_tree_and_visible_pair_avoids_reopening(tree):
    from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
    owner, window = tree
    owner._lineage_tree_window = window
    previous = window.cards
    assert InitialStateBuilder.open_lineage_tree(owner) is window
    assert window.cards is previous
    owner.open_synced_review = Mock()
    review = owner._synced_review_window = Mock(_closed=False, pane_count=2)
    window.show_connection((0, 0), [(1, 0), (1, 1)], 'M', 'Division')
    owner.open_synced_review.assert_not_called()
    review.show_lineage_event.assert_called_once_with((0, 0), [(1, 0), (1, 1)])
    review.activateWindow.assert_called_once()


@pytest.mark.parametrize('change', ['none', 'reordered', 'renamed', 'new_selection', 'other_dataset', 'cancel'])
def test_only_sync_loads_until_editor_returns_and_stale_picks_are_dropped(tree, change, monkeypatch):
    from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
    owner, window = tree
    cells = owner._sequence_editable_cells_by_index
    owner._pending_auto_result = None
    owner._canvas_refresh_closed = owner._sequence_playback_active = False
    owner._stop_sequence_playback = Mock()
    owner._focus_editor_lineage_record = Mock()
    owner.set_sequence_index = Mock()
    owner.isVisible = lambda: True
    review = owner._synced_review_window = Mock(_closed=False, review_cells=cells)
    review.selected_objects.return_value = [(1, 1)]
    InitialStateBuilder.show_lineage_record(owner, 1, 1)
    review.show_lineage_record.assert_called_once_with(1, 1)
    owner.set_sequence_index.assert_not_called()
    owner._focus_editor_lineage_record.assert_not_called()
    if change == 'reordered':
        cells[1].reverse()
    elif change == 'renamed':
        cells[1][1].source_node_id = 'new'
    elif change == 'new_selection':
        review.selected_objects.return_value = [(1, 0)]
    elif change == 'other_dataset':
        owner._sequence_store = object()
    elif change == 'cancel':
        owner._focus_editor_lineage_record.side_effect = ValueError('Frame navigation was cancelled')
    monkeypatch.setattr(QtWidgets.QApplication, 'activeWindow', lambda: owner)
    InitialStateBuilder._resume_lineage_target(owner)
    InitialStateBuilder._resume_lineage_target(owner)
    if change in ('none', 'cancel'):
        owner._focus_editor_lineage_record.assert_called_once_with(1, 1, cells[1], cells[1][1])
    else:
        owner._focus_editor_lineage_record.assert_not_called()


def viewport(window):
    return QtGui.QTransform(window.view.transform()), window.view.mapToScene(window.view.viewport().rect().center())


def assert_viewport(window, before):
    transform, center = viewport(window)
    assert transform == before[0]
    # QGraphicsView scrollbars use integer screen pixels.
    delta = window.view.mapFromScene(center) - window.view.mapFromScene(before[1])
    assert abs(delta.x()) <= 1 and abs(delta.y()) <= 1


def test_geometry_and_equivalent_undo_do_not_rebuild_tree(tree):
    owner, window = tree
    before = dict(window.cards)
    forbid_editor_writes(owner)
    owner._sequence_editable_cells_by_index[1][0].x += 20
    owner._sequence_editable_cells_by_index[1][0].a += 5
    assert not window.refresh_from_model()
    owner._sequence_editable_cells_by_index = deepcopy(owner._sequence_editable_cells_by_index)
    assert not window.refresh_from_model()
    assert window.cards == before
    assert window._record_cells[('A', 1, 0)] is owner._sequence_editable_cells_by_index[1][0]
    owner._store_sequence_editable_cells.assert_not_called()


def test_annotation_refresh_preserves_selection_view_and_does_not_navigate(tree, app):
    owner, window = tree
    window.cards[('A', 1, 0)].setSelected(True)
    window.view.setTransform(QtGui.QTransform().scale(.8, .8))
    window.view.centerOn(120, -60)
    before = viewport(window)
    forbid_editor_writes(owner)
    record = owner._sequence_editable_cells_by_index[1][0]
    record.cell_labels = ('Abnormal Spheroid', 'Review later')
    record.object_category = 'Unknown'
    record.description = 'Check this observation'
    assert window.refresh_from_model()
    app.processEvents()  # No deferred fit may reset the view afterwards.
    assert window.selected_record == ('A', 1, 0)
    assert window.record_labels[window.selected_record].startswith('?')
    tip = window.cards[window.selected_record].toolTip()
    assert all(value in tip for value in ('Review later', 'Unknown', 'Check this observation'))
    assert_viewport(window, before)
    owner._store_sequence_editable_cells.assert_not_called()
    owner.show_lineage_record.assert_not_called()


def test_link_identity_change_and_undo_keep_observation_selected(tree):
    owner, window = tree
    window.cards[('B', 1, 1)].setSelected(True)
    undo = deepcopy(owner._sequence_editable_cells_by_index)
    forbid_editor_writes(owner)
    record = owner._sequence_editable_cells_by_index[1][1]
    record.source_node_id = record.name = 'D'
    record.source_parent_id = ''
    assert window.refresh_from_model()
    assert window.selected_record == ('D', 1, 1)
    assert window.children == {'M': ['A']}
    owner._sequence_editable_cells_by_index = undo
    assert window.refresh_from_model()
    assert window.selected_record == ('B', 1, 1)
    assert window.children == {'M': ['A', 'B']}
    assert len(window.relationship_items) == 2
    owner.show_lineage_record.assert_not_called()


def test_deletion_reindex_and_undo_never_select_a_different_cell(tree):
    owner, window = tree
    window.cards[('B', 1, 1)].setSelected(True)
    undo = deepcopy(owner._sequence_editable_cells_by_index)
    forbid_editor_writes(owner)
    del owner._sequence_editable_cells_by_index[1][0]
    window.refresh_from_model()
    assert window.selected_record == ('B', 1, 0)
    del owner._sequence_editable_cells_by_index[1][0]
    window.refresh_from_model()
    assert window.selected_record is None
    assert not window.scene.selectedItems()
    owner._sequence_editable_cells_by_index = undo
    window.refresh_from_model()
    assert window.selected_record == ('B', 1, 1)
    assert not window.cards[('A', 1, 0)].isSelected()
    owner.show_lineage_record.assert_not_called()
