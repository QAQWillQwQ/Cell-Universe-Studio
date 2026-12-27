"""Closing an editor cannot leave shared updates waiting for its drag forever."""
import os
from types import SimpleNamespace
from unittest.mock import Mock, call

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from qtpy import QtCore, QtTest, QtWidgets

from celluniverse_napari_app.editor.annotation_updates import AnnotationViewUpdates


@pytest.fixture(scope='module')
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class Owner(QtCore.QObject):
    def __init__(self):
        super().__init__()
        self.current_volume_index = 0
        self._canvas_refresh_closed = False
        self._sequence_editable_cells_by_index = {0: [object()]}
        self._gallery_ring_cache_by_index = {0: 'old geometry'}
        self._refresh_annotation_view_from_model = Mock()
        self._synced_review_window = SimpleNamespace(_closed=False, refresh_from_model=Mock())
        self._lineage_tree_window = SimpleNamespace(refresh_from_model=Mock())


def dragging_source():
    source = QtCore.QObject()
    source.current_volume_index = 0
    source._dragging_control_point = 0
    source._axis_handle_drag = SimpleNamespace(state=object())
    source._cell_rotation_drag_active = True
    source._canvas_refresh_closed = False
    return source


def wait_for_timer(app):
    QtTest.QTest.qWait(130)
    app.processEvents()


def test_closed_drag_source_publishes_final_state_and_stops(app):
    owner, source = Owner(), dragging_source()
    updates = AnnotationViewUpdates(owner)
    updates.request(source)
    wait_for_timer(app)
    owner._refresh_annotation_view_from_model.assert_called_once_with(live=True)
    owner._lineage_tree_window.refresh_from_model.assert_not_called()
    assert updates.timer.isActive()

    # Closing may leave every gesture flag set. It must end the pending preview
    # even when no further movement or mouse-release event can arrive.
    source._canvas_refresh_closed = True
    wait_for_timer(app)
    assert owner._refresh_annotation_view_from_model.call_args_list == [
        call(live=True), call(live=False)]
    owner._synced_review_window.refresh_from_model.assert_called_with(frames=None)
    owner._lineage_tree_window.refresh_from_model.assert_called_once_with()
    assert owner._gallery_result_cells == [(0, owner._sequence_editable_cells_by_index[0][0])]
    assert owner._gallery_ring_cache_by_index == {}
    assert not updates.timer.isActive()
    assert updates.sources == set()
    assert not updates.dispatching


def test_closed_owner_cancels_pending_update(app):
    owner, source = Owner(), dragging_source()
    updates = AnnotationViewUpdates(owner)
    updates.request(source)
    owner._canvas_refresh_closed = True
    wait_for_timer(app)
    owner._refresh_annotation_view_from_model.assert_not_called()
    owner._synced_review_window.refresh_from_model.assert_not_called()
    owner._lineage_tree_window.refresh_from_model.assert_not_called()
    assert not updates.timer.isActive()
    assert updates.sources == set()
    updates.request(source)
    assert not updates.timer.isActive()
    assert updates.sources == set()


def test_non_geometry_edit_in_same_batch_still_publishes_every_frame(app):
    owner, source = Owner(), dragging_source()
    updates = AnnotationViewUpdates(owner)
    source.current_volume_index = 1
    source._dragging_control_point = 2
    updates.request(source)
    source._axis_handle_drag.state = source._dragging_control_point = None
    source._cell_rotation_drag_active = False
    updates.finish_gesture()
    updates.request(owner)
    app.processEvents()
    owner._refresh_annotation_view_from_model.assert_called_once_with(live=False)
    owner._synced_review_window.refresh_from_model.assert_called_once_with(frames=None)
    owner._lineage_tree_window.refresh_from_model.assert_called_once_with()
    assert owner._gallery_ring_cache_by_index == {}
