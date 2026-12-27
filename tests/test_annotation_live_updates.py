"""Real editor layers follow shared edits without reopening or manual Refresh."""
from __future__ import annotations

import csv
import os
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_DISABLE_GLASS', '1')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')

import numpy as np
import pytest
from qtpy import QtCore, QtTest, QtWidgets

from test_synced_workspace_parity import ModelViewer, MemoryStore
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, MANUAL_CENTER_LAYER_NAME
from celluniverse_napari_app.editor.lineage_tree import LineageTreeWindow
from celluniverse_napari_app.editor.synced_review import SynchronizedReviewWindow
from celluniverse_napari_app.tracking.manual_lineage import initialize_roots


class ImportedMemoryStore(MemoryStore):
    def prepare_gallery_playback_cache(self, indices):
        size = sum(self.arrays[index].nbytes for index in indices)
        return len(indices), size, size


@pytest.fixture(scope='module')
def app():
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield application
    application.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def settle(app):
    # Deliver normal queued model notifications; never call a refresh method.
    for _ in range(4):
        app.processEvents()


@pytest.fixture
def workspace(app, tmp_path):
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {'CELL_GENESIS_RECOVERY_DIR': str(tmp_path / 'recovery')}))
        stack.enter_context(patch('napari.Viewer', ModelViewer))
        owner = InitialStateBuilder(settings=QtCore.QSettings(str(tmp_path / 'ui.ini'), QtCore.QSettings.IniFormat))
        owner._recovery_prompt_handled = owner._close_approved = True
        owner.volume_paths = [tmp_path / f't{i + 1:03}.tif' for i in range(5)]
        owner._sequence_store = ImportedMemoryStore()
        owner._sequence_shape = MemoryStore.shape
        owner.volume = owner._sequence_store.peek(0)
        owner.volume_path = owner.volume_paths[0]
        owner._volume_contrast_limits = (0., 10.)
        for spin in (owner.voxel_x, owner.voxel_y, owner.voxel_z):
            with QtCore.QSignalBlocker(spin):
                spin.setValue(1.)
        source = tmp_path / 'shared.csv'
        rows = [dict(file=f't{frame:03}.tif', name=name, x=x, y=5, z=3,
                     aRadius=2, bRadius=2, cRadius=1)
                for frame, name, x in ((1, 'M', 6), (2, 'A', 5), (2, 'B', 9))]
        with source.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        owner.load_gallery_result_cells_csv(source)
        initialize_roots(owner._sequence_editable_cells_by_index)
        owner._manual_lineage_mode = owner._gallery_lineage_editable = True
        owner.napari_viewer = ModelViewer(ndisplay=3)
        owner._sync_napari_volume(force=False)
        owner._reload_list(select=0, refresh=False)
        owner._sync_napari_cells()
        review = SynchronizedReviewWindow(owner, 2)
        owner._synced_review_window = review
        tree = LineageTreeWindow(owner)
        owner._lineage_tree_window = tree
        tree.show()
        settle(app)
        left, right = review.panes
        left.editor.focus_review_cell_for_edit(0)
        right.editor.focus_review_cell_for_edit(0)
        state = SimpleNamespace(owner=owner, review=review, tree=tree,
                                left=left, right=right, source=source)
        try:
            yield state
        finally:
            left.editor._dragging_control_point = None
            right.editor._dragging_control_point = None
            owner._canvas_refresh_closed = True
            tree.close()
            owner._lineage_tree_window = None
            review.close()
            owner._synced_review_window = None
            review.deleteLater()
            owner.close(); owner.deleteLater()
            settle(app)
            app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def center(editor):
    return np.asarray(editor.napari_viewer.layers['selected 3D center and XYZ handles'].data)[0].copy()


def camera(viewer):
    return (tuple(viewer.camera.center), tuple(viewer.camera.angles), viewer.camera.zoom)


def test_geometry_and_undo_reach_other_views_without_tiff_reload(workspace, app):
    w = workspace
    old = center(w.owner)
    before_frames = [w.owner.current_volume_index, *[pane.frame_index for pane in w.review.panes]]
    viewers = [w.owner.napari_viewer, *[pane.viewer for pane in w.review.panes]]
    before_cameras = [camera(viewer) for viewer in viewers]
    images = [w.owner._napari_volume_layer(), *[pane.image for pane in w.review.panes]]
    original_arrays = [image.data for image in images]
    old_cards = dict(w.tree.cards)
    with patch.object(w.owner._sequence_store, 'load', side_effect=AssertionError('Edit reread TIFF')), \
            patch.object(w.owner, '_sync_napari_volume', side_effect=AssertionError('Edit republished image')):
        w.left.editor.nudge_selected(dx=1)
        settle(app)
        np.testing.assert_allclose(center(w.owner), old + [0, 0, 1])
        assert w.owner.cells is w.owner._sequence_editable_cells_by_index[0]
        assert w.tree.cards == old_cards  # Geometry has no tree topology effect.
        w.owner.nudge_selected(dy=1)
        settle(app)
        np.testing.assert_allclose(center(w.left.editor), old + [0, 1, 1])
        replaced = w.left.editor.cells
        w.owner.undo_last_lineage_repair()
        settle(app)
        assert w.left.editor.cells is w.owner._sequence_editable_cells_by_index[0]
        assert w.left.editor.cells is not replaced
        np.testing.assert_allclose(center(w.left.editor), old + [0, 0, 1])
        # The source editor's existing Undo command clears its geometry focus;
        # receivers retain theirs. Both must show the restored observation.
        owner_centers = w.owner.napari_viewer.layers[MANUAL_CENTER_LAYER_NAME].data
        np.testing.assert_allclose(owner_centers[0], old + [0, 0, 1])
    assert [w.owner.current_volume_index, *[pane.frame_index for pane in w.review.panes]] == before_frames
    assert [camera(viewer) for viewer in viewers] == before_cameras
    assert all(image.data is array for image, array in zip(images, original_arrays))


def test_labels_and_link_update_tree_before_csv_is_saved(workspace, app):
    w = workspace
    disk_before = w.source.read_bytes()
    w.left.editor.label_review_objects([(0, 0)], 'Abnormal Spheroid')
    settle(app)
    assert w.tree.record_labels[('M', 0, 0)].startswith('?')
    assert 'Abnormal Spheroid' in w.tree.cards[('M', 0, 0)].toolTip()
    assert w.owner.napari_viewer.layers['Abnormal spheroid markers'].visible
    assert w.left.viewer.layers['Abnormal spheroid markers'].visible
    w.review.annotation_mode.setChecked(False)
    w.review.clear_selection()
    for frame, index in ((0, 0), (1, 0), (1, 1)):
        w.review.select_cell(frame, index)
    # The test's temporary abnormal label blocks a normal division. Verify
    # both directions of the label change before exercising ordinary links.
    assert not w.review.link_button.isEnabled()
    w.left.editor.label_review_objects([(0, 0)], 'Abnormal Spheroid', remove=True)
    settle(app)
    assert not w.tree.record_labels[('M', 0, 0)].startswith('?')
    assert w.review.link_button.isEnabled()
    w.review.link_selected()
    settle(app)
    mother = w.owner._sequence_editable_cells_by_index[0][0]
    daughters = w.owner._sequence_editable_cells_by_index[1]
    assert {cell.source_parent_id for cell in daughters} == {mother.source_node_id}
    assert set(w.tree.children[mother.source_node_id]) == {cell.source_node_id for cell in daughters}
    assert len(w.tree.relationship_items) == 2
    w.owner.undo_synced_review_link()
    settle(app)
    assert w.tree.children == {}
    assert len(w.tree.relationship_items) == 0
    assert w.source.read_bytes() == disk_before


def test_drag_notifications_coalesce_and_release_publishes_final_state(workspace, app):
    w = workspace
    editor = w.left.editor
    old = center(w.owner)
    with patch.object(w.owner, '_refresh_annotation_view_from_model', wraps=w.owner._refresh_annotation_view_from_model) as redraw, \
            patch.object(w.tree, 'refresh_from_model', wraps=w.tree.refresh_from_model) as tree_refresh:
        editor._dragging_control_point = 0
        for _ in range(20):
            editor.cells[0].x += .05
            editor._mark_initializer_dirty()
        assert redraw.call_count == 0
        QtTest.QTest.qWait(130)
        settle(app)
        assert redraw.call_count == 1
        tree_refresh.assert_not_called()
        np.testing.assert_allclose(center(w.owner), old + [0, 0, 1], atol=1e-5)
        editor.cells[0].x += .25
        editor._mark_initializer_dirty()
        editor._stop_control_drag()
        settle(app)
        assert redraw.call_count == 2
        tree_refresh.assert_called_once()
        np.testing.assert_allclose(center(w.owner), old + [0, 0, 1.25], atol=1e-5)
        assert not w.owner._annotation_view_updates.timer.isActive()


def test_axis_and_rotation_refresh_only_the_edited_frame(workspace, app):
    w = workspace
    editor = w.left.editor
    settle(app)
    palette = w.review._review_color_palette
    assert palette is not None
    old_right = w.owner._gallery_ring_cache_by_index[1] = object()
    with patch.object(w.right, 'set_cells', wraps=w.right.set_cells) as other, \
            patch.object(w.tree, 'refresh_from_model', wraps=w.tree.refresh_from_model) as tree:
        # A resize lasting through a preview tick must also deliver the last
        # sample to the matching main view on release.
        before = w.owner.napari_viewer.layers['selected 3D center and XYZ handles'].data.copy()
        editor._dragging_control_point = 1
        editor.cells[0].a += 1
        editor._mark_initializer_dirty()
        QtTest.QTest.qWait(130)
        settle(app)
        layer = w.owner.napari_viewer.layers['selected 3D center and XYZ handles']
        assert not np.array_equal(layer.data, before)
        assert w.review._review_color_palette is palette
        editor.cells[0].a += .5
        editor._mark_initializer_dirty()
        editor._stop_control_drag()
        settle(app)
        np.testing.assert_allclose(layer.data, editor._selected_control_points()[0], atol=1e-5)
        # A rotation can also finish before the first preview tick.
        editor._cell_rotation_drag_active = True
        editor.cells[0].theta_z += .25
        editor._mark_initializer_dirty()
        editor._clear_cell_rotation_drag_state()
        settle(app)
        np.testing.assert_allclose(layer.data, editor._selected_control_points()[0], atol=1e-5)
        assert w.review._review_color_palette is palette
        assert w.owner._gallery_ring_cache_by_index[1] is old_right
        assert not w.owner._annotation_view_updates.timer.isActive()
        other.assert_not_called()
        tree.assert_not_called()
