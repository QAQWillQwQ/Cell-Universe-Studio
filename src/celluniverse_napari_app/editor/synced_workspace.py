"""Full initializer workspaces sharing one review session.

Only view state (camera, display controls and selection) belongs to a pane.
Cell lists, CSV provenance, undo and recovery belong to the original editor.
This keeps synchronized panes on the same controls and editing code as a
single workspace instead of maintaining a reduced second editor.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from qtpy import QtCore, QtWidgets

from .initial_state_tool import (
    InitialStateBuilder, SELECTED_RING_SEGMENTS, SELECTED_RINGS_PER_AXIS,
    _frame_number_from_path,
)


SESSION_FIELDS = (
    # Camera centers and annotations are in the owner's display coordinates.
    # The XYZ spin boxes alone only carry the physical TIFF spacing.
    "_relative_voxel_xyz", "_voxel_scale_origin", "_voxel_export_override",
    "_manual_voxel_axes", "_history_voxel_ratio",
    "volume_paths", "volume_source_path", "_sequence_store", "_sequence_shape",
    "_sequence_editable_cells_by_index", "_sequence_selected_cell_by_index",
    "_working_cells_by_index", "_working_selected_by_index", "_working_undo_stack",
    "_working_saved_fingerprints", "_gallery_result_cells", "_gallery_result_source",
    "_gallery_csv_sources", "_empty_gt_source_frames", "_gallery_row_sources",
    "_gallery_source_restore_conflict", "_gallery_result_frame_indices",
    "_gallery_result_csv_fieldnames", "_gallery_result_csv_rows",
    "_gallery_result_original_geometry", "_gallery_result_original_identity",
    "_gallery_source_row_frame_index", "_gallery_result_divisions_by_index",
    "_gallery_deleted_source_rows", "_lineage_repair_undo_stack",
    "_lineage_repair_messages", "_gallery_lineage_editable", "_gallery_lineage_reason",
    "_manual_lineage_mode", "_lineage_columns_need_save", "_gt_link_edges",
    "_promoted_working_indices", "_pair_counter", "_cell_counter",
    "_copied_cell", "_annotation_source", "_gallery_gt_points_tzyx", "_gallery_gt_node_ids",
    "_gallery_gt_source", "_segmentation_gt_source", "_segmentation_gt_by_frame",
    "_segmentation_gt_cache", "_annotation_labels", "_annotation_centers_zyx",
    "_annotation_mask_path", "_annotation_match_active",
)


def _session_property(name):
    def get(self):
        if self.__dict__.get("_review_session_attached", False):
            return getattr(self._review_session_owner, name)
        try:
            return self.__dict__[name]
        except KeyError:
            raise AttributeError(name) from None

    def set_(self, value):
        if self.__dict__.get("_review_session_attached", False):
            setattr(self._review_session_owner, name, value)
        else:
            self.__dict__[name] = value
    return property(get, set_)


class SynchronizedWorkspaceEditor(InitialStateBuilder):
    """The ordinary editor with a shared annotation session and scoped input."""

    def __init__(self, owner, review, pane, parent=None):
        self._review_session_attached = False
        self._review_session_owner = owner
        self._review_window = review
        self._review_pane = pane
        self._review_refreshing = True
        self._review_remove_pick = False
        self._review_center_targets = None
        self._review_focus_index = -1
        self._review_shared_refresh_pending = False
        super().__init__(settings=owner.settings, workspace_id=owner._workspace_id, parent=parent)
        self._recovery_prompt_handled = True
        self._review_session_attached = True
        self._calibration_connections = []
        self.output_dir.setText(owner.output_dir.text())
        self.auto_config_path.setText(owner.auto_config_path.text())
        for source, target in zip((owner.voxel_x, owner.voxel_y, owner.voxel_z),
                                  (self.voxel_x, self.voxel_y, self.voxel_z)):
            with QtCore.QSignalBlocker(target):
                target.setValue(source.value())
            source.valueChanged.connect(target.setValue)
            target.valueChanged.connect(source.setValue)
            self._calibration_connections.append((source, target))
        self._update_voxel_ratio_display()
        self._dataset_display_native_range = owner._dataset_display_native_range
        self._volume_contrast_limits = owner._volume_contrast_limits
        self._volume_gamma = owner._volume_gamma
        self._update_dataset_display_controls()
        self.dataset_display_name.setText(owner.dataset_display_name.text())
        self.dataset_display_name.setToolTip(owner.dataset_display_name.toolTip())
        self.dataset_display_status.setText(owner.dataset_display_status.text())
        self.colormap_combo.setCurrentText(owner.colormap_combo.currentText())
        self.ellipsoid_opacity.setValue(owner.ellipsoid_opacity.value())
        self.center_point_size.setValue(owner.center_point_size.value())
        self.set_ellipsoid_line_width(owner._ellipsoid_line_width_value())
        self.newViewerRequested.connect(owner.newViewerRequested.emit)
        self.lineageCreatorRequested.connect(owner.lineageCreatorRequested.emit)
        # A grid starts with its scientific image unobscured; opening either
        # drawer still uses the exact single-workspace panel and handlers.
        self.set_control_panel_visible(False)
        self.voxel_display_panel.hide()
        self.dataset_display_panel.hide()
        self._refresh_voxel_display_toggle()
        self._refresh_dataset_display_toggle()
        self._review_refreshing = False

    def _dataset_display_settings(self):
        return self._review_session_owner._dataset_display_settings()

    def _restore_tab_canvas(self):
        # Standalone tabs own their surface. The review panes share one, so
        # combine the Cocoa show callbacks into a single window refresh.
        if not self._canvas_refresh_closed and self.isVisible():
            self._review_window._canvas_refresh.request()

    def set_control_panel_visible(self, visible):
        review = getattr(self, "_review_window", None)
        pane = getattr(self, "_review_pane", None)
        if (visible and self.control_panel.parent() is self and self.width() < 480 and review is not None and pane is not None
                and hasattr(review, "panes") and pane in review.panes
                and getattr(review, "_expanded", None) is not pane):
            # Original editing controls need their real width. In a narrow
            # embedded pair, expand this pane before opening its glass drawer.
            review.toggle_pane(pane)
        super().set_control_panel_visible(visible)
        review = getattr(self, "_review_window", None)
        if review is not None and hasattr(review, "navigation_widget"):
            # Coalesce with the drawer's own Qt layout update.
            review.toolbar_widget._layout_timer.start(0)

    def _refresh_recent_tiff_panel(self):
        # Review panes never show recent-file history; the owner already owns it.
        # Avoid repeating path existence checks (including external volumes).
        return

    def _belongs_to_initializer(self, watched):
        # Four editors have one top-level window. A key belongs to the actual
        # pane under focus, never to all four because window() is identical.
        try:
            while watched is not None:
                if watched is self:
                    return True
                watched = watched.parent()
        except RuntimeError:
            return False
        return False

    def eventFilter(self, watched, event):
        # Each pane is an application event filter. Layout, repaint and style
        # events need no lookup through every other pane's widget hierarchy.
        if event.type() in (QtCore.QEvent.Paint, QtCore.QEvent.UpdateRequest,
                            QtCore.QEvent.LayoutRequest, QtCore.QEvent.Timer,
                            QtCore.QEvent.MetaCall, QtCore.QEvent.UpdateLater,
                            QtCore.QEvent.EnabledChange, QtCore.QEvent.StyleChange,
                            QtCore.QEvent.PaletteChange, QtCore.QEvent.FontChange,
                            QtCore.QEvent.DynamicPropertyChange):
            return False
        if not getattr(self, "_editor_event_filters_active", False):
            return False
        if not self._belongs_to_initializer(watched):
            return False
        if event.type() in (QtCore.QEvent.DragEnter, QtCore.QEvent.DragMove, QtCore.QEvent.Drop):
            # A pane can reinstall its application filter when shown again.
            # Give its window's Monitor target first choice of dataset drops.
            target = getattr(self._review_window, "dataset_drop", None)
            if target is not None and target.eventFilter(watched, event):
                return True
        from ..ui.frame_navigation_keys import frame_key_delta
        if frame_key_delta(event) is not None:
            # Pane filters may be installed after the shared window filter.
            # Always route frame navigation to that same owner, exactly once.
            return self._review_window.eventFilter(watched, event)
        if self._review_window._review_shortcut_action(event) is not None:
            # The most recently installed pane filter can run first. Share the
            # toolbar's command and undo path rather than the pane's local one;
            # returning False here leaves text editing to the focused widget.
            return self._review_window._handle_review_shortcut(watched, event)
        return super().eventFilter(watched, event)

    def _offer_initializer_recovery(self):
        # The original workspace is the sole recovery owner.
        self._recovery_prompt_handled = True

    def _sync_idle_resources(self, *_args):
        # A hidden sibling must not put the shared TIFF store to sleep.
        return

    def _flush_initializer_recovery_draft(self, *, force=False):
        if self.__dict__.get("_review_session_attached", False):
            return self._review_session_owner._flush_initializer_recovery_draft(force=force)
        return False

    def _mark_initializer_dirty(self, *, immediate=False):
        if not self.__dict__.get("_review_session_attached", False) or self._review_refreshing:
            return
        self._store_sequence_editable_cells()
        owner = self._review_session_owner
        owner._mark_initializer_dirty(immediate=immediate, _source=self)
        # A committed edit is newer than pending picks. Subsequent picks can
        # still be undone first, but old selection history must not hide it.
        self._review_window._selection_history = []
        self._review_window._annotation_selection_history = []
        # Defer repaint until the mutating handler has finished updating its
        # own selection/handles. Recovery above observes the accepted edit.
        if self._review_geometry_drag_active():
            self._review_shared_refresh_pending = True
        else:
            self._review_shared_refresh_pending = False
        # The owner publishes to every view, including its own canvas and the
        # tree. Its notification already carries this pane as the edit source.

    def _review_geometry_drag_active(self):
        return (getattr(getattr(self, "_axis_handle_drag", None), "state", None) is not None
                or getattr(self, "_dragging_control_point", None) is not None
                or getattr(self, "_cell_rotation_drag_active", False))

    def _flush_review_geometry_refresh(self):
        if (getattr(self, "_review_shared_refresh_pending", False)
                and not self._review_geometry_drag_active()):
            self._review_shared_refresh_pending = False
            updates = getattr(self._review_session_owner, "_annotation_view_updates", None)
            if updates is not None and self in updates.sources:
                # The base editor just scheduled the final gesture update.
                # A second request here would look like a non-geometry edit.
                return
            self._review_window.queue_shared_refresh(source=self)

    def _stop_control_drag(self):
        super()._stop_control_drag()
        self._flush_review_geometry_refresh()

    def _clear_cell_rotation_drag_state(self):
        super()._clear_cell_rotation_drag_state()
        self._flush_review_geometry_refresh()

    def _store_sequence_editable_cells(self):
        if self.__dict__.get("_review_session_attached", False):
            grouped = self._sequence_editable_cells_by_index if self._editing_annotations() else self._working_cells_by_index
            bound = getattr(self, "_review_bound_cells", None)
            if (bound is not None and self.cells is bound
                    and grouped.get(self.current_volume_index) is not bound):
                # An import/undo in another pane replaced the session list.
                # Closing or saving this stale view must not write it back.
                self.cells = grouped.setdefault(self.current_volume_index, [])
                self._review_bound_cells = self.cells
                self._rebind_owner_cells()
                return
        super()._store_sequence_editable_cells()
        self._review_bound_cells = self.cells
        if self.__dict__.get("_review_session_attached", False):
            self._rebind_owner_cells()

    def _rebind_owner_cells(self):
        # Shared undo may replace another frame, and automatic detection can
        # install a new list without marking a manual edit. Recovery/save in
        # the owner must never store its previous list over either result.
        owner = self._review_session_owner
        grouped = owner._sequence_editable_cells_by_index if owner._editing_annotations() else owner._working_cells_by_index
        owner.cells = grouped.setdefault(owner.current_volume_index, [])

    def _mark_initializer_saved(self, *, clear_recovery_draft=False):
        if not self.__dict__.get("_review_session_attached", False):
            return super()._mark_initializer_saved(clear_recovery_draft=clear_recovery_draft)
        if not self._review_refreshing and self.volume is not None:
            self._store_sequence_editable_cells()
            self._review_window.queue_shared_refresh()

    def _rgba_for_cell(self, cell, *, alpha):
        if self.__dict__.get("_review_session_attached", False):
            return (*self._review_window.color_for_cell(cell, self.current_volume_index), alpha)
        return super()._rgba_for_cell(cell, alpha=alpha)

    def _rgba_for_center(self, cell, *, alpha):
        if self.__dict__.get("_review_session_attached", False):
            return self._rgba_for_cell(cell, alpha=alpha)
        return super()._rgba_for_center(cell, alpha=alpha)

    def _rgba_for_ellipsoid_shell(self, cell, *, alpha):
        if self.__dict__.get("_review_session_attached", False):
            return self._rgba_for_cell(cell, alpha=alpha)
        return super()._rgba_for_ellipsoid_shell(cell, alpha=alpha)

    def _sync_selected_ring_layer(self, scale, *, segments=SELECTED_RING_SEGMENTS,
                                  rings_per_axis=SELECTED_RINGS_PER_AXIS, update_style=True):
        cell = self.selected_cell
        layers = getattr(self.napari_viewer, "layers", ())
        name = "selected ellipsoid rings"
        layer = layers[name] if name in layers else None
        key = None
        if cell is not None and self._selected_shell_visible():
            key = (self.current_volume_index, cell.name, self._gallery_ring_fingerprint(cell),
                   tuple(scale), self._ellipsoid_line_width_value(),
                   self._rgba_for_ellipsoid_shell(cell, alpha=1.0),
                   self.ellipsoid_opacity.value(), segments, rings_per_axis)
        # Applying view mode asks for the same selected mesh a second time.
        # Reuse only an identical, still live layer. Shape/style/calibration
        # edits and layer replacement must continue through the normal path.
        if (key is not None and key == getattr(self, "_review_selected_ring_key", None)
                and layer is getattr(self, "_review_selected_ring_layer", None)
                and layer is not None and layer.visible):
            return
        super()._sync_selected_ring_layer(scale, segments=segments,
            rings_per_axis=rings_per_axis, update_style=update_style)
        self._review_selected_ring_key = key
        self._review_selected_ring_layer = layers[name] if name in layers else None
        # Reuse the coalesced local geometry redraw for the pairing outline.
        # No TIFF texture or sibling pane is refreshed on pointer samples.
        pane = self._review_pane
        if (not self._review_refreshing and hasattr(pane, "editor")
                and pane.frame_index is not None):
            pane._set_selection([index for frame, index in self._review_window.selected_objects()
                                 if frame == pane.frame_index])

    def _interaction_layer_order(self):
        names = list(super()._interaction_layer_order())
        pane = getattr(self, "_review_pane", None)
        outline = getattr(pane, "_selection_layer", None)
        centers = getattr(pane, "centers", None)
        # Both editor and review must agree on a single stable stacking order.
        # Otherwise every camera press moves all handles, then moves the review
        # outline back, rebuilding napari scene overlays on every move.
        if outline is not None and centers is not None and centers.name in names:
            names.insert(names.index(centers.name), outline.name)
        return names

    def _raise_interaction_point_layers(self):
        if self.napari_viewer is not None:
            layers = self.napari_viewer.layers
            # Frame controls may create shells before the first volume is
            # inserted. A later opaque image then hides those valid meshes.
            # Repair only this inverted order; ordinary picks do not reorder
            # a correctly stacked scientific view.
            for name in self._background_ring_layer_names():
                if name not in layers:
                    continue
                images = [list(layers).index(layer) for layer in
                          (self._napari_volume_layer(), self._napari_preview_layer())
                          if layer is not None]
                index = list(layers).index(layers[name])
                if images and index < max(images):
                    layers.move(index, max(images) + 1)
        super()._raise_interaction_point_layers()
        # Geometry focus is intentionally singular, while review picks span
        # panes. Keep the separate accumulated selection visible above it.
        raise_selection = getattr(self._review_pane, "_raise_review_selection", None)
        if callable(raise_selection):
            raise_selection()

    def _create_napari_volume_layer(self, data, **kwargs):
        from .review_image import ReviewImage
        layer = ReviewImage(data, **kwargs)
        self.napari_viewer.add_layer(layer)
        return layer

    def _create_edit_surface(self, data, **kwargs):
        from .review_image import ReviewSurface
        layer = ReviewSurface(data, **kwargs)
        self.napari_viewer.add_layer(layer)
        return layer

    def set_review_frame(self, index, volume):
        self._review_refreshing = True
        try:
            changed = self.current_volume_index != index or self.volume is None
            if changed:
                self._stop_control_drag()
                self._clear_fine_topology_layer()
                self._review_focus_index = -1
                self._review_focus_cell = None
            self.current_volume_index = self._loaded_volume_index = index
            self.volume_path = self.volume_paths[index]
            self.volume = volume
            self._sequence_volume = None  # One shared decoded 3D array per pane.
            self._editing_source = "annotations" if self._frame_has_gt_annotations(index) else "working"
            self.frame_spin.setValue(_frame_number_from_path(self.volume_path, index))
            self.tif_path.setText(str(self.volume_path))
            if changed:
                self._load_sequence_editable_cells(index)
                super().select_cell(-1)
                self.set_interaction_mode("view")
            self._review_bound_cells = self.cells
            self._refresh_editing_source_controls()
            self._configure_sequence_controls()
            self.apply_algorithm_access()
            self._sync_napari_volume(force=False)
            self._sync_segmentation_ground_truth_layer()
            # EditorReviewPane.set_cells publishes the scientific layers once
            # after the volume is ready; doing it here doubled every seek.
        finally:
            self._review_refreshing = False

    def _napari_cell_selection_changed(self, event=None):
        # A native Points selection can arrive after our press callback has
        # rebuilt the center layer (excluding the selected center). Its index
        # then refers to another cell. Only the explicit press owns review picks.
        if self._review_session_attached:
            return
        return super()._napari_cell_selection_changed(event)

    def _napari_auto_mouse_gate(self, viewer, event):
        if not self._algorithm_edit_allowed():
            if (self._review_session_attached and not self._review_refreshing
                    and getattr(event, "type", None) == "mouse_press"
                    and self._is_left_mouse_button(getattr(event, "button", None))):
                index = self._review_center_hit_index(event)
                if index is not None:
                    self._pick_review_center(event, lambda: self._select_existing_cell(index))
            self._give_camera_mouse_control()
            return
        # Pairing and geometry focus coexist. A real screen hit on an axis
        # belongs to the drag controller; a center remains a lineage pick even
        # after another gesture activated editing in this pane.
        if (self._review_session_attached and not self._review_refreshing
                and getattr(event, "type", None) == "mouse_press"
                and self._is_left_mouse_button(getattr(event, "button", None))
                and not self._cell_rotation_mode):
            projected, handle = self._axis_handle_drag.pick(getattr(event, "pos", None))
            if projected and handle is not None and handle > 0:
                return super()._napari_auto_mouse_gate(viewer, event)
            if "Shift" in getattr(event, "modifiers", ()):
                self._give_camera_mouse_control()
                return
            index = (self.selected_index if projected and handle == 0
                     else self._review_center_hit_index(event))
            if index is not None:
                self._stop_control_drag()
                self._record_selected_cell_world_click(index)
                self._pick_review_center(event, lambda: self._select_existing_cell(index))
                # A center press also starts the native translation gesture.
                # Pairing picks remain separate from the active editing handle.
                modifiers = {str(value).lower() for value in getattr(event, "modifiers", ())}
                if modifiers.intersection({"control", "meta", "command"}):
                    self.set_interaction_mode("view")
                else:
                    self.set_interaction_mode("edit")
                    self._select_control_point(0)
                return
        return super()._napari_auto_mouse_gate(viewer, event)

    def _review_center_hit_index(self, event):
        if not self._cell_centers_visible() or not self.cells:
            return None
        from napari.layers import Points
        from ..ui.napari_updates import update_points
        positions = np.asarray([(cell.z, cell.y, cell.x) for cell in self.cells], dtype=np.float32)
        size, scale = self._diagnostic_center_marker_size(), self._layer_scale()
        targets = self._review_center_targets
        if targets is None:
            # This model has no visual, cannot capture gestures or alter the
            # layer list. It uses Napari's own 2D/3D ray picker at actual dot
            # size, rather than picking the larger feedback halos or axis tips.
            targets = self._review_center_targets = Points(positions, ndim=3, size=size, scale=scale)
        elif (not np.array_equal(targets.data, positions) or tuple(targets.scale) != tuple(scale)
                or not np.all(targets.size == size)):
            update_points(targets, positions, size=size, scale=scale)
        targets._slice_dims(self.napari_viewer.dims, force=True)
        return self._pick_layer_point_index(event, targets)

    def _pick_review_center(self, event, select):
        modifiers = {str(value).lower() for value in getattr(event, "modifiers", ())}
        self._review_remove_pick = bool(modifiers.intersection({"control", "meta", "command"}))
        try:
            select()
        finally:
            self._review_remove_pick = False

    def select_cell(self, index):
        if not self.__dict__.get("_review_session_attached", False):
            return super().select_cell(index)
        index = index if 0 <= index < len(self.cells) else -1
        self._review_focus_index = index
        self._review_focus_cell = self.cells[index] if index >= 0 else None
        if self._review_refreshing:
            return super().select_cell(index)
        if index != self.selected_index:
            super().select_cell(index)
        if index >= 0:
            if self.cells is self._review_window.review_cells.get(self.current_volume_index):
                if self._review_remove_pick:
                    self._review_window.select_cell(self.current_volume_index, index, remove=True)
                else:
                    self._review_pane.cellPicked.emit(self.current_volume_index, index)
            else:
                self._review_window.status.setText("Editing working cells. Switch to imported GT to select lineage connections for this frame.")
        self._refresh_review_selection()
        self.apply_algorithm_access()

    def focus_review_cell_for_edit(self, index):
        self._review_focus_index = index
        self._review_focus_cell = self.cells[index] if 0 <= index < len(self.cells) else None
        self.set_interaction_mode("edit")

    def set_interaction_mode(self, mode):
        if self.__dict__.get("_review_session_attached", False):
            if mode == "edit":
                index = self._review_focus_index
                if not 0 <= index < len(self.cells):
                    index = 0 if self.cells else -1
                if self.selected_index != index:
                    super().select_cell(index)
        result = super().set_interaction_mode(mode)
        self._refresh_review_selection()
        return result

    def _refresh_review_selection(self):
        pane = self._review_pane
        if (self.__dict__.get("_review_session_attached", False)
                and hasattr(pane, "editor") and pane.frame_index is not None
                and not self._review_refreshing):
            self._review_window.refresh_selection()

    @contextmanager
    def _review_layer_style_update(self):
        pane = self._review_pane
        refreshing = self._review_refreshing
        if self.__dict__.get("_review_session_attached", False) and hasattr(pane, "editor"):
            pane._restore_selection_center_style()
            pane._selection_feedback_key = None
        self._review_refreshing = True
        try:
            yield
        finally:
            self._review_refreshing = refreshing
            # Dimension/style events can fire halfway through a rebuild.
            # Capture the new base sizes and borders only after it finishes.
            self._refresh_review_selection()

    def update_napari_edit_layers(self):
        with self._review_layer_style_update():
            return super().update_napari_edit_layers()

    def _sync_napari_cells(self):
        with self._review_layer_style_update():
            return super()._sync_napari_cells()

    def _apply_center_point_style_to_layers(self):
        with self._review_layer_style_update():
            return super()._apply_center_point_style_to_layers()

    def set_ellipsoid_line_width(self, value):
        result = super().set_ellipsoid_line_width(value)
        if (self.__dict__.get("_review_session_attached", False)
                and hasattr(self._review_window, "panes")):
            self._review_window._sync_ellipsoid_line_width(self._ellipsoid_line_width_value())
        self._refresh_review_selection()
        return result

    def toggle_ellipsoid_shells(self):
        pane = self._review_pane
        if self.__dict__.get("_review_session_attached", False) and hasattr(pane, "editor"):
            pane._restore_selection_center_style()
            pane._selection_feedback_key = None
        result = super().toggle_ellipsoid_shells()
        self._refresh_review_selection()
        return result

    def _update_napari_dimension_controls(self, *args):
        result = super()._update_napari_dimension_controls(*args)
        self._refresh_review_selection()
        return result

    def _cell_label_context_menu(self, global_position):
        if (self.cells is self._review_window.review_cells.get(self.current_volume_index)
                and not self.diagnostic_mode_enabled()):
            index, _ = self._diagnostic_cell_under_cursor()
            if index is not None:
                self._review_pane.annotationRequested.emit(self.current_volume_index, index)
            return
        return super()._cell_label_context_menu(global_position)

    def _switch_editing_source(self, source):
        super()._switch_editing_source(source)
        if self.__dict__.get("_review_session_attached", False):
            self._review_bound_cells = self.cells
            self._review_window.clear_selection()

    def _on_sequence_slider_changed(self, index):
        if self.__dict__.get("_review_session_attached", False):
            if not self._review_refreshing:
                self._review_window.seek_from_pane(self._review_pane, index)
            return
        return super()._on_sequence_slider_changed(index)

    def _on_sequence_slider_released(self):
        self._review_window.finish_timeline_seek()

    def set_sequence_index(self, index, **kwargs):
        if self.__dict__.get("_review_session_attached", False):
            self._review_window.seek_from_pane(self._review_pane, index)
            return
        return super().set_sequence_index(index, **kwargs)

    def toggle_sequence_playback(self):
        self._review_window.toggle_playback()

    def toggle_workspace_fullscreen(self):
        self._review_window.toggle_pane(self._review_pane)

    def open_synced_review(self, pane_count):
        if pane_count == self._review_window.pane_count:
            self._review_window.restore_grid()
        else:
            self._owner_at_frame().open_synced_review(pane_count)

    def _ensure_review_panel_width(self, required):
        review, pane = self._review_window, self._review_pane
        if self.viewer_host.width() >= required:
            return
        if review._expanded is not pane:
            review.toggle_pane(pane)

    def toggle_control_panel(self):
        if not self._control_panel_visible and self.control_panel.parent() is self:
            self._ensure_review_panel_width(500)
        super().toggle_control_panel()

    def toggle_voxel_display_panel(self, visible=None):
        opening = self.voxel_display_panel.isHidden() if visible is None else bool(visible)
        if opening:
            self._ensure_review_panel_width(520)
        super().toggle_voxel_display_panel(visible)

    def toggle_dataset_display_panel(self, visible=None):
        opening = self.dataset_display_panel.isHidden() if visible is None else bool(visible)
        if opening:
            self._ensure_review_panel_width(390)
        super().toggle_dataset_display_panel(visible)

    def _owner_at_frame(self):
        owner = self._review_session_owner
        owner._store_sequence_editable_cells()
        self._store_sequence_editable_cells()
        owner.current_volume_index = self.current_volume_index
        owner.volume = self.volume
        owner.volume_path = self.volume_path
        owner._loaded_volume_index = self.current_volume_index
        owner._editing_source = self._editing_source
        owner._load_sequence_editable_cells(self.current_volume_index)
        with QtCore.QSignalBlocker(owner.frame_spin):
            owner.frame_spin.setValue(_frame_number_from_path(self.volume_path, self.current_volume_index))
        owner.tif_path.setText(str(self.volume_path))
        owner._configure_sequence_controls()
        owner.output_dir.setText(self.output_dir.text())
        return owner

    def show_save_confirmation(self, *, parent=None):
        self._owner_at_frame().show_save_confirmation(parent=parent or self)
        self._refresh_shared_sources()

    def save_csv(self):
        self._owner_at_frame().save_csv()
        self._refresh_shared_sources()

    def save_multi_frame_gt(self, **kwargs):
        self._owner_at_frame().save_multi_frame_gt(**kwargs)
        self._refresh_shared_sources()

    def save_synced_review_csv(self, **kwargs):
        self._owner_at_frame().save_synced_review_csv(**kwargs)
        self._refresh_shared_sources()

    def _refresh_shared_sources(self):
        for pane in self._review_window.panes:
            editor = getattr(pane, "editor", None)
            if editor is not None and pane.frame_index is not None:
                editor._editing_source = "annotations" if editor._frame_has_gt_annotations(pane.frame_index) else "working"
                editor._refresh_editing_source_controls()
        self._review_window.queue_shared_refresh()

    def choose_tif(self):
        self._owner_at_frame().choose_tif()

    def choose_tiff_folder(self):
        self._owner_at_frame().choose_tiff_folder()

    def load_tiff_paths(self, *args, **kwargs):
        return self._owner_at_frame().load_tiff_paths(*args, **kwargs)

    def choose_initial_csv(self):
        self._owner_at_frame().choose_initial_csv()
        self._refresh_shared_sources()

    def choose_annotation_source(self):
        self._owner_at_frame().choose_annotation_source()
        self._refresh_shared_sources()

    def show_recovery_drafts(self):
        self._owner_at_frame().show_recovery_drafts()

    def _confirm_workspace_replacement(self, **kwargs):
        return self._owner_at_frame()._confirm_workspace_replacement(**kwargs)

    def load_initial_csv(self, path):
        result = self._owner_at_frame().load_initial_csv(path)
        self._refresh_shared_sources()
        return result

    def load_gallery_result_cells_csv(self, *args, **kwargs):
        result = self._owner_at_frame().load_gallery_result_cells_csv(*args, **kwargs)
        self._refresh_shared_sources()
        return result

    def clear_annotations(self):
        self._owner_at_frame().clear_annotations()
        self._refresh_shared_sources()

    def close_annotation_source(self):
        self._owner_at_frame().close_annotation_source()
        self._refresh_shared_sources()

    def import_generated_files(self, paths):
        result = self._owner_at_frame().import_generated_files(paths)
        self._refresh_shared_sources()
        return result

    def _set_auto_detect_running(self, running):
        super()._set_auto_detect_running(running)
        if running and self._review_window._playback_timer.isActive():
            self._review_window.toggle_playback()

    def _refresh_synced_lineage_state(self):
        if self.__dict__.get("_review_session_attached", False):
            self._review_session_owner._refresh_synced_lineage_state()
            self._review_window.queue_shared_refresh()
        else:
            super()._refresh_synced_lineage_state()

    def closeEvent(self, event):
        if not self._resolve_pending_auto_result("closing the synchronized workspace"):
            event.ignore()
            return
        if self._review_session_attached:
            self._store_sequence_editable_cells()
            self._review_session_attached = False
        for source, target in self._calibration_connections:
            source.valueChanged.disconnect(target.setValue)
            target.valueChanged.disconnect(source.setValue)
        self._calibration_connections.clear()
        self._close_approved = True
        super().closeEvent(event)


for _field in SESSION_FIELDS:
    setattr(SynchronizedWorkspaceEditor, _field, _session_property(_field))
