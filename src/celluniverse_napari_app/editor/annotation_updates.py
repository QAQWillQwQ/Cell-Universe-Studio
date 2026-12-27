"""Coalesce changes to one in-memory annotation session across its views.

The owner is authoritative. Refreshing a view never reloads a CSV or writes a
view's old cell list back to the model. A mouse gesture gets bounded preview
updates; its final state reaches all views on the next event-loop turn.
"""
from qtpy import QtCore
from ..runtime.performance_diagnostics import timed_stage


def geometry_drag_active(editor):
    if getattr(editor, '_canvas_refresh_closed', False):
        return False
    return bool(getattr(getattr(editor, '_axis_handle_drag', None), 'state', None) is not None
                or getattr(editor, '_dragging_control_point', None) is not None
                or getattr(editor, '_cell_rotation_drag_active', False))


def observation_index(previous, cells):
    """Find an observation after a reorder or undo, never reuse a row index."""
    if previous is None:
        return -1
    for index, cell in enumerate(cells):
        if cell is previous:
            return index
    row = getattr(previous, 'source_csv_row', -1)
    node = getattr(previous, 'source_node_id', '')
    if row >= 0:
        matches = [i for i, cell in enumerate(cells) if getattr(cell, 'source_csv_row', -1) == row]
    elif node:
        matches = [i for i, cell in enumerate(cells) if getattr(cell, 'source_node_id', '') == node]
    else:
        name = getattr(previous, 'name', '')
        matches = [i for i, cell in enumerate(cells) if name and getattr(cell, 'name', '') == name]
    return matches[0] if len(matches) == 1 else -1


class AnnotationViewUpdates(QtCore.QObject):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.sources = set()
        self.shape_frames = set()
        self.changed = False
        self.dispatching = False
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.flush)

    def request(self, source):
        if self.dispatching or getattr(self.owner, '_canvas_refresh_closed', False):
            return
        self.sources.add(source)
        # Capture the edited frame before mouse release clears the gesture
        # flags. A mixed batch (undo, labels, links, imports, etc.) must still
        # take the complete refresh path, even if a drag started afterwards.
        if self.shape_frames is not None:
            if (getattr(source, '_cell_rotation_drag_active', False)
                    or (getattr(source, '_dragging_control_point', None) or 0) > 0):
                self.shape_frames.add(source.current_volume_index)
            else:
                self.shape_frames = None
        self.changed = True
        if not self.timer.isActive():
            self.timer.start(100 if geometry_drag_active(source) else 0)

    def finish_gesture(self):
        if self.sources and not any(geometry_drag_active(source) for source in self.sources):
            self.timer.start(0)

    @timed_stage
    def flush(self):
        owner = self.owner
        if getattr(owner, '_canvas_refresh_closed', False):
            self.sources.clear()
            return
        active = [source for source in self.sources if geometry_drag_active(source)]
        shape_only = bool(self.shape_frames) and not any(
            getattr(source, '_canvas_refresh_closed', False) for source in self.sources)
        if shape_only:
            frames = set(self.shape_frames)
        else:
            frames = {source.current_volume_index for source in self.sources} if active else None
        # A held, motionless mouse does not cause repeated rendering.
        publish = self.changed or not active
        self.changed = False
        self.dispatching = True
        try:
            if publish:
                if not active and shape_only:
                    # Rotation and axis drags mutate the same observation in
                    # place. Nothing else in the sequence changed membership.
                    for frame in frames:
                        owner._gallery_ring_cache_by_index.pop(frame, None)
                elif not active:
                    owner._gallery_result_cells = [(frame, cell) for frame, cells in
                        owner._sequence_editable_cells_by_index.items() for cell in cells]
                    owner._gallery_ring_cache_by_index.clear()
                if (not geometry_drag_active(owner)
                        and (frames is None or owner.current_volume_index in frames)):
                    owner._refresh_annotation_view_from_model(live=bool(active))
                review = getattr(owner, '_synced_review_window', None)
                if review is not None and not getattr(review, '_closed', False):
                    if shape_only:
                        review.refresh_from_model(frames=frames, shape_only=True)
                    else:
                        review.refresh_from_model(frames=frames)
                tree = getattr(owner, '_lineage_tree_window', None)
                if tree is not None and not active and not shape_only:
                    tree.refresh_from_model()
        finally:
            self.dispatching = False
            if active:
                self.timer.start(100)
            else:
                self.sources.clear()
                self.shape_frames = set()
