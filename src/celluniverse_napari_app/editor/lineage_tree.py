"""Read-only lineage navigation from the initializer's imported GT records."""
from collections import defaultdict
import math
from PyQt5 import QtCore, QtGui, QtWidgets


def lineage_icon():
    pixmap = QtGui.QPixmap(48, 48)
    pixmap.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setPen(QtGui.QPen(QtGui.QColor('#40d9d0'), 3))
    for a, b in [((24, 9), (24, 23)), ((12, 23), (36, 23)), ((12, 23), (12, 38)), ((36, 23), (36, 38))]:
        painter.drawLine(QtCore.QPoint(*a), QtCore.QPoint(*b))
    painter.setBrush(QtGui.QColor('#d6fff9'))
    for x, y in [(24, 9), (12, 38), (36, 38)]:
        painter.drawEllipse(QtCore.QPoint(x, y), 5, 5)
    painter.end()
    return QtGui.QIcon(pixmap)


def lineage_tracks(grouped):
    from ..annotations.annotation_metadata import is_abnormal_spheroid
    tracks = {}
    for frame, cells in sorted(grouped.items()):
        for index, cell in enumerate(cells):
            key = str(cell.source_node_id) if cell.source_node_id else (str(cell.name) if cell.manual_lineage_linked else f'@{frame}:{index}')
            track = tracks.setdefault(key, dict(name=cell.name, records=[], parents=set(), abnormal_records=[], color=None))
            track['records'].append((frame, index))
            color = getattr(cell, 'lineage_color_rgb', None)
            if track['color'] is None and isinstance(color, (tuple, list)) and len(color) == 3:
                try:
                    rgb = tuple(float(c) for c in color)
                    if all(math.isfinite(c) and 0 <= c <= 1 for c in rgb):
                        track['color'] = rgb
                except (TypeError, ValueError):
                    pass
            if is_abnormal_spheroid(cell):
                track['abnormal_records'].append((frame, index))
            if cell.source_parent_id and cell.source_parent_id != key:
                track['parents'].add(str(cell.source_parent_id))
    children = defaultdict(list)
    warnings = []
    for key, track in tracks.items():
        parents = track['parents']
        if len(parents) > 1:
            warnings.append(f'{track["name"]}: conflicting parent IDs')
            continue
        if parents:
            parent = next(iter(parents))
            if parent not in tracks:
                warnings.append(f'{track["name"]}: parent {parent} not loaded')
            elif max(f for f, _ in tracks[parent]['records']) >= min(f for f, _ in track['records']):
                warnings.append(f'{track["name"]}: overlapping parent and child records')
            else:
                children[parent].append(key)
    for parent, kids in children.items():
        if len(kids) > 2:
            warnings.append(f"{tracks[parent]['name']}: {len(kids)} recorded children; review GT relationships")
    return tracks, dict(children), warnings


def division_selection(tracks, children, key):
    """Resolve by saved identities, never infer a missing daughter or geometry."""
    if len(children.get(key, [])) < 2:
        key = next((p for p, kids in children.items() if key in kids and len(kids) >= 2), key)
    kids = children.get(key, [])
    if len(kids) < 2:
        raise ValueError('This cell has no recorded division in the loaded GT. No relationship was inferred.')
    if len(kids) != 2:
        raise ValueError(f'{len(kids)} children are recorded; this is not a binary division. Review GT relationships.')
    return connection_selection(tracks, key, kids)


def connection_selection(tracks, key, kids):
    """Show the actual boundary of a saved edge, including a single successor."""
    if not 1 <= len(kids) <= 2:
        raise ValueError('Select one recorded link or a binary division.')
    frames = {min(f for f, _ in tracks[k]['records']) for k in kids}
    if len(frames) != 1:
        raise ValueError('The daughter tracks begin in different frames. This event cannot be shown faithfully in two views.')
    for track_id in [key, *kids]:
        observations = tracks[track_id]["records"]
        if len({f for f, _ in observations}) != len(observations):
            raise ValueError("Duplicate identity records exist in one frame; resolve them before navigating.")
    child_frame = frames.pop()
    mother = max((r for r in tracks[key]['records'] if r[0] < child_frame), default=None)
    if mother is None:
        raise ValueError('No mother record exists before the daughter frame.')
    daughters = [next(r for r in tracks[k]['records'] if r[0] == child_frame) for k in kids]
    return mother, daughters


class TreeView(QtWidgets.QGraphicsView):
    """Smooth wheel/pinch zoom; dragging never activates a lineage node."""
    def __init__(self, *args):
        super().__init__(*args)
        self.setTransformationAnchor(self.NoAnchor)
        self._press_pos = None
        self._drag_pos = None
        self._dragging = False
        self.setCursor(QtCore.Qt.OpenHandCursor)

    def zoom_at(self, factor, position):
        current = self.transform().m11()
        if not math.isfinite(factor) or factor <= 0 or current <= 0:
            return
        target = min(8., max(.05, current * factor))
        before = self.mapToScene(position)
        self.scale(target / current, target / current)
        after = self.mapToScene(position)
        self.centerOn(self.mapToScene(self.viewport().rect().center()) + before - after)

    def wheelEvent(self, event):
        # A touchpad may supply pixels without angle ticks. End-of-gesture
        # events contain neither; they must never shrink the view.
        pixels = event.pixelDelta().y()
        ticks = event.angleDelta().y()
        amount = pixels / 240. if pixels else ticks / 120. * math.log(1.15)
        if amount:
            self.zoom_at(math.exp(max(-1., min(1., amount))), event.pos())
        event.accept()

    def _native_zoom(self, event):
        if event.type() == QtCore.QEvent.NativeGesture and event.gestureType() == QtCore.Qt.ZoomNativeGesture:
            self.zoom_at(math.exp(max(-1., min(1., event.value()))), event.pos())
            event.accept()
            return True
        return False

    def event(self, event):
        if self._native_zoom(event):
            return True
        return super().event(event)

    def viewportEvent(self, event):
        if self._native_zoom(event):
            return True
        return super().viewportEvent(event)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._press_pos = self._drag_pos = event.pos()
            self._dragging = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._press_pos is not None:
            if (event.pos() - self._press_pos).manhattanLength() >= QtWidgets.QApplication.startDragDistance():
                self._dragging = True
            if self._dragging:
                self.setCursor(QtCore.Qt.ClosedHandCursor)
                delta = event.pos() - self._drag_pos
                self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
                self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self._drag_pos = event.pos()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self._press_pos is not None:
            if not self._dragging:
                item = self.itemAt(event.pos())
                while item is not None and item.data(0) is None:
                    item = item.parentItem()
                self.scene().clearSelection()
                if item is not None and item.flags() & QtWidgets.QGraphicsItem.ItemIsSelectable:
                    item.setSelected(True)
            self._press_pos = self._drag_pos = None
            self._dragging = False
            self.setCursor(QtCore.Qt.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class LineageTreeWindow(QtWidgets.QDialog):
    def __init__(self, owner):
        super().__init__(owner, QtCore.Qt.Window)
        self.owner = owner
        self.setWindowTitle('GT Lineage Tree')
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.resize(1280, 1000)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        toolbar = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel('GT Lineage Tree')
        title.setStyleSheet('font-size: 22px; font-weight: 700; background: transparent;')
        font = title.font(); font.setPointSize(22); font.setBold(True); title.setFont(font)
        toolbar.addWidget(title, 1)
        for label, callback in [('Refresh', self.rebuild), ('Fit tree', self.fit), ('100%', self.actual_size)]:
            button = QtWidgets.QPushButton(label); button.clicked.connect(callback); toolbar.addWidget(button)
        layout.addLayout(toolbar)
        self.caption = QtWidgets.QLabel()
        self.caption.setWordWrap(True); self.caption.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(self.caption)
        self.notice = QtWidgets.QLabel()
        self.notice.setWordWrap(True); self.notice.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(self.notice)
        self.scene = QtWidgets.QGraphicsScene(self)
        self.view = TreeView(self.scene)
        self.view.setRenderHint(QtGui.QPainter.Antialiasing)
        self.view.setDragMode(QtWidgets.QGraphicsView.NoDrag)
        self.view.setStyleSheet('QGraphicsView {background: transparent; border: 0;}')
        self.view.viewport().setAutoFillBackground(False)
        layout.addWidget(self.view, 1)
        self.status = QtWidgets.QLabel('Click a division to view its mother and daughters. Pinch or scroll to zoom; drag anywhere to pan.')
        self.status.setWordWrap(True); self.status.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(self.status)
        record_controls = QtWidgets.QHBoxLayout()
        self.first_button = QtWidgets.QPushButton('First recorded frame')
        self.last_button = QtWidgets.QPushButton('Last recorded frame')
        self.parent_button = QtWidgets.QPushButton('View parent link')
        self.first_button.clicked.connect(lambda: self.show_selected_record(False))
        self.last_button.clicked.connect(lambda: self.show_selected_record(True))
        self.parent_button.clicked.connect(self.show_parent_connection)
        for button in (self.first_button, self.last_button, self.parent_button):
            button.setEnabled(False); record_controls.addWidget(button)
        record_controls.addStretch(1)
        layout.addLayout(record_controls)
        self.selected_key = None
        self.scene.selectionChanged.connect(self.activate_selected)
        self.rebuild()

    def actual_size(self):
        self.view.resetTransform()

    def fit(self):
        if not self.scene.items():
            return
        self.view.fitInView(self.scene.sceneRect(), QtCore.Qt.KeepAspectRatio)
        self.view.centerOn(self.scene.sceneRect().center())

    def rebuild(self):
        self.owner._store_sequence_editable_cells()
        self.paths = tuple(self.owner.volume_paths)
        self.store = self.owner._sequence_store
        # GT only: automatic detections must not silently become lineage evidence.
        grouped = self.owner._sequence_editable_cells_by_index
        self.tracks, self.children, warnings = lineage_tracks(grouped)
        self.scene.blockSignals(True)
        self.scene.clear()
        parents = {child for kids in self.children.values() for child in kids}
        roots = [key for key in self.tracks if key not in parents]
        first_loaded = min((f for t in self.tracks.values() for f, _ in t['records']), default=0)
        self.late_roots = {key for key in roots if self.tracks[key]['records'][0][0] > first_loaded}
        self.selected_key = None
        for button in (self.first_button, self.last_button, self.parent_button):
            button.setEnabled(False)
        # Separate founder sectors; reserve arc length for their descendants.
        leaves = {}
        def count_leaves(key, depth=0):
            # Shallow terminal tracks need a wider angular slot than deep
            # leaves to keep their labels readable on a smaller circle.
            leaves[key] = sum(count_leaves(k, depth + 1) for k in self.children.get(key, [])) or 1 / (130. + depth * 100.)
            return leaves[key]
        for root in roots:
            count_leaves(root)
        families = [key for key in roots if self.children.get(key)]
        isolated = [key for key in roots if not self.children.get(key)]
        total = sum(leaves[root] for root in families) or 1
        positions = {}
        self.node_depths = {}
        palette = ['#40d9d0', '#c58af9', '#efc765', '#65ce91', '#f58fa7']
        def track_color(key, fallback):
            rgb = self.tracks[key]['color']
            return QtGui.QColor.fromRgbF(*rgb).name() if rgb is not None else fallback
        def place(key, lo, hi, depth, color):
            angle = (lo + hi) / 2
            # Topological generations, not track duration or a shared leaf
            # rim. A short lived leaf stops beside its sibling's generation.
            radius = 130. + depth * 100.
            self.node_depths[key] = depth
            positions[key] = (radius * math.cos(angle), radius * math.sin(angle), color, angle, radius)
            cursor = lo
            for child in self.children.get(key, []):
                end = cursor + (hi - lo) * leaves[child] / leaves[key]
                place(child, cursor, end, depth + 1, color)
                cursor = end
        cursor = -math.pi / 2
        for root in families:
            end = cursor + math.tau * leaves[root] / total
            gap = min(.04, (end - cursor) / 8)
            place(root, cursor + gap, end - gap, 0, track_color(root, palette[roots.index(root) % len(palette)]))
            cursor = end
        isolated_radius = max((p[4] for p in positions.values()), default=130) + 130
        # No relation is implied by this separate ring of clickable records.
        for number, key in enumerate(isolated):
            angle = -math.pi / 2 + math.tau * number / len(isolated)
            color = track_color(key, '#f58fa7' if self.tracks[key]['abnormal_records'] else '#91a9ba')
            positions[key] = (isolated_radius * math.cos(angle), isolated_radius * math.sin(angle),
                              color, angle, isolated_radius)
        self.isolated_keys = set(isolated)
        from .initial_state_tool import _frame_number_from_path
        self.display_labels = {key: f'{"?" if track["abnormal_records"] else "C"}{number}'
                               for number, (key, track) in enumerate(self.tracks.items(), 1)}
        font = QtGui.QFont(self.font()); font.setPixelSize(26)
        metrics = QtGui.QFontMetricsF(font)
        frame_font = QtGui.QFont(self.font()); frame_font.setPixelSize(17)
        frame_metrics = QtGui.QFontMetricsF(frame_font)
        self.frame_ranges = {
            key: tuple(_frame_number_from_path(self.paths[t['records'][i][0]], t['records'][i][0]) for i in (0, -1))
            for key, t in self.tracks.items()}
        frame_text = {key: f'f{first}' if first == last else f'f{first}–{last}'
                      for key, (first, last) in self.frame_ranges.items()}
        # Keep the overview legible: root cards expose their full time range;
        # every other track exposes it in the selection detail and tooltip.
        range_cards = set(roots)
        widths = {key: max(metrics.horizontalAdvance(self.display_labels[key]),
                           frame_metrics.horizontalAdvance(frame_text[key]) if key in range_cards else 0) + 14
                  for key in positions}
        heights = {key: 58 if key in range_cards else 38 for key in positions}
        # Expand the graph itself, never detach labels from their nodes. This
        # also separates short lived intermediate tracks from their mothers.
        scale = 1.
        while True:
            rects = {key: QtCore.QRectF(cx * scale - widths[key] / 2,
                                       cy * scale - heights[key] / 2, widths[key], heights[key])
                     for key, (cx, cy, *_rest) in positions.items()}
            values = list(rects.values())
            if all(not rect.adjusted(-4, -4, 4, 4).intersects(other)
                   for i, rect in enumerate(values) for other in values[i + 1:]):
                break
            scale *= 1.15
        self.label_rects = list(rects.values())
        self.node_rects = rects
        self.relationship_items = []
        def boundary(rect, toward):
            center = rect.center()
            dx, dy = toward.x() - center.x(), toward.y() - center.y()
            factor = 1 / max(abs(dx) / (rect.width() / 2 + 4), abs(dy) / (rect.height() / 2 + 4), 1e-9)
            return center + QtCore.QPointF(dx * factor, dy * factor)
        for parent, kids in self.children.items():
            color = QtGui.QColor(positions[parent][2])
            for child in kids:
                parent_angle = positions[parent][3]
                child_angle = positions[child][3]
                bend_radius = positions[parent][4] * scale + max(rects[parent].width(), rects[parent].height()) / 2 + 12
                bend = QtCore.QPointF(bend_radius * math.cos(parent_angle), bend_radius * math.sin(parent_angle))
                radial = QtCore.QPointF(bend_radius * math.cos(child_angle), bend_radius * math.sin(child_angle))
                start = boundary(rects[parent], bend)
                end = boundary(rects[child], radial)
                path = QtGui.QPainterPath(start)
                path.lineTo(bend)
                path.arcTo(QtCore.QRectF(-bend_radius, -bend_radius, 2 * bend_radius, 2 * bend_radius),
                           -math.degrees(parent_angle), -math.degrees(child_angle - parent_angle))
                path.lineTo(end)
                line = self.scene.addPath(path, QtGui.QPen(color, 2.5))
                line.setZValue(-1)
                line.setData(1, 'relationship'); line.setData(2, (parent, child))
                line.setToolTip(f'{self.display_labels[parent]} → {self.display_labels[child]}')
                self.relationship_items.append(line)
                angle = child_angle
                back = end - QtCore.QPointF(10 * math.cos(angle), 10 * math.sin(angle))
                side = QtCore.QPointF(-4 * math.sin(angle), 4 * math.cos(angle))
                arrow = self.scene.addPolygon(QtGui.QPolygonF([end, back + side, back - side]),
                                             QtGui.QPen(QtCore.Qt.NoPen), QtGui.QBrush(color))
                arrow.setZValue(-1)
        self.cards = {}
        for key, rect in rects.items():
            track = self.tracks[key]
            color = positions[key][2]
            label_text = self.display_labels[key]
            shape = QtGui.QPainterPath(); shape.addRoundedRect(rect, 4, 4)
            pen = QtGui.QPen(QtGui.QColor(color), 1.5)
            if key in self.late_roots:
                pen.setStyle(QtCore.Qt.DashLine)
            card = self.scene.addPath(shape, pen, QtGui.QBrush(QtGui.QColor('#13202d')))
            card.setZValue(1)
            card.setFlag(QtWidgets.QGraphicsItem.ItemIsSelectable); card.setData(0, key)
            self.cards[key] = card
            first, last = track['records'][0][0], track['records'][-1][0]
            first = _frame_number_from_path(self.paths[first], first)
            last = _frame_number_from_path(self.paths[last], last)
            tip = f'{label_text}: {track["name"]}\nFrames {first}–{last} · {len(track["records"])} records'
            if key in self.late_roots:
                tip += '\nLater unconnected track: earlier ancestry is not connected in this tree. Check the saved parent records.'
            if track['abnormal_records']:
                frames = sorted({_frame_number_from_path(self.paths[f], f) for f, _ in track['abnormal_records']})
                tip += '\n? Abnormal/Unknown spheroid annotation in frames: ' + ', '.join(map(str, frames))
            kids = self.children.get(key, [])
            tip += '\nRecorded children: ' + (', '.join(self.display_labels[k] for k in kids) or 'none')
            card.setToolTip(tip)
            label = QtWidgets.QGraphicsSimpleTextItem(label_text, card)
            label.setFont(font); label.setBrush(QtGui.QColor('#f5f8fc'))
            label.setPos(rect.x() + 7, rect.y() + 2)
            label.setAcceptedMouseButtons(QtCore.Qt.NoButton)
            if key in range_cards:
                frames_label = QtWidgets.QGraphicsSimpleTextItem(frame_text[key], card)
                frames_label.setFont(frame_font); frames_label.setBrush(QtGui.QColor('#c2d1df'))
                frames_label.setPos(rect.x() + 7, rect.y() + 34)
                frames_label.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-32, -32, 32, 32))
        self.scene.blockSignals(False)
        sources = ', '.join(p.name for p in self.owner._gallery_csv_sources)
        initial_families = [key for key in families if key not in self.late_roots]
        later_families = [key for key in families if key in self.late_roots]
        self.caption.setText(f'{sources or "No imported GT CSV"}\n{len(self.tracks)} cell tracks · {sum(len(v) == 2 for v in self.children.values())} recorded divisions · Branching roots at first annotated frame: {len(initial_families)} · Later unconnected branches: {len(later_families)}. Saved family colors.')
        detached = ', '.join(f'{self.display_labels[k]} (f{self.frame_ranges[k][0]})' for k in later_families)
        self.notice.setText(('Earlier ancestry is not connected for ' + detached + '. These are not confirmed new founder families. ' if detached else '')
                            + 'Dashed cards: later unconnected tracks. Outer ring: tracks without displayed connections. ?: Abnormal/Unknown annotation.')
        self.status.setText('; '.join(warnings) if warnings else 'Click a branch to inspect its next recorded connection. First/last frame and parent link inspect other parts of the selected track. Scroll to zoom; drag to pan.')
        QtCore.QTimer.singleShot(0, self.fit)

    def activate_selected(self):
        items = self.scene.selectedItems()
        if not items:
            self.selected_key = None
            for button in (self.first_button, self.last_button, self.parent_button):
                button.setEnabled(False)
            return
        if self.store is not self.owner._sequence_store or self.paths != tuple(self.owner.volume_paths):
            self.status.setText('The dataset changed. Refresh this tree before selecting an event.')
            return
        key = items[0].data(0)
        self.selected_key = key
        first, last = self.frame_ranges[key]
        self.first_button.setText(f'First frame · {first}')
        self.last_button.setText(f'Last frame · {last}')
        for button in (self.first_button, self.last_button):
            button.setEnabled(True)
        self.parent_button.setEnabled(any(key in kids for kids in self.children.values()))
        self.status.setText(f'{self.display_labels.get(key, key)}: {self.tracks[key]["name"]}')
        # Re-resolve the identity against current edits; scene row indices can be stale.
        self.owner._store_sequence_editable_cells()
        tracks, children, _ = lineage_tracks(self.owner._sequence_editable_cells_by_index)
        try:
            if key not in tracks:
                raise ValueError('This track was removed. Refresh the tree.')
            if len(children.get(key, [])) == 1:
                mother, successors = connection_selection(tracks, key, children[key])
                self.show_connection(mother, successors, key, 'Recorded link')
                return
            has_division = len(children.get(key, [])) >= 2 or any(key in kids and len(kids) >= 2 for kids in children.values())
            if not has_division:
                current = getattr(self.owner, 'current_volume_index', 0)
                frame, index = min(tracks[key]['records'], key=lambda r: (abs(r[0] - current), r[0]))
                if sum(f == frame for f, _ in tracks[key]['records']) != 1:
                    raise ValueError('Duplicate identity records exist in the selected frame; resolve them first.')
                self.owner.show_lineage_record(frame, index)
                self.status.setText(f'{self.display_labels[key]}: {tracks[key]["name"]} · Jumped to recorded object; no division was inferred.')
                return
            mother, daughters = division_selection(tracks, children, key)
            self.show_connection(mother, daughters, key, 'Recorded division')
        except (ValueError, KeyError) as exc:
            self.status.setText(f'{self.display_labels.get(key, key)}: {self.tracks[key]["name"]} · {exc}')

    def show_connection(self, mother, successors, key, kind):
        from .initial_state_tool import _frame_number_from_path
        self.owner.open_synced_review(2)
        review = self.owner._synced_review_window
        if review is not None:
            review.show_lineage_event(mother, successors)
            left = _frame_number_from_path(self.paths[mother[0]], mother[0])
            right = _frame_number_from_path(self.paths[successors[0][0]], successors[0][0])
            first, last = self.frame_ranges[key]
            self.status.setText(f'{self.display_labels[key]}: {self.tracks[key]["name"]} · Track frames {first}–{last}. {kind}: {left} → {right}. First frame shows the track start.')

    def show_parent_connection(self):
        key = self.selected_key
        if key is None:
            return
        if self.store is not self.owner._sequence_store or self.paths != tuple(self.owner.volume_paths):
            self.status.setText('The dataset changed. Refresh this tree before navigating.')
            return
        self.owner._store_sequence_editable_cells()
        tracks, children, _ = lineage_tracks(self.owner._sequence_editable_cells_by_index)
        try:
            parent = next((p for p, kids in children.items() if key in kids), None)
            if parent is None:
                raise ValueError('No valid parent link is recorded for this track. Refresh to see current edits.')
            mother, child = connection_selection(tracks, parent, [key])
            self.show_connection(mother, child, key, 'Selected parent link')
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))

    def show_selected_record(self, last=False):
        key = self.selected_key
        if key is None:
            return
        if self.store is not self.owner._sequence_store or self.paths != tuple(self.owner.volume_paths):
            self.status.setText('The dataset changed. Refresh this tree before navigating.')
            return
        self.owner._store_sequence_editable_cells()
        tracks, _, _ = lineage_tracks(self.owner._sequence_editable_cells_by_index)
        try:
            if key not in tracks:
                raise ValueError('This track was removed. Refresh the tree.')
            frame, index = tracks[key]['records'][-1 if last else 0]
            from .initial_state_tool import _frame_number_from_path
            first_frame, last_frame = (_frame_number_from_path(self.paths[f], f)
                                       for f, _ in (tracks[key]['records'][0], tracks[key]['records'][-1]))
            self.first_button.setText(f'First frame · {first_frame}')
            self.last_button.setText(f'Last frame · {last_frame}')
            if sum(f == frame for f, _ in tracks[key]['records']) != 1:
                raise ValueError('Duplicate identity records exist in this frame; resolve them first.')
            self.owner.show_lineage_record(frame, index)
            self.status.setText(f'{self.display_labels[key]}: {tracks[key]["name"]} · Showing the {"last" if last else "first"} recorded frame.')
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))
