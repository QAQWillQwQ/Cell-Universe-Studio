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
        self.minimum_zoom = .05
        self.setCursor(QtCore.Qt.OpenHandCursor)

    def fitInView(self, *args):
        super().fitInView(*args)
        self.minimum_zoom = min(.05, self.transform().m11() * .25)

    def zoom_at(self, factor, position):
        current = self.transform().m11()
        if not math.isfinite(factor) or factor <= 0 or current <= 0:
            return
        target = min(8., max(self.minimum_zoom, current * factor))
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


class FrameRecordItem(QtWidgets.QGraphicsItem):
    """One saved observation: always a marker, with text at readable zoom."""
    def __init__(self, key, label, color, font, *, unconnected=False):
        super().__init__()
        self.label, self.color, self.font = label, QtGui.QColor(color), QtGui.QFont(font)
        metrics = QtGui.QFontMetricsF(self.font)
        self.card_rect = QtCore.QRectF(-(metrics.horizontalAdvance(label) + 16) / 2, -17,
                                      metrics.horizontalAdvance(label) + 16, 34)
        self.unconnected = unconnected
        self._detail = False
        self._radius = 6.
        self.setData(0, key)
        self.setFlag(self.ItemIsSelectable)
        self.setZValue(2)

    def boundingRect(self):
        return self.card_rect.adjusted(-2, -2, 2, 2)

    def shape(self):
        path = QtGui.QPainterPath()
        if self._detail:
            path.addRoundedRect(self.card_rect, 5, 5)
        else:
            path.addEllipse(QtCore.QPointF(), self._radius, self._radius)
        return path

    def paint(self, painter, option, widget=None):
        lod = max(.0001, QtWidgets.QStyleOptionGraphicsItem.levelOfDetailFromTransform(painter.worldTransform()))
        self._detail = lod >= .6
        pen = QtGui.QPen(QtGui.QColor('#ffffff') if self.isSelected() else self.color,
                         2 if self.isSelected() else 1)
        pen.setCosmetic(True)
        if self.unconnected:
            pen.setStyle(QtCore.Qt.DashLine)
        painter.setPen(pen)
        if self._detail:
            painter.setBrush(QtGui.QColor('#13202d'))
            painter.drawRoundedRect(self.card_rect, 5, 5)
            painter.setPen(QtGui.QColor('#f5f8fc')); painter.setFont(self.font)
            painter.drawText(self.card_rect, QtCore.Qt.AlignCenter, self.label)
        else:
            self._radius = min(15., max(5., (1.6 if self.isSelected() else 1.) / lod))
            painter.setBrush(self.color)
            painter.drawEllipse(QtCore.QPointF(), self._radius, self._radius)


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
        self.event_button = QtWidgets.QPushButton('View division / next link')
        self.first_button.clicked.connect(lambda: self.show_selected_record(False))
        self.last_button.clicked.connect(lambda: self.show_selected_record(True))
        self.parent_button.clicked.connect(self.show_parent_connection)
        self.event_button.clicked.connect(self.show_selected_event)
        self.record_buttons = (self.first_button, self.last_button, self.parent_button, self.event_button)
        for button in self.record_buttons:
            button.setEnabled(False); record_controls.addWidget(button)
        record_controls.addStretch(1)
        layout.addLayout(record_controls)
        self.selected_key = None
        self.scene.selectionChanged.connect(self.activate_selected)
        self.rebuild()

    def actual_size(self):
        self.view.resetTransform()
        if self.positions:
            key = self.selected_record if self.selected_record in self.positions else min(
                self.positions, key=lambda item: (item[1], item[2]))
            self.view.centerOn(self.positions[key])

    def fit(self):
        if not self.scene.items():
            return
        self.view.fitInView(self.scene.sceneRect(), QtCore.Qt.KeepAspectRatio)
        self.view.centerOn(self.scene.sceneRect().center())

    def rebuild(self):
        from .initial_state_tool import _frame_number_from_path
        from .lineage_frame_graph import build_frame_graph
        self.owner._store_sequence_editable_cells()
        self.paths = tuple(self.owner.volume_paths)
        self.store = self.owner._sequence_store
        self.tracks, self.children, warnings = lineage_tracks(self.owner._sequence_editable_cells_by_index)
        frame_numbers = [_frame_number_from_path(path, i) for i, path in enumerate(self.paths)]
        self.frame_graph = build_frame_graph(self.tracks, self.children, frame_numbers)
        self.scene.blockSignals(True)
        self.scene.clear()
        self.selected_key = self.selected_record = None
        for button in self.record_buttons:
            button.setEnabled(False)
        parents = {child for kids in self.children.values() for child in kids}
        roots = [key for key in self.tracks if key not in parents]
        nodes = self.frame_graph['nodes']
        first_frame = min((n['frame_number'] for n in nodes.values()), default=0)
        last_frame = max((n['frame_number'] for n in nodes.values()), default=0)
        self.frame_ranges = {key: (frame_numbers[t['records'][0][0]], frame_numbers[t['records'][-1][0]])
                             for key, t in self.tracks.items()}
        self.late_roots = {key for key in roots if self.frame_ranges[key][0] > first_frame}
        self.isolated_keys = {key for key in roots if not self.children.get(key)}
        numbers = {key: i for i, key in enumerate(self.tracks, 1)}
        self.display_labels = {key: f'{"?" if t["abnormal_records"] else "C"}{numbers[key]}'
                               for key, t in self.tracks.items()}
        self.record_labels = {key: f'{"?" if n["abnormal"] else "C"}{numbers[n["track_key"]]} · f{n["frame_number"]}'
                              for key, n in nodes.items()}
        font = QtGui.QFont(self.font()); font.setPixelSize(18)
        self.cards = {}
        palette = ['#40d9d0', '#c58af9', '#efc765', '#65ce91', '#f58fa7']
        weights, angles, sectors, colors = {}, {}, {}, {}
        def weight(key):
            weights[key] = sum(weight(k) for k in self.children.get(key, [])) or 1
            return weights[key]
        for root in roots:
            weight(root)
        def place(key, lo, hi, color):
            angles[key], sectors[key], colors[key] = (lo + hi) / 2, (lo, hi), color
            cursor = lo
            for child in self.children.get(key, []):
                end = cursor + (hi - lo) * weights[child] / weights[key]
                place(child, cursor, end, color)
                cursor = end
        cursor = -math.pi / 2
        total = sum(weights[r] for r in roots) or 1
        for i, root in enumerate(roots):
            end = cursor + math.tau * weights[root] / total
            rgb = self.tracks[root]['color']
            color = QtGui.QColor.fromRgbF(*rgb).name() if rgb is not None else palette[i % len(palette)]
            gap = min(.025, (end - cursor) / 8)
            place(root, cursor + gap, end - gap, color)
            cursor = end
        # Duplicated records are still drawn separately, but the graph helper
        # prevents invented links through an ambiguous identity and frame.
        observations = defaultdict(list)
        for key, n in nodes.items():
            observations[(n['track_key'], n['frame_number'])].append(key)
        self.node_angles = {}
        for (track, frame), keys in observations.items():
            lo, hi = sectors[track]
            spread = min(.04, (hi - lo) / (len(keys) + 1))
            for i, key in enumerate(keys):
                self.node_angles[key] = angles[track] + spread * (i - (len(keys) - 1) / 2)
        for key, n in nodes.items():
            track = n['track_key']
            is_start = (n['frame_index'], n['row_index']) == self.tracks[track]['records'][0]
            card = FrameRecordItem(key, self.record_labels[key], colors[track], font,
                                   unconnected=is_start and track in self.late_roots)
            first, last = self.frame_ranges[track]
            tip = f'{card.label}: {self.tracks[track]["name"]}\nThis record: frame {n["frame_number"]}. Track: {first}–{last}.'
            if n['abnormal']:
                tip += '\nAbnormal/Unknown spheroid annotation in this frame.'
            if n['ambiguous']:
                tip += '\nDuplicate identity in this frame; resolve before navigation.'
            if is_start and track in self.late_roots:
                tip += '\nEarlier ancestry is not connected in the loaded GT.'
            card.setToolTip(tip)
            self.cards[key] = card
        # Frame rings have a common, linear time scale. Choose enough room
        # for labels on the same ring and for labels on adjacent rings.
        diagonal = max((math.hypot(c.card_rect.width(), c.card_rect.height()) for c in self.cards.values()), default=80) + 16
        step, base = diagonal + 12, 180.
        by_frame = defaultdict(list)
        for key, n in nodes.items():
            by_frame[n['frame_number']].append(self.node_angles[key] % math.tau)
        for frame, values in by_frame.items():
            ordered = sorted(values)
            if len(ordered) < 2:
                continue
            for i, angle in enumerate(ordered):
                delta = (ordered[(i + 1) % len(ordered)] - angle) % math.tau
                required = diagonal / (2 * max(math.sin(delta / 2), 1e-8))
                base = max(base, required - step * (frame - first_frame))
        self.frame_radii = {frame: base + step * (frame - first_frame)
                            for frame in range(first_frame, last_frame + 1)}
        self.positions, self.node_rects = {}, {}
        for key, n in nodes.items():
            radius, angle = self.frame_radii[n['frame_number']], self.node_angles[key]
            point = QtCore.QPointF(radius * math.cos(angle), radius * math.sin(angle))
            self.positions[key] = point
            self.cards[key].setPos(point)
            self.node_rects[key] = self.cards[key].card_rect.translated(point)
        self.label_rects = list(self.node_rects.values())
        for frame, radius in self.frame_radii.items():
            pen = QtGui.QPen(QtGui.QColor(145, 175, 195, 48 if frame % 10 == 0 else 23), .6)
            pen.setCosmetic(True)
            ring = self.scene.addEllipse(-radius, -radius, radius * 2, radius * 2, pen)
            ring.setZValue(-3); ring.setToolTip(f'Frame {frame}')
            if frame in (first_frame, last_frame) or frame % 10 == 0:
                label = self.scene.addSimpleText(f'f{frame}')
                label.setBrush(QtGui.QColor('#a8b9c8'))
                label.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
                label.setPos(0, -radius); label.setZValue(0)
                label.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self.relationship_items = []
        for edge in self.frame_graph['edges']:
            source, target = edge['source'], edge['target']
            start, end = self.positions[source], self.positions[target]
            path = QtGui.QPainterPath(start)
            if edge['relation'] == 'continuation':
                path.lineTo(end)
            else:
                start_angle, end_angle = self.node_angles[source], self.node_angles[target]
                radius = (math.hypot(start.x(), start.y()) + math.hypot(end.x(), end.y())) / 2
                path.lineTo(QtCore.QPointF(radius * math.cos(start_angle), radius * math.sin(start_angle)))
                path.arcTo(QtCore.QRectF(-radius, -radius, 2 * radius, 2 * radius),
                           -math.degrees(start_angle), -math.degrees(end_angle - start_angle))
                path.lineTo(end)
            pen = QtGui.QPen(QtGui.QColor(colors[source[0]]), 1.1)
            pen.setCosmetic(True)
            if edge['kind'] == 'gap':
                pen.setColor(QtGui.QColor('#ffb769')); pen.setStyle(QtCore.Qt.DashLine)
            line = self.scene.addPath(path, pen); line.setZValue(-1)
            line.setData(1, edge['kind']); line.setData(2, (source, target))
            tip = f'{self.record_labels[source]} → {self.record_labels[target]}'
            if edge['kind'] == 'gap':
                tip += '\nMissing saved frames: ' + ', '.join(map(str, edge['missing_frames']))
            line.setToolTip(tip)
            self.relationship_items.append(line)
        for card in self.cards.values():
            self.scene.addItem(card)
        outer = self.frame_radii.get(last_frame, 180) + diagonal
        self.scene.setSceneRect(-outer, -outer, 2 * outer, 2 * outer)
        self.scene.blockSignals(False)
        sources = ', '.join(p.name for p in self.owner._gallery_csv_sources)
        self.caption.setText(f'{sources or "No imported GT CSV"}\nEvery recorded frame · {len(nodes)} frame records · {len(self.tracks)} tracked identities · Frames {first_frame}–{last_frame}. Time runs from inner to outer rings.')
        self.notice.setText(f'All {len(nodes)} nodes remain visible in overview. Zoom for cell and frame labels. Dashed amber links: {len(self.frame_graph["gaps"])} gaps in saved records; no missing records are invented. ?: annotation in that frame.')
        self.status.setText('; '.join([*warnings, *self.frame_graph['issues']]) or 'Click any node to view that exact frame. Use View division / next link to inspect an event. Scroll or pinch to zoom; drag to pan.')
        QtCore.QTimer.singleShot(0, self.fit)

    def activate_selected(self):
        items = self.scene.selectedItems()
        if not items:
            self.selected_key = self.selected_record = None
            for button in self.record_buttons:
                button.setEnabled(False)
            return
        if self.store is not self.owner._sequence_store or self.paths != tuple(self.owner.volume_paths):
            self.status.setText('The dataset changed. Refresh this tree before selecting a record.')
            return
        record = items[0].data(0)
        key, frame, _ = record
        self.selected_key, self.selected_record = key, record
        first, last = self.frame_ranges[key]
        self.first_button.setText(f'First frame · {first}')
        self.last_button.setText(f'Last frame · {last}')
        self.first_button.setEnabled(True); self.last_button.setEnabled(True)
        self.parent_button.setEnabled(any(key in kids for kids in self.children.values()))
        self.event_button.setEnabled(bool(self.children.get(key)))
        self.owner._store_sequence_editable_cells()
        tracks, _, _ = lineage_tracks(self.owner._sequence_editable_cells_by_index)
        try:
            matches = [r for r in tracks.get(key, {}).get('records', []) if r[0] == frame]
            if len(matches) != 1 or self.frame_graph['nodes'][record]['ambiguous']:
                raise ValueError('This record was removed or has a duplicate identity. Refresh and resolve before navigating.')
            self.owner.show_lineage_record(*matches[0])
            self.status.setText(f'{self.record_labels[record]}: {tracks[key]["name"]} · Showing this exact frame. Complete track: {first}–{last}.')
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))

    def show_selected_event(self):
        key = self.selected_key
        if key is None:
            return
        if self.store is not self.owner._sequence_store or self.paths != tuple(self.owner.volume_paths):
            self.status.setText('The dataset changed. Refresh this tree before navigating.')
            return
        self.owner._store_sequence_editable_cells()
        tracks, children, _ = lineage_tracks(self.owner._sequence_editable_cells_by_index)
        try:
            kids = children.get(key, [])
            if not kids:
                raise ValueError('This track has no recorded successor.')
            mother, successors = connection_selection(tracks, key, kids)
            self.show_connection(mother, successors, key, 'Recorded division' if len(kids) == 2 else 'Recorded link')
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))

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
