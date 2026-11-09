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
    tracks = {}
    for frame, cells in sorted(grouped.items()):
        for index, cell in enumerate(cells):
            key = str(cell.source_node_id) if cell.source_node_id else (str(cell.name) if cell.manual_lineage_linked else f'@{frame}:{index}')
            track = tracks.setdefault(key, dict(name=cell.name, records=[], parents=set()))
            track['records'].append((frame, index))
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
    return tracks, dict(children), warnings


def division_selection(tracks, children, key):
    """Resolve by saved identities, never infer a missing daughter or geometry."""
    if len(children.get(key, [])) < 2:
        key = next((p for p, kids in children.items() if key in kids and len(kids) >= 2), key)
    kids = children.get(key, [])
    if len(kids) < 2:
        raise ValueError('This cell has no recorded division in the loaded GT. No relationship was inferred.')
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
        # Separate founder sectors; reserve arc length for their descendants.
        leaves = {}
        def count_leaves(key):
            leaves[key] = sum(count_leaves(k) for k in self.children.get(key, [])) or 1
            return leaves[key]
        for root in roots:
            count_leaves(root)
        total = sum(leaves[root] for root in roots) or 1
        positions = {}
        root_radius = 60.
        first_frame = min((r[0] for t in self.tracks.values() for r in t["records"]), default=0)
        last_frame = max((r[0] for t in self.tracks.values() for r in t["records"]), default=1)
        def frame_radius(frame):
            return root_radius + 600 * (frame - first_frame) / max(1, last_frame - first_frame)
        starts = {}
        palette = ['#40d9d0', '#c58af9', '#efc765', '#65ce91', '#f58fa7']
        def place(key, lo, hi, depth, color):
            angle = (lo + hi) / 2
            radius = frame_radius(self.tracks[key]["records"][-1][0])
            start_radius = frame_radius(self.tracks[key]["records"][0][0])
            starts[key] = (start_radius * math.cos(angle), start_radius * math.sin(angle))
            positions[key] = (radius * math.cos(angle), radius * math.sin(angle), color, angle, radius)
            cursor = lo
            for child in self.children.get(key, []):
                end = cursor + (hi - lo) * leaves[child] / leaves[key]
                place(child, cursor, end, depth + 1, color)
                cursor = end
        cursor = -math.pi / 2
        for index, root in enumerate(roots):
            end = cursor + math.tau * leaves[root] / total
            place(root, cursor + .025, end - .025, 0, palette[index % len(palette)])
            cursor = end
        outer = max((p[4] for p in positions.values()), default=300)
        for radius in range(int(root_radius), int(outer) + 1, 115):
            self.scene.addEllipse(-radius, -radius, radius * 2, radius * 2,
                                  QtGui.QPen(QtGui.QColor(150, 185, 210, 35), 1))
        for parent, kids in self.children.items():
            px, py, color, _, _ = positions[parent]
            for child in kids:
                cx, cy = starts[child]
                self.scene.addLine(px, py, cx, cy, QtGui.QPen(QtGui.QColor(color), 2.5))
        from .initial_state_tool import _frame_number_from_path
        for key, (cx, cy, color, _, _) in positions.items():
            sx, sy = starts[key]
            self.scene.addLine(sx, sy, cx, cy, QtGui.QPen(QtGui.QColor(color), 2.5))
        self.label_rects = []
        self.display_labels = {}
        font = QtGui.QFont(self.font()); font.setPixelSize(20)
        metrics = QtGui.QFontMetricsF(font)
        # Compact display keys keep the complete circular overview legible.
        # They do not replace CSV identities: full names remain in tooltips
        # and the detail line, and selections always carry the original key.
        for number, key in enumerate(self.tracks, 1):
            self.display_labels[key] = f'C{number}'
        for key in sorted(positions, key=lambda k: positions[k][4]):
            cx, cy, color, angle, radius = positions[key]
            track = self.tracks[key]
            label_text = self.display_labels[key]
            width, height = metrics.horizontalAdvance(label_text) + 14, 30
            # Keep nodes fixed on their branches. Move only the label and draw
            # a leader to its own node whenever more space is required.
            rect = None
            for distance in range(18, 2000, 12):
                for tangent in (0, 24, -24, 48, -48, 72, -72):
                    x = cx + distance * math.cos(angle) - tangent * math.sin(angle)
                    y = cy + distance * math.sin(angle) + tangent * math.cos(angle)
                    candidate = QtCore.QRectF(x - width / 2, y - height / 2, width, height)
                    if not any(candidate.adjusted(-5, -5, 5, 5).intersects(other) for other in self.label_rects):
                        rect = candidate
                        break
                if rect is not None:
                    break
            self.label_rects.append(rect)
            leader = self.scene.addLine(cx, cy, rect.center().x(), rect.center().y(),
                                       QtGui.QPen(QtGui.QColor(color), 1))
            leader.setZValue(-.5)
            self.scene.addEllipse(cx - 4, cy - 4, 8, 8, QtGui.QPen(QtGui.QColor(color)), QtGui.QBrush(QtGui.QColor(color)))
            shape = QtGui.QPainterPath(); shape.addRoundedRect(rect, 4, 4)
            card = self.scene.addPath(shape, QtGui.QPen(QtGui.QColor(color), 1.5), QtGui.QBrush(QtGui.QColor('#13202d')))
            card.setFlag(QtWidgets.QGraphicsItem.ItemIsSelectable); card.setData(0, key)
            first, last = track['records'][0][0], track['records'][-1][0]
            first = _frame_number_from_path(self.paths[first], first)
            last = _frame_number_from_path(self.paths[last], last)
            card.setToolTip(f'{label_text}: {track["name"]}\nFrames {first}–{last} · {len(track["records"])} records')
            label = QtWidgets.QGraphicsSimpleTextItem(label_text, card)
            label.setFont(font); label.setBrush(QtGui.QColor('#f5f8fc'))
            label.setPos(rect.x() + 7, rect.y() + 2)
            label.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-32, -32, 32, 32))
        self.scene.blockSignals(False)
        sources = ', '.join(p.name for p in self.owner._gallery_csv_sources)
        self.caption.setText(f'{sources or "No imported GT CSV"}\n{len(self.tracks)} cell tracks · {sum(len(v) >= 2 for v in self.children.values())} recorded divisions. Time grows outward; families occupy separate sectors. C labels are display keys; hover for full CSV names and frame ranges.')
        self.status.setText('; '.join(warnings) if warnings else 'Click a division to view mother and daughters. Pinch or scroll to zoom; drag anywhere to pan.')
        QtCore.QTimer.singleShot(0, self.fit)

    def activate_selected(self):
        items = self.scene.selectedItems()
        if not items:
            return
        if self.store is not self.owner._sequence_store or self.paths != tuple(self.owner.volume_paths):
            self.status.setText('The dataset changed. Refresh this tree before selecting an event.')
            return
        key = items[0].data(0)
        self.status.setText(f'{self.display_labels.get(key, key)}: {self.tracks[key]["name"]}')
        # Re-resolve the identity against current edits; scene row indices can be stale.
        tracks, children, _ = lineage_tracks(self.owner._sequence_editable_cells_by_index)
        try:
            mother, daughters = division_selection(tracks, children, items[0].data(0))
            self.owner.open_synced_review(2)
            review = self.owner._synced_review_window
            if review is not None:
                review.show_lineage_event(mother, daughters)
                self.status.setText(f'{self.display_labels[key]}: {self.tracks[key]["name"]} · Mother and daughters highlighted in synchronized views.')
        except (ValueError, KeyError) as exc:
            self.status.setText(f'{self.display_labels.get(key, key)}: {self.tracks[key]["name"]} · {exc}')
