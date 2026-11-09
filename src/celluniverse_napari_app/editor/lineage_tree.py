"""Read-only lineage navigation from the initializer's imported GT records."""
from collections import defaultdict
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
    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        scale = self.transform().m11() * factor
        if .15 <= scale <= 3:
            self.scale(factor, factor)
        event.accept()


class LineageTreeWindow(QtWidgets.QDialog):
    def __init__(self, owner):
        super().__init__(owner, QtCore.Qt.Window)
        self.owner = owner
        self.setWindowTitle('GT Lineage Tree')
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.resize(1100, 760)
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
        self.view.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.view.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.view.setStyleSheet('QGraphicsView {background: transparent; border: 0;}')
        self.view.viewport().setAutoFillBackground(False)
        layout.addWidget(self.view, 1)
        self.status = QtWidgets.QLabel('Click a division to view its mother and daughters. Scroll to zoom; drag to pan.')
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
        metrics = QtGui.QFontMetricsF(self.font())
        widths = {key: max(260., metrics.horizontalAdvance(track['name']) + 40)
                  for key, track in self.tracks.items()}
        spans = {}
        def measure(key):
            spans[key] = max(widths[key], sum(measure(k) + 32 for k in self.children.get(key, [])) - 32)
            return spans[key]
        positions = {}
        def place(key, x, depth, color):
            positions[key] = (x + spans[key] / 2, depth * 130, color)
            child_x = x
            for child in self.children.get(key, []):
                place(child, child_x, depth + 1, color)
                child_x += spans[child] + 32
        palette = ['#40d9d0', '#c58af9', '#efc765', '#65ce91', '#f58fa7']
        x = 0
        for index, root in enumerate(roots):
            measure(root); place(root, x, 0, palette[index % len(palette)]); x += spans[root] + 64
        for parent, kids in self.children.items():
            px, py, color = positions[parent]
            for child in kids:
                cx, cy, _ = positions[child]
                path = QtGui.QPainterPath(QtCore.QPointF(px, py + 68))
                path.cubicTo(px, py + 100, cx, cy - 32, cx, cy)
                self.scene.addPath(path, QtGui.QPen(QtGui.QColor(color), 2))
        from .initial_state_tool import _frame_number_from_path
        for key, (cx, y, color) in positions.items():
            track = self.tracks[key]; width = widths[key]
            shape = QtGui.QPainterPath()
            shape.addRoundedRect(QtCore.QRectF(cx - width / 2, y, width, 68), 12, 12)
            card = self.scene.addPath(shape, QtGui.QPen(QtGui.QColor(color), 1.5),
                                      QtGui.QBrush(QtGui.QColor('#172333')))
            card.setFlag(QtWidgets.QGraphicsItem.ItemIsSelectable)
            card.setData(0, key)
            card.setToolTip(track['name'] + '\nClick to inspect the recorded division')
            first, last = track['records'][0][0], track['records'][-1][0]
            first = _frame_number_from_path(self.paths[first], first)
            last = _frame_number_from_path(self.paths[last], last)
            label = QtWidgets.QGraphicsSimpleTextItem(track['name'], card)
            label.setFont(self.font()); label.setBrush(QtGui.QColor('#f5f8fc'))
            label.setPos(cx - width / 2 + 16, y + 10)
            detail = QtWidgets.QGraphicsSimpleTextItem(f'Frames {first}–{last}  ·  {len(track["records"])} records', card)
            detail.setBrush(QtGui.QColor('#b6cbdc')); detail.setPos(cx - width / 2 + 16, y + 38)
            for text in (label, detail):
                text.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-32, -32, 32, 32))
        self.scene.blockSignals(False)
        sources = ', '.join(p.name for p in self.owner._gallery_csv_sources)
        self.caption.setText(f'{sources or "No imported GT CSV"}\n{len(self.tracks)} cell tracks · {sum(len(v) >= 2 for v in self.children.values())} recorded divisions. Branch depth runs downward; cards show actual frame ranges.')
        self.status.setText('; '.join(warnings) if warnings else 'Click a division to view mother and daughters. Scroll to zoom; drag to pan.')
        self.actual_size()
        if roots:
            rx, ry, _ = positions[roots[0]]
            self.view.centerOn(rx, ry + 180)

    def activate_selected(self):
        items = self.scene.selectedItems()
        if not items:
            return
        if self.store is not self.owner._sequence_store or self.paths != tuple(self.owner.volume_paths):
            self.status.setText('The dataset changed. Refresh this tree before selecting an event.')
            return
        # Re-resolve the identity against current edits; scene row indices can be stale.
        tracks, children, _ = lineage_tracks(self.owner._sequence_editable_cells_by_index)
        try:
            mother, daughters = division_selection(tracks, children, items[0].data(0))
            self.owner.open_synced_review(2)
            review = self.owner._synced_review_window
            if review is not None:
                review.show_lineage_event(mother, daughters)
                self.status.setText('Mother and daughter frames are highlighted in synchronized views.')
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))
