"""Read-only lineage navigation from the initializer's imported GT records."""
from collections import defaultdict
import hashlib
import math
import time
from PyQt5 import QtCore, QtGui, QtWidgets
from ..runtime.performance_diagnostics import timed_stage
from ..runtime.runtime_diagnostics import record_event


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
    from ..tracking.manual_lineage import explicitly_abnormal
    tracks = {}
    for frame, cells in sorted(grouped.items()):
        for index, cell in enumerate(cells):
            key = str(cell.source_node_id) if cell.source_node_id else (str(cell.name) if cell.manual_lineage_linked else f'@{frame}:{index}')
            track = tracks.setdefault(key, dict(name=cell.name, records=[], parents=set(), abnormal_records=[], color=None))
            track['records'].append((frame, index))
            observation = getattr(cell, 'abnormal_observation_id', '')
            incoming = getattr(cell, 'abnormal_sources', ())
            if observation or incoming:
                track.setdefault('abnormal_links', {})[frame, index] = (observation, incoming)
            color = getattr(cell, 'lineage_color_rgb', None)
            if track['color'] is None and isinstance(color, (tuple, list)) and len(color) == 3:
                try:
                    rgb = tuple(float(c) for c in color)
                    if all(math.isfinite(c) and 0 <= c <= 1 for c in rgb):
                        track['color'] = rgb
                except (TypeError, ValueError):
                    pass
            if is_abnormal_spheroid(cell) or explicitly_abnormal(cell):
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


def component_review_colors(tracks, roots, late_roots):
    """Keep founder colors; distinguish disconnected components for review only.

    Saved family colors are not proof of an incoming edge. Use stable identity
    order and perceptual separation from every founder and previously assigned
    review color. No cell metadata is changed by this display mapping.
    """
    def lab(color):
        rgb = QtGui.QColor(color).getRgbF()[:3]
        r, g, b = (v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgb)
        l = (.4122214708*r + .5363325363*g + .0514459929*b) ** (1/3)
        m = (.2119034982*r + .6806995451*g + .1073969566*b) ** (1/3)
        s = (.0883024619*r + .2817188376*g + .6299787005*b) ** (1/3)
        return (.2104542553*l + .793617785*m - .0040720468*s,
                1.9779984951*l - 2.428592205*m + .4505937099*s,
                .0259040371*l + .7827717662*m - .808675766*s)

    palette = ['#40d9d0', '#c58af9', '#efc765', '#65ce91', '#f58fa7']
    colors = {}
    for i, root in enumerate(sorted(set(roots) - set(late_roots))):
        rgb = tracks[root]['color']
        colors[root] = QtGui.QColor.fromRgbF(*rgb).name() if rgb is not None else palette[i % len(palette)]
    # Saturated and lighter alternatives, avoiding near-black unreadable lines.
    candidates = [QtGui.QColor.fromHsv(hue, saturation, value).name()
                  for hue in range(0, 360, 10)
                  for saturation, value in ((210, 255), (130, 255), (240, 205))]
    remaining = {color: lab(color) for color in candidates
                 if color not in colors.values() and lab(color)[0] >= .65}
    used = [lab(color) for color in colors.values()]
    nearest = {}
    for root in sorted(late_roots):
        if not remaining:
            # Very large datasets still get unique colors, never a cyclic palette.
            remaining = {QtGui.QColor.fromHsv(h, s, 235).name(): lab(QtGui.QColor.fromHsv(h, s, 235))
                         for h in range(360) for s in (90, 170, 250)
                         if QtGui.QColor.fromHsv(h, s, 235).name() not in colors.values()
                         and lab(QtGui.QColor.fromHsv(h, s, 235))[0] >= .65}
        if not nearest:
            nearest = {color: min((math.dist(value, previous) for previous in used), default=math.inf)
                       for color, value in remaining.items()}
        color = max(remaining, key=nearest.__getitem__)
        colors[root] = color
        chosen = remaining.pop(color)
        used.append(chosen)
        del nearest[color]
        for candidate, value in remaining.items():
            nearest[candidate] = min(nearest[candidate], math.dist(value, chosen))
    return colors


def abnormal_families(graph):
    """Partition marked observations using only the edges actually displayed."""
    neighbors = {key: [] for key, node in graph['nodes'].items() if node['abnormal']}
    for edge in graph['edges']:
        source, target = edge['source'], edge['target']
        if source in neighbors and target in neighbors:
            neighbors[source].append(target)
            neighbors[target].append(source)
    families = []
    used_colors = set()
    for key in sorted(neighbors, key=lambda k: (k[1], k[0], k[2])):
        if key not in neighbors:
            continue
        records, pending = [], [key]
        while pending:
            record = pending.pop()
            if record in neighbors:
                records.append(record)
                pending.extend(neighbors.pop(record))
        # The earliest recorded identity anchors a stable display color on reopen.
        seed = f'{key[0]}:{graph["nodes"][key]["frame_number"]}'
        hue = int.from_bytes(hashlib.sha256(seed.encode()).digest()[:2], 'big') % 360
        attempt = 0
        while True:
            color = QtGui.QColor.fromHsv((hue + 137 * attempt) % 360,
                                          183 - (attempt // 360) % 64, 250).name()
            if color not in used_colors or attempt >= 360 * 64:
                break
            attempt += 1
        used_colors.add(color)
        families.append((records, color))
    return families


class BranchReviewColors:
    """Display-only colors shared by tree and 3D; rebuild only after metadata changes."""
    def __init__(self):
        self.signature = None
        self.colors = {}

    def update(self, grouped, frame_numbers=None):
        from ..annotations.annotation_metadata import is_abnormal_spheroid
        from ..tracking.manual_lineage import explicitly_abnormal
        from .lineage_frame_graph import build_frame_graph
        signature = tuple((frame, tuple((id(c), c.name, c.source_node_id,
                           c.source_parent_id, c.manual_lineage_linked,
                           is_abnormal_spheroid(c) or explicitly_abnormal(c),
                           getattr(c, 'abnormal_observation_id', ''), tuple(getattr(c, 'abnormal_sources', ())),
                           tuple(getattr(c, "lineage_color_rgb", None) or ())) for c in cells))
                          for frame, cells in sorted(grouped.items()))
        signature = (tuple(frame_numbers) if frame_numbers is not None else None, signature)
        if signature == self.signature:
            return False
        tracks, children, _ = lineage_tracks(grouped)
        parents = {child for kids in children.values() for child in kids}
        roots = set(tracks) - parents
        first = min((f for t in tracks.values() for f, _ in t['records']), default=0)
        late = {r for r in roots if tracks[r]['records'][0][0] > first}
        palette = component_review_colors(tracks, roots, late)
        colors = {}
        for root in late:
            rgb = QtGui.QColor(palette[root]).getRgbF()[:3]
            pending = [root]
            while pending:
                key = pending.pop()
                for frame, index in tracks[key]['records']:
                    colors[id(grouped[frame][index])] = rgb
                pending.extend(children.get(key, ()))
        if any(t['abnormal_records'] for t in tracks.values()):
            if frame_numbers is None:
                frame_numbers = [i + 1 for i in range(max(grouped) + 1)]
            graph = build_frame_graph(tracks, children, frame_numbers)
            for records, color in abnormal_families(graph):
                rgb = QtGui.QColor(color).getRgbF()[:3]
                for _, frame, index in records:
                    colors[id(grouped[frame][index])] = rgb
        changed = colors != self.colors
        self.colors, self.signature = colors, signature
        return changed

    def color(self, cell):
        return self.colors.get(id(cell))


def early_terminal_tracks(tracks, children, final_frame):
    """Flag missing continuation, not biological death or invented observations."""
    return {key: track['records'][-1] for key, track in tracks.items()
            if not children.get(key) and track['records'][-1][0] < final_frame
            and track['records'][-1] not in track['abnormal_records']}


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
    record_clicked = QtCore.pyqtSignal()
    navigation_interrupted = QtCore.pyqtSignal()

    def __init__(self, *args):
        super().__init__(*args)
        self.setTransformationAnchor(self.NoAnchor)
        self.setResizeAnchor(self.AnchorViewCenter)
        self._press_pos = None
        self._pressed_record = None
        self._drag_pos = None
        self._dragging = False
        self.minimum_zoom = .05
        self._records = {}
        self._label_guides = ()
        self._frame_rings = ()
        self._caption_cache = {}
        self._motion = self._pending_input = None
        self.labels_visible = True
        self._screen_cache = None
        self._scene_points = None
        self._moving_labels = None
        self._settle_timer = QtCore.QTimer(self, singleShot=True, interval=90)
        self._settle_timer.timeout.connect(self._finish_motion)
        self._hover_record = None
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setCursor(QtCore.Qt.OpenHandCursor)
        if self.scene() is not None:
            self.scene().selectionChanged.connect(self._update_highlights)
            self.scene().changed.connect(self._scene_changed)

    def _scene_changed(self, _regions):
        # Selection also emits changed. Its highlight is a separate overlay
        # and must not invalidate the projection or run label placement.
        if self._scene_points is None or all(
                card.pos() == p for card, p in zip(self._records.values(), self._scene_points)):
            return
        self._screen_cache = None
        self._scene_points = None

    def _begin_motion(self):
        if not self._settle_timer.isActive():
            self._moving_labels = self._screen_cache[1]['labels'] if self._screen_cache else ()
            self._motion = dict(inputs=0, paints=0, total_paint_ms=0., max_paint_ms=0.,
                                max_input_to_paint_ms=0.)
            self.viewport().update()
        self._motion['inputs'] += 1
        if self._pending_input is None:
            self._pending_input = time.perf_counter()
        self._settle_timer.start()

    def _finish_motion(self):
        self._pending_input = None
        self._moving_labels = None
        self._screen_cache = None
        if self._motion:
            record_event('lineage_tree_motion', **self._motion, zoom=self.transform().m11(),
                         records=len(self._records), labels=self.labels_visible)
            self._motion = None
        self.viewport().update()

    @timed_stage
    def paintEvent(self, event):
        motion = self._motion
        if motion is None:
            return super().paintEvent(event)
        started = time.perf_counter()
        super().paintEvent(event)
        ended = time.perf_counter()
        ms = (ended - started) * 1000
        motion['paints'] += 1
        motion['total_paint_ms'] += ms
        motion['max_paint_ms'] = max(motion['max_paint_ms'], ms)
        if self._pending_input is not None:
            motion['max_input_to_paint_ms'] = max(
                motion['max_input_to_paint_ms'], (ended - self._pending_input) * 1000)
            self._pending_input = None

    def drawBackground(self, painter, rect):
        super().drawBackground(painter, rect)
        if not self._frame_rings:
            return
        # During a gesture, keep the labelled time scale and all biological
        # data. The final paint restores every minor ring. Skip circles which
        # cannot intersect the exposed rectangle even when deeply zoomed in.
        pad = 2 / max(self.transform().m11(), 1e-8)
        near = math.hypot(max(0., rect.left(), -rect.right()), max(0., rect.top(), -rect.bottom())) - pad
        far = math.hypot(max(-rect.left(), rect.right()), max(-rect.top(), rect.bottom())) + pad
        painter.save()
        painter.setBrush(QtCore.Qt.NoBrush)
        center = QtCore.QPointF()
        for radius, major, pen in self._frame_rings:
            if near <= radius <= far and (major or self._motion is None):
                painter.setPen(pen)
                painter.drawEllipse(center, radius, radius)
        painter.restore()

    def set_frame_records(self, cards, guides=(), rings=()):
        self._records = dict(cards)
        self._scene_points = self._moving_labels = None
        self._settle_timer.stop()
        self._motion = self._pending_input = None
        self._caption_cache.clear()
        self._frame_rings = tuple(rings)
        self._label_guides = tuple(guides)
        self._screen_cache = None
        self._hover_record = None
        self._press_pos = self._drag_pos = self._pressed_record = None
        self._dragging = False
        self.viewport().update()

    def set_labels_visible(self, visible):
        self.labels_visible = bool(visible)
        self._moving_labels = None
        self._screen_cache = None
        self._pressed_record = self._hover_record = None
        QtWidgets.QToolTip.hideText()
        self.viewport().update()

    def _place_record_labels(self, points, bounds, metrics, guides, overview):
        from .lineage_label_layout import place_screen_labels

        groups = defaultdict(list)
        for key in points:
            groups[key[0]].append(key)
        tracks = [sorted(keys, key=lambda key: (key[1], key[2])) for keys in groups.values()]
        midpoints = [keys[len(keys) // 2] for keys in tracks]
        # Try one real observation per visible identity first. If its midpoint
        # is crowded, its visible endpoints can still identify the branch.
        if overview:
            order = dict.fromkeys(midpoints + [keys[0] for keys in tracks] + [keys[-1] for keys in tracks])
        else:
            order = dict.fromkeys([*midpoints, *points])
        height = max(23., metrics.height() + 6)
        candidates = []
        for key in order:
            text = self._records[key].label
            if overview:
                text = text.split(' · ')[0]
            candidates.append(dict(key=key, point=points[key], text=text,
                                   width=metrics.horizontalAdvance(text) + 12, height=height))
        # A caption may sit near a record but must never cover another dot.
        obstacles = list(guides)
        obstacles.extend(QtCore.QRectF(p.x() - 2, p.y() - 2, 4, 4) for p in points.values())
        return place_screen_labels(candidates, bounds, obstacles, nearby=True, overview=overview)

    def screen_layout(self):
        """One shared logical-pixel layout for painting, hover and clicks."""
        transform = self.viewportTransform()
        bounds = QtCore.QRectF(self.viewport().rect()).adjusted(6, 6, -6, -6)
        signature = (transform.m11(), transform.m12(), transform.m21(), transform.m22(),
                     transform.dx(), transform.dy(), bounds.width(), bounds.height(),
                     self.viewport().devicePixelRatioF(), self.font().key())
        if self._screen_cache is not None and self._screen_cache[0] == signature:
            return self._screen_cache[1]
        if self._scene_points is None:
            self._scene_points = QtGui.QPolygonF([card.pos() for card in self._records.values()])
        projected = transform.map(self._scene_points)
        # PyQt iterates a QPolygonF by reference. Keep owning values for hit
        # testing and captions after the temporary projected polygon is freed.
        points = {key: QtCore.QPointF(point) for key, point in zip(self._records, projected)
                  if bounds.contains(point)}
        overview = self.transform().m11() < .22
        font = QtGui.QFont(self.font())
        font.setPixelSize(12)
        guides, guide_rects, labels = [], [], []
        if self.labels_visible:
            metrics = QtGui.QFontMetricsF(font)
            for text, position in self._label_guides:
                rect = QtCore.QRectF(transform.map(position),
                                     QtCore.QSizeF(metrics.horizontalAdvance(text) + 2, metrics.height()))
                if bounds.contains(rect) and not any(rect.adjusted(0, -3, 0, 3).intersects(r) for r in guide_rects):
                    guides.append((text, rect))
                    guide_rects.append(rect)
            if self._moving_labels is None:
                labels = self._place_record_labels(points, bounds, metrics, guide_rects, overview)
            else:
                # Keep captions attached to their observations through a burst.
                # Resolve the full collision layout once the view has settled.
                occupied = QtGui.QRegion()
                for label in self._moving_labels:
                    point = points.get(label['key'])
                    if point is None:
                        continue
                    rect = label['rect'].translated(point - label['point'])
                    if bounds.contains(rect) and not occupied.intersects(rect.toAlignedRect()):
                        labels.append(dict(label, rect=rect, point=point))
                        occupied |= QtGui.QRegion(rect.toAlignedRect())
        layout = dict(points=points, labels=labels, guides=guides, guide_rects=guide_rects,
                      overview=overview, font=font, bounds=bounds)
        self._screen_cache = signature, layout
        return layout

    def record_at(self, position):
        layout = self.screen_layout()
        point = QtCore.QPointF(position)
        for label in reversed(layout['labels'] + self.screen_callouts(layout)):
            if label['rect'].contains(point):
                return label['key']
        # The pointer can move many times between paints. Index the visible
        # dots once per layout, preserving the original order for exact ties.
        if 'hit_grid' not in layout:
            grid = defaultdict(list)
            for order, (key, center) in enumerate(layout['points'].items()):
                grid[int(center.x() // 16), int(center.y() // 16)].append((order, key, center))
            layout['hit_grid'] = grid
        x, y = point.x(), point.y()
        nearest, best = None, (8. ** 2, -1)
        for ix in range(math.floor((x - 8) / 16), math.floor((x + 8) / 16) + 1):
            for iy in range(math.floor((y - 8) / 16), math.floor((y + 8) / 16) + 1):
                for order, key, center in layout['hit_grid'].get((ix, iy), ()):
                    distance = ((x - center.x()) ** 2 + (y - center.y()) ** 2, order)
                    if distance < best:
                        nearest, best = key, distance
        return nearest

    def _active_records(self, layout):
        active = [item.data(0) for item in self.scene().selectedItems() if isinstance(item, FrameRecordItem)]
        active = [key for key in active if key in layout['points']]
        if self._hover_record in layout['points'] and self._hover_record not in active:
            active.append(self._hover_record)
        return active

    def _update_highlights(self):
        """Repaint only the old and new dots, captions and leader lines."""
        if self._screen_cache is None:
            self.viewport().update()
            return
        layout = self._screen_cache[1]
        region = self._highlight_region(layout, self._active_records(layout))
        self.viewport().update(region | layout.get('highlights', QtGui.QRegion()))
        layout['highlights'] = region

    def _highlight_region(self, layout, active):
        region = QtGui.QRegion()
        for key in active:
            center = layout['points'][key]
            area = QtCore.QRectF(center.x() - 6, center.y() - 6, 12, 12)
            for label in layout['labels'] + self.screen_callouts(layout, active):
                if label['key'] == key:
                    area = area.united(label['rect'])
            region |= QtGui.QRegion(area.adjusted(-2, -2, 2, 2).toAlignedRect())
        return region

    def screen_callouts(self, layout=None, active=None):
        from .lineage_label_layout import place_screen_labels
        if not self.labels_visible:
            return []
        layout = self.screen_layout() if layout is None else layout
        active = self._active_records(layout) if active is None else active
        if not active:
            return []
        if layout.get('callout_keys') == tuple(active):
            return layout['callouts']
        metrics = QtGui.QFontMetricsF(layout['font'])
        candidates = [dict(key=key, point=layout['points'][key], text=self._records[key].label,
                           width=metrics.horizontalAdvance(self._records[key].label) + 16,
                           height=max(25., metrics.height() + 8)) for key in active]
        layout['callout_keys'] = tuple(active)
        layout['callouts'] = place_screen_labels(
            candidates, layout['bounds'], occupied=layout['guide_rects'] + [item['rect'] for item in layout['labels']])
        return layout['callouts']

    def _paint_screen_label(self, painter, label, *, active=False, sprite=None):
        card = self._records[label['key']]
        rect, point = label['rect'], label['point']
        if not rect.contains(point):
            end = QtCore.QPointF(max(rect.left(), min(rect.right(), point.x())),
                                max(rect.top(), min(rect.bottom(), point.y())))
            # A neutral dashed leader identifies a displaced caption; saved
            # biological relationships keep their solid family colors.
            painter.setPen(QtGui.QPen(QtGui.QColor('#8b9daa'), .8, QtCore.Qt.DotLine))
            painter.drawLine(point, end)
        if sprite is not None:
            painter.drawPixmap(rect.topLeft() - QtCore.QPointF(1, 1), sprite)
            return
        self._draw_caption(painter, rect, card, label['text'], active)

    @staticmethod
    def _draw_caption(painter, rect, card, text, active):
        pen = QtGui.QPen(QtGui.QColor('#ffffff') if active else card.color, 1.5 if active else 1.)
        if card.unconnected:
            pen.setStyle(QtCore.Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(QtGui.QColor(16, 29, 41, 242))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QtGui.QColor('#f5f8fc'))
        painter.drawText(rect, QtCore.Qt.AlignCenter, text)

    def _render_record_labels(self, layout):
        # Reuse small, fixed pixel captions across transforms. A Retina
        # viewport bitmap costs ~15 MiB even when most of it is transparent.
        groups = defaultdict(list)
        for key, point in layout['points'].items():
            groups[self._records[key].color.rgba()].append(point)
        layout['dots'] = [(QtGui.QPen(QtGui.QColor.fromRgba(rgba), 3.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap),
                           QtGui.QPolygonF(points)) for rgba, points in groups.items()]
        ratio = self.viewport().devicePixelRatioF()
        font = layout['font']
        font_key = font.key()
        captions = []
        for label in layout['labels']:
            card = self._records[label['key']]
            key = (label['text'], card.color.rgba(), card.unconnected, font_key, ratio)
            sprite = self._caption_cache.get(key)
            if sprite is None:
                rect = QtCore.QRectF(QtCore.QPointF(1, 1), label['rect'].size())
                sprite = QtGui.QPixmap(math.ceil((rect.width()+2)*ratio), math.ceil((rect.height()+2)*ratio))
                sprite.setDevicePixelRatio(ratio)
                sprite.fill(QtCore.Qt.transparent)
                p = QtGui.QPainter(sprite)
                p.setFont(font)
                p.setRenderHint(QtGui.QPainter.Antialiasing)
                self._draw_caption(p, rect, card, label['text'], False)
                p.end()
                if len(self._caption_cache) >= 192:
                    self._caption_cache.pop(next(iter(self._caption_cache)))
                self._caption_cache[key] = sprite
            captions.append((label, sprite))
        layout['captions'] = captions

    def _paint_records(self, painter, layout):
        if 'captions' not in layout:
            self._render_record_labels(layout)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setFont(layout['font'])
        painter.setPen(QtGui.QColor('#a8b9c8'))
        for text, rect in layout['guides']:
            painter.drawText(rect, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, text)
        for pen, dots in layout['dots']:
            painter.setPen(pen)
            painter.drawPoints(dots)
        for label, sprite in layout['captions']:
            self._paint_screen_label(painter, label, sprite=sprite)

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if not self._records:
            return
        layout = self.screen_layout()
        painter.save()
        painter.resetTransform()
        painter.setClipRect(self.viewport().rect())
        self._paint_records(painter, layout)
        active = self._active_records(layout)
        if not active:
            painter.restore()
            return
        # A new transform may move an already selected record before the
        # next hover event. Keep its updated location for invalidation.
        if 'highlights' not in layout:
            layout['highlights'] = self._highlight_region(layout, active)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setFont(layout['font'])
        for label in layout['labels']:
            if label['key'] in active and self._records[label['key']].isSelected():
                self._paint_screen_label(painter, label, active=True)
        for key in active:
            point = layout['points'][key]
            painter.setPen(QtGui.QPen(QtGui.QColor('#ffffff'), 1.5))
            painter.setBrush(self._records[key].color)
            painter.drawEllipse(point, 4., 4.)
        for label in self.screen_callouts(layout, active):
            self._paint_screen_label(painter, label, active=True)
        painter.restore()

    def fitInView(self, *args):
        super().fitInView(*args)
        self.minimum_zoom = min(.05, self.transform().m11() * .25)

    def zoom_at(self, factor, position, *, gesture=False):
        current = self.transform().m11()
        if not math.isfinite(factor) or factor <= 0 or current <= 0:
            return
        self.navigation_interrupted.emit()
        if self._press_pos is not None:
            self._dragging = True
        self._hover_record = None
        QtWidgets.QToolTip.hideText()
        target = min(8., max(self.minimum_zoom, current * factor))
        if gesture:
            self._begin_motion()
        else:
            self._settle_timer.stop()
            self._moving_labels = None
            self._motion = self._pending_input = None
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
            self.zoom_at(math.exp(max(-1., min(1., amount))), event.pos(), gesture=True)
        event.accept()

    def _native_zoom(self, event):
        if event.type() == QtCore.QEvent.NativeGesture and event.gestureType() == QtCore.Qt.ZoomNativeGesture:
            self.zoom_at(math.exp(max(-1., min(1., event.value()))), event.pos(), gesture=True)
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
        if event.type() == QtCore.QEvent.ToolTip and self._records:
            key = self.record_at(event.pos()) if self.labels_visible else None
            if key is not None:
                QtWidgets.QToolTip.showText(event.globalPos(), self._records[key].toolTip(), self.viewport())
            else:
                QtWidgets.QToolTip.hideText()
            event.accept()
            return True
        if event.type() == QtCore.QEvent.Leave and self._hover_record is not None:
            self._hover_record = None
            self._update_highlights()
        return super().viewportEvent(event)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.navigation_interrupted.emit()
            self._press_pos = self._drag_pos = event.pos()
            self._dragging = False
            self._pressed_record = self.record_at(event.pos()) if self._records else None
            if self._hover_record is not None:
                self._hover_record = None
                self._update_highlights()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._press_pos is not None:
            if (event.pos() - self._press_pos).manhattanLength() >= QtWidgets.QApplication.startDragDistance():
                self._dragging = True
            if self._dragging:
                self._begin_motion()
                self.setCursor(QtCore.Qt.ClosedHandCursor)
                delta = event.pos() - self._drag_pos
                self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
                self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self._drag_pos = event.pos()
            event.accept()
            return
        if self._records:
            record = self.record_at(event.pos())
            if record != self._hover_record:
                self._hover_record = record
                self._update_highlights()
            self.setCursor(QtCore.Qt.PointingHandCursor if record is not None else QtCore.Qt.OpenHandCursor)
            # Dot and label picking already used the exact painted layout.
            # Do not also ask the scene to test every path under the pointer.
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self._press_pos is not None:
            if (not self._dragging and
                    (event.pos() - self._press_pos).manhattanLength() < QtWidgets.QApplication.startDragDistance()):
                item = self._records.get(self._pressed_record) if self._records else self.itemAt(event.pos())
                while item is not None and item.data(0) is None:
                    item = item.parentItem()
                self.scene().clearSelection()
                if item is not None and item.flags() & QtWidgets.QGraphicsItem.ItemIsSelectable:
                    item.setSelected(True)
                    self.record_clicked.emit()
            self._press_pos = self._drag_pos = None
            self._pressed_record = None
            self._dragging = False
            self.setCursor(QtCore.Qt.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class FrameRecordItem(QtWidgets.QGraphicsItem):
    """Saved observation geometry and selection; TreeView paints in pixels."""
    def __init__(self, key, label, color, font, *, unconnected=False):
        super().__init__()
        self.label, self.color, self.font = label, QtGui.QColor(color), QtGui.QFont(font)
        metrics = QtGui.QFontMetricsF(self.font)
        width = metrics.horizontalAdvance(label) + 16
        self.card_rect = QtCore.QRectF(-width / 2, -17, width, 34)
        self.unconnected = unconnected
        self.setData(0, key)
        self.setFlag(self.ItemIsSelectable)
        self.setFlag(self.ItemHasNoContents)
        self.setZValue(2)

    def boundingRect(self):
        return self.card_rect.adjusted(-2, -2, 2, 2)

    def shape(self):
        path = QtGui.QPainterPath()
        path.addRoundedRect(self.card_rect, 5, 5)
        return path

    def paint(self, painter, option, widget=None):
        # Painting and hit testing share TreeView's viewport layout. No state
        # is changed by paint, and tiny scene units cannot shrink click targets.
        pass


class LineageTreeWindow(QtWidgets.QDialog):
    def __init__(self, owner, *, embedded=False):
        super().__init__(owner, QtCore.Qt.Widget if embedded else QtCore.Qt.Window)
        self.owner = owner
        self._monitor_embedded = bool(embedded)
        if not embedded:
            self.setProperty('lineageReviewWindow', True)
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
        if embedded:
            self.monitor_button = QtWidgets.QPushButton("Monitor")
            self.monitor_button.setToolTip("Return to Algorithm Monitor")
            self.monitor_button.hide()
            toolbar.addWidget(self.monitor_button)
        self.show_labels = QtWidgets.QCheckBox("Labels")
        self.show_labels.setToolTip("Show node IDs and frame numbers where space permits. Zoom in for more detail.")
        self.show_labels.setAccessibleName("Show lineage labels")
        self.show_labels.setChecked(not embedded)
        toolbar.addWidget(self.show_labels)
        self.show_abnormal = QtWidgets.QCheckBox("Show ? branches")
        self.show_abnormal.setToolTip("Show tracks marked with an abnormal spheroid question mark")
        self.show_abnormal.setChecked(True)
        self.show_abnormal.toggled.connect(lambda: self._rebuild(store_owner=False))
        toolbar.addWidget(self.show_abnormal)
        for label, callback, icon in [('Refresh', self.rebuild, QtWidgets.QStyle.SP_BrowserReload),
                                      ('Fit tree', self.fit, QtWidgets.QStyle.SP_TitleBarMaxButton),
                                      ('100%', self.actual_size, QtWidgets.QStyle.SP_DesktopIcon)]:
            if embedded:
                button = QtWidgets.QToolButton()
                button.setIcon(self.style().standardIcon(icon))
                button.setFixedSize(30, 30)
                button.setToolTip(label)
                button.setAccessibleName(label)
            else:
                button = QtWidgets.QPushButton(label)
            button.clicked.connect(callback)
            toolbar.addWidget(button)
        layout.addLayout(toolbar)
        self.caption = QtWidgets.QLabel()
        self.caption.setWordWrap(True); self.caption.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(self.caption)
        self.scene = QtWidgets.QGraphicsScene(self)
        self.view = TreeView(self.scene)
        self.view.set_labels_visible(self.show_labels.isChecked())
        self.show_labels.toggled.connect(self.view.set_labels_visible)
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
        if not embedded:
            record_controls.addStretch(1)
        layout.addLayout(record_controls)
        self.integrity = QtWidgets.QComboBox()
        self.integrity.setMinimumWidth(360)
        self.integrity.activated.connect(self.select_integrity_issue)
        layout.addWidget(self.integrity)
        self.selected_key = None
        self._selection_token = None
        self._view_reset_timer = QtCore.QTimer(self)
        self._view_reset_timer.setSingleShot(True)
        self._view_reset_timer.timeout.connect(
            lambda: self.actual_size() if self.selected_record is not None else self.fit())
        # Coalesce picks within a display frame without a perceptible debounce.
        self._navigate_timer = QtCore.QTimer(self, singleShot=True, interval=12)
        self._navigate_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._navigating = self._click_pending = False
        self._navigate_timer.timeout.connect(self._dispatch_click)
        self.view.record_clicked.connect(self._queue_click)
        self.view.navigation_interrupted.connect(self._cancel_click)
        self.scene.selectionChanged.connect(self._selection_changed)
        self.rebuild()
        from ..ui.window_dock import WindowDock
        self._window_dock = None if embedded else WindowDock(self, "GT Lineage Tree", "point.3.connected.trianglepath.dotted")
        if embedded:
            layout.setContentsMargins(8, 8, 8, 8)
            title.setText("Lineage")
            title.setStyleSheet("font-size: 14px; font-weight: 600; background: transparent;")
            title.setMinimumWidth(0)
            for widget in (self.caption, self.status):
                widget.hide()
            self.integrity.setMinimumWidth(0)
            self.integrity.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            for button, label in zip(self.record_buttons, ("First", "Last", "Parent", "Next link")):
                button.setToolTip(button.text())
                button.setAccessibleName(button.text())
                button.setText(label)
                button.setMinimumWidth(0)
                button.setStyleSheet("QPushButton { min-width: 0; padding: 4px; }")
                button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
            self.setMinimumWidth(0)
            self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)

    def closeEvent(self, event):
        from ..runtime.runtime_diagnostics import record_event
        record_event('lineage_window_close', selected=str(self.selected_record), visible=self.isVisible())
        super().closeEvent(event)

    def hideEvent(self, event):
        self._cancel_click()
        super().hideEvent(event)

    def _cancel_click(self):
        self._click_pending = False
        self._navigate_timer.stop()

    def _queue_click(self):
        self._click_time = time.perf_counter()
        self._click_pending = True
        if not self._navigating:
            self._navigate_timer.start()

    def _dispatch_click(self):
        if not self._click_pending:
            return
        self._click_pending = False
        self._navigating = True
        started = time.perf_counter()
        queued = self._click_time
        selected = self.selected_record
        try:
            self.activate_selected()
        finally:
            self._navigating = False
            record_event('lineage_click_dispatch', record=str(selected),
                         queue_ms=(started - queued) * 1000,
                         callback_ms=(time.perf_counter() - started) * 1000)
            # Opening another viewer may pump Qt events before it returns.
            if self._click_pending:
                self._navigate_timer.start()

    def _selection_changed(self):
        self._cancel_click()
        if self._monitor_embedded or self.view._press_pos is not None:
            self.highlight_selection()
        else:
            self.activate_selected()

    def select_integrity_issue(self, index):
        key = self.integrity.itemData(index)
        if key in self.cards:
            self.scene.clearSelection()
            self.cards[key].setSelected(True)
            if self._monitor_embedded:
                self.activate_selected()
            self.view.centerOn(self.positions[key])

    def actual_size(self):
        self.view.resetTransform()
        if self.positions:
            key = self.selected_record if self.selected_record in self.positions else min(
                self.positions, key=lambda item: (item[1], item[2]))
            self.view.centerOn(self.positions[key])

    def fit(self):
        if not self.cards:
            return
        self.view.fitInView(self.scene.sceneRect(), QtCore.Qt.KeepAspectRatio)
        self.view.centerOn(self.scene.sceneRect().center())

    def _model_signature(self):
        """Tree metadata only: dragging geometry must not rebuild this scene."""
        from ..annotations.annotation_metadata import is_abnormal_spheroid
        grouped = self.owner._sequence_editable_cells_by_index
        return (id(self.owner._sequence_store), tuple(self.owner.volume_paths),
                tuple(self.owner._gallery_csv_sources),
                tuple((frame, tuple((c.name, c.source_node_id, c.source_parent_id,
                      c.manual_lineage_linked, tuple(getattr(c, 'lineage_color_rgb', None) or ()),
                      getattr(c, 'abnormal_observation_id', ''), getattr(c, 'abnormal_sources', ()),
                      is_abnormal_spheroid(c), tuple(getattr(c, 'cell_labels', ()) or ()),
                      getattr(c, 'object_category', ''), getattr(c, 'description', ''),
                      getattr(c, 'source_csv_row', -1), getattr(c, 'source_template_csv_row', -1))
                      for c in cells)) for frame, cells in sorted(grouped.items())))

    def _remember_selection(self, record):
        cell = self._record_cells.get(record)
        if cell is not None:
            self._selection_token = dict(frame=record[1], cell=cell,
                row=getattr(cell, 'source_csv_row', -1),
                node=str(cell.source_node_id), name=str(cell.name), linked=cell.manual_lineage_linked)

    def _resolve_selection(self, token):
        if token is None:
            return None
        candidates = [(key, cell) for key, cell in self._record_cells.items() if key[1] == token['frame']]
        # Objects survive most edits. Imported row provenance survives identity
        # changes and undo copies; never fall back to a shifted display index.
        matches = [key for key, cell in candidates if cell is token['cell']]
        if len(matches) == 1:
            return matches[0]
        if token['row'] >= 0:
            matches = [key for key, cell in candidates if getattr(cell, 'source_csv_row', -1) == token['row']]
            if len(matches) == 1:
                return matches[0]
        if token['node']:
            matches = [key for key, cell in candidates if str(cell.source_node_id) == token['node']]
        elif token['linked']:
            matches = [key for key, cell in candidates if cell.manual_lineage_linked and str(cell.name) == token['name']]
        else:
            matches = []
        return matches[0] if len(matches) == 1 else None

    def refresh_from_model(self):
        """Observe committed shared state without writing stale editor cells."""
        signature = self._model_signature()
        if signature == getattr(self, '_tree_signature', None):
            grouped = self.owner._sequence_editable_cells_by_index
            self._record_cells = {key: grouped[key[1]][key[2]] for key in self.cards}
            return False
        same_dataset = self.store is self.owner._sequence_store and self.paths == tuple(self.owner.volume_paths)
        self._rebuild(store_owner=False, preserve_view=same_dataset)
        return True

    def rebuild(self):
        self._rebuild()

    @timed_stage
    def _rebuild(self, *, store_owner=True, preserve_view=False):
        from .initial_state_tool import _frame_number_from_path
        from .lineage_frame_graph import build_frame_graph
        self._view_reset_timer.stop()
        self._cancel_click()
        token = self._selection_token if preserve_view else None
        if preserve_view:
            transform = QtGui.QTransform(self.view.transform())
            center = self.view.mapToScene(self.view.viewport().rect().center())
            visible_rect = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        if store_owner:
            self.owner._store_sequence_editable_cells()
        self.paths = tuple(self.owner.volume_paths)
        self.store = self.owner._sequence_store
        self.tracks, self.children, warnings = lineage_tracks(self.owner._sequence_editable_cells_by_index)
        numbers = {key: i for i, key in enumerate(self.tracks, 1)}
        frame_numbers = [_frame_number_from_path(path, i) for i, path in enumerate(self.paths)]
        self.frame_graph = build_frame_graph(self.tracks, self.children, frame_numbers)
        families = abnormal_families(self.frame_graph) if self.show_abnormal.isChecked() else []
        if not self.show_abnormal.isChecked():
            visible = {k: n for k, n in self.frame_graph['nodes'].items() if not n['abnormal']}
            self.frame_graph['nodes'] = visible
            for name in ('edges', 'gaps'):
                self.frame_graph[name] = [e for e in self.frame_graph[name]
                                          if e['source'] in visible and e['target'] in visible]
            self.tracks = {k: dict(t, records=records, abnormal_records=[])
                           for k, t in self.tracks.items()
                           if (records := [r for r in t['records'] if (k, *r) in visible])}
            self.children = {k: [c for c in kids if c in self.tracks]
                             for k, kids in self.children.items() if k in self.tracks}
        self.view.set_frame_records({})
        self.scene.blockSignals(True)
        self.scene.clear()
        self.selected_key = self.selected_record = None
        self._selection_token = token
        for button in self.record_buttons:
            button.setEnabled(False)
        parents = {child for kids in self.children.values() for child in kids}
        roots = [key for key in self.tracks if key not in parents]
        nodes = self.frame_graph['nodes']
        grouped = self.owner._sequence_editable_cells_by_index
        self._record_cells = {key: grouped[key[1]][key[2]] for key in nodes}
        first_frame = min((n['frame_number'] for n in nodes.values()), default=0)
        last_frame = max((n['frame_number'] for n in nodes.values()), default=0)
        self.frame_ranges = {key: (frame_numbers[t['records'][0][0]], frame_numbers[t['records'][-1][0]])
                             for key, t in self.tracks.items()}
        self.late_roots = {key for key in roots if self.frame_ranges[key][0] > first_frame}
        self.early_terminals = early_terminal_tracks(self.tracks, self.children,
            max((f for t in self.tracks.values() for f, _ in t['records']), default=0))
        self.integrity.clear()
        self.integrity.addItem(f'Check continuity: {len(self.early_terminals)} early endpoints', None)
        self.integrity.setVisible(bool(self.early_terminals))
        self.integrity.setStyleSheet('QComboBox {color: #ffcf70; padding: 6px;}')
        self.isolated_keys = {key for key in roots if not self.children.get(key)}
        self.display_labels = {key: f'{"?" if t["abnormal_records"] else "C"}{numbers[key]}'
                               for key, t in self.tracks.items()}
        self.record_labels = {key: f'{"?" if n["abnormal"] else "C"}{numbers[n["track_key"]]} · f{n["frame_number"]}'
                              for key, n in nodes.items()}
        font = QtGui.QFont(self.font()); font.setPixelSize(18)
        self.cards = {}
        self.component_colors = component_review_colors(self.tracks, roots, self.late_roots)
        self.component_roots = {}
        weights, angles, sectors, colors = {}, {}, {}, {}
        def weight(key):
            weights[key] = sum(weight(k) for k in self.children.get(key, [])) or 1
            return weights[key]
        for root in roots:
            weight(root)
        def place(key, lo, hi, color, root):
            angles[key], sectors[key], colors[key] = (lo + hi) / 2, (lo, hi), color
            self.component_roots[key] = root
            cursor = lo
            for child in self.children.get(key, []):
                end = cursor + (hi - lo) * weights[child] / weights[key]
                place(child, cursor, end, color, root)
                cursor = end
        cursor = -math.pi / 2
        total = sum(weights[r] for r in roots) or 1
        # Reserve a contiguous sector for the marked families. Each family gets
        # neighboring lanes wide enough for all of its simultaneous observations.
        lanes = []
        for records, color in families:
            by_frame = defaultdict(list)
            for record in records:
                by_frame[record[1]].append(record)
            lanes.append((by_frame, max(map(len, by_frame.values())), color))
        lane_count = sum(width for _, width, _ in lanes)
        normal_count = sum(not n['abnormal'] for n in nodes.values())
        abnormal_span = math.tau if not normal_count else min(math.pi, math.tau * lane_count / (total + lane_count))
        for root in roots:
            end = cursor + (math.tau - abnormal_span) * weights[root] / total
            color = self.component_colors[root]
            gap = min(.025, (end - cursor) / 8)
            place(root, cursor + gap, end - gap, color, root)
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
        record_colors = {key: colors[key[0]] for key in nodes}
        for by_frame, width, color in lanes:
            span = abnormal_span * width / lane_count
            for records in by_frame.values():
                ordered = sorted(records)
                for i, record in enumerate(ordered):
                    self.node_angles[record] = cursor + span * (i + .5) / len(ordered)
                    record_colors[record] = color
            cursor += span
        incoming = {edge['target'] for edge in self.frame_graph['edges']}
        for key, n in nodes.items():
            track = n['track_key']
            is_start = (n['frame_index'], n['row_index']) == self.tracks[track]['records'][0]
            early = track in self.early_terminals and not n['abnormal']
            label = ('! ' if early else '') + self.record_labels[key]
            unconnected = is_start and track in self.late_roots and key not in incoming
            card = FrameRecordItem(key, label, record_colors[key], font, unconnected=unconnected)
            first, last = self.frame_ranges[track]
            tip = f'{card.label}: {self.tracks[track]["name"]}\nThis record: frame {n["frame_number"]}. Track: {first}–{last}.'
            cell = self._record_cells[key]
            labels = getattr(cell, 'cell_labels', ()) or ()
            if labels:
                tip += '\nLabels: ' + ', '.join(map(str, labels))
            if getattr(cell, 'object_category', ''):
                tip += '\nCategory: ' + str(cell.object_category)
            if getattr(cell, 'description', ''):
                tip += '\nDescription: ' + str(cell.description)
            if n['abnormal']:
                tip += '\nAbnormal/Unknown spheroid annotation in this frame.'
            if n['ambiguous']:
                tip += '\nDuplicate identity in this frame; resolve before navigation.'
            if unconnected:
                tip += '\nEarlier ancestry is not connected in the loaded GT.'
            root = self.component_roots[track]
            if root in self.late_roots and not n['abnormal']:
                tip += f'\nUnconnected branch {self.display_labels[root]}: distinct review color, not a confirmed new family. CSV color unchanged.'
            if early:
                tip += f'\nREVIEW: no saved continuation after frame {last}; expected coverage ends at {last_frame}. Dashed extension is unverified, not recorded cells.'
                if (n['frame_index'], n['row_index']) == self.early_terminals[track]:
                    self.integrity.addItem(f'{self.display_labels[track]} ends f{last} - check f{last+1}–{last_frame}', key)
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
        for track, (frame, index) in self.early_terminals.items():
            key = (track, frame, index)
            start = self.positions[key]
            angle = self.node_angles[key]
            radius = self.frame_radii[last_frame]
            end = QtCore.QPointF(radius * math.cos(angle), radius * math.sin(angle))
            pen = QtGui.QPen(QtGui.QColor('#ffb347'), 2, QtCore.Qt.DashLine)
            pen.setCosmetic(True)
            marker = self.scene.addEllipse(-8, -8, 16, 16, QtGui.QPen(QtGui.QColor('#ffb347'), 2))
            marker.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
            marker.setPos(start)
            marker.setAcceptedMouseButtons(QtCore.Qt.NoButton)
            guide = self.scene.addLine(QtCore.QLineF(start, end), pen)
            guide.setZValue(-2)
            guide.setToolTip('Unverified continuation: inspect later TIFF frames and repair GT links. No records were generated.')
        self.label_rects = list(self.node_rects.values())
        frame_labels, rings = [], []
        for frame, radius in self.frame_radii.items():
            pen = QtGui.QPen(QtGui.QColor(145, 175, 195, 48 if frame % 10 == 0 else 23), .6)
            pen.setCosmetic(True)
            major = frame in (first_frame, last_frame) or frame % 10 == 0
            rings.append((radius, major, pen))
            if major:
                frame_labels.append((f'f{frame}', QtCore.QPointF(0, -radius)))
        self.relationship_items = []
        for edge in self.frame_graph['edges']:
            source, target = edge['source'], edge['target']
            start, end = self.positions[source], self.positions[target]
            path = QtGui.QPainterPath(start)
            if self.node_angles[source] == self.node_angles[target]:
                path.lineTo(end)
            else:
                start_angle, end_angle = self.node_angles[source], self.node_angles[target]
                radius = (math.hypot(start.x(), start.y()) + math.hypot(end.x(), end.y())) / 2
                path.lineTo(QtCore.QPointF(radius * math.cos(start_angle), radius * math.sin(start_angle)))
                path.arcTo(QtCore.QRectF(-radius, -radius, 2 * radius, 2 * radius),
                           -math.degrees(start_angle), -math.degrees(end_angle - start_angle))
                path.lineTo(end)
            pen = QtGui.QPen(QtGui.QColor(record_colors[source]), 1.1)
            pen.setCosmetic(True)
            if edge['kind'] == 'gap':
                if not nodes[source]['abnormal']:
                    pen.setColor(QtGui.QColor('#ffb769'))
                pen.setStyle(QtCore.Qt.DashLine)
            line = self.scene.addPath(path, pen); line.setZValue(-1)
            line.setData(1, edge['kind']); line.setData(2, (source, target))
            tip = f'{self.record_labels[source]} → {self.record_labels[target]}'
            if edge['kind'] == 'gap':
                tip += '\nMissing saved frames: ' + ', '.join(map(str, edge['missing_frames']))
            line.setToolTip(tip)
            self.relationship_items.append(line)
        for card in self.cards.values():
            self.scene.addItem(card)
        self.view.set_frame_records(self.cards, frame_labels, rings)
        outer = self.frame_radii.get(last_frame, 180) + diagonal
        self.scene.setSceneRect(-outer, -outer, 2 * outer, 2 * outer)
        self.scene.blockSignals(False)
        sources = ', '.join(p.name for p in self.owner._gallery_csv_sources)
        self.caption.setText(sources or "No imported GT CSV")
        issues = [*warnings, *self.frame_graph['issues']]
        self.status.setText(f"{len(issues)} lineage warnings" if issues else "")
        self.status.setToolTip("\n".join(issues))
        self._tree_signature = self._model_signature()
        if preserve_view:
            record = self._resolve_selection(token)
            if record is not None:
                blocker = QtCore.QSignalBlocker(self.scene)
                self.cards[record].setSelected(True)
                del blocker
                self.activate_selected(navigate=False, store_owner=False)
            # Keep the current viewport legal even if deleting a branch made
            # the tree smaller; otherwise QGraphicsView clamps the scrollbars.
            self.layout().activate()
            margin = 32 / max(abs(transform.m11()), .0001)
            self.scene.setSceneRect(self.scene.sceneRect().united(visible_rect.adjusted(-margin, -margin, margin, margin)))
            self.view.setTransform(transform)
            self.view.centerOn(center)
            offset = self.view.mapFromScene(center) - self.view.viewport().rect().center()
            self.view.horizontalScrollBar().setValue(self.view.horizontalScrollBar().value() + offset.x())
            self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().value() + offset.y())
            self.view.viewport().update()
        else:
            self._view_reset_timer.start(0)

    def focus_record(self, frame, index):
        matches = [record for record in self.cards if record[1:] == (frame, index)]
        if len(matches) != 1:
            return False
        record = matches[0]
        # Reverse navigation must not change the editor frame or review picks.
        blocker = QtCore.QSignalBlocker(self.scene)
        self.scene.clearSelection()
        self.cards[record].setSelected(True)
        del blocker
        self.activate_selected(navigate=False)
        self.actual_size()
        self.view.viewport().update()
        return True

    @QtCore.pyqtSlot()
    def highlight_selection(self):
        self.activate_selected(navigate=False, store_owner=False)

    def activate_selected(self, navigate=True, *, store_owner=True):
        items = self.scene.selectedItems()
        if not items:
            self.selected_key = self.selected_record = None
            self._selection_token = None
            for button in self.record_buttons:
                button.setEnabled(False)
            return
        if self.store is not self.owner._sequence_store or self.paths != tuple(self.owner.volume_paths):
            self.status.setText('The dataset changed. Refresh this tree before selecting a record.')
            return
        record = items[0].data(0)
        key, frame, _ = record
        self.selected_key, self.selected_record = key, record
        self._remember_selection(record)
        first, last = self.frame_ranges[key]
        self.first_button.setText(f'First {first}' if self._monitor_embedded else f'First frame · {first}')
        self.last_button.setText(f'Last {last}' if self._monitor_embedded else f'Last frame · {last}')
        self.first_button.setEnabled(True); self.last_button.setEnabled(True)
        self.parent_button.setEnabled(any(key in kids for kids in self.children.values()))
        self.event_button.setEnabled(bool(self.children.get(key)))
        if store_owner:
            self.owner._store_sequence_editable_cells()
        # Pointer feedback uses the tree's snapshot. For actual navigation
        # validate just this frame against live edits, including duplicate IDs.
        tracks = self.tracks
        if navigate:
            cells = self.owner._sequence_editable_cells_by_index.get(frame, ())
            tracks, _, _ = lineage_tracks({frame: cells})
        try:
            matches = [r for r in tracks.get(key, {}).get('records', []) if r[0] == frame]
            if len(matches) != 1 or self.frame_graph['nodes'][record]['ambiguous']:
                raise ValueError('This record was removed or has a duplicate identity. Refresh and resolve before navigating.')
            if navigate:
                self.owner.show_lineage_record(*matches[0])
            action = 'Showing this exact frame' if navigate else 'Selected'
            self.status.setText(f'{self.record_labels[record]}: {tracks[key]["name"]} · {action}. Complete track: {first}–{last}.')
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
        self._cancel_click()
        from .initial_state_tool import _frame_number_from_path
        if hasattr(self.owner, 'show_monitor_connection'):
            self.owner.show_monitor_connection(mother, successors)
            return
        review = getattr(self.owner, '_synced_review_window', None)
        reuse = (review is not None and not review._closed and review.pane_count == 2
                 and review.isVisible() and review._editor_matches())
        if not reuse:
            self.owner.open_synced_review(2)
            review = self.owner._synced_review_window
        if review is not None:
            review.show_lineage_event(mother, successors)
            if reuse:
                review.raise_()
                review.activateWindow()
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
        self._cancel_click()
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
            self.first_button.setText(f'First {first_frame}' if self._monitor_embedded else f'First frame · {first_frame}')
            self.last_button.setText(f'Last {last_frame}' if self._monitor_embedded else f'Last frame · {last_frame}')
            if sum(f == frame for f, _ in tracks[key]['records']) != 1:
                raise ValueError('Duplicate identity records exist in this frame; resolve them first.')
            self.owner.show_lineage_record(frame, index)
            self.status.setText(f'{self.display_labels[key]}: {tracks[key]["name"]} · Showing the {"last" if last else "first"} recorded frame.')
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))
