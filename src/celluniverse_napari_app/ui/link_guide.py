"""A click-through walkthrough of a real synchronized lineage edit."""
from PyQt5 import QtCore, QtGui, QtWidgets

from ..tracking.manual_lineage import explicitly_abnormal
from .native_glass import NativeGlassRegion


class LinkGuide(QtWidgets.QWidget):
    def __init__(self, review):
        super().__init__(review)
        self.review = review
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setAttribute(QtCore.Qt.WA_NoSystemBackground)
        self.caption = NativeGlassRegion(self, role="guide_caption")
        self.rings = [NativeGlassRegion(self, role="guide_ring") for _ in range(3)]
        # Poll the 3D projections. The native material animates independently.
        self.timer = QtCore.QTimer(self, interval=110)
        self.timer.timeout.connect(self.refresh)
        self.settle_timer = QtCore.QTimer(self, interval=160, singleShot=True)
        self.settle_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.settle_timer.timeout.connect(self.refresh)
        self._camera_emitters = []
        self._canvases = []
        self._dragging_canvas = None
        self.completed = False
        self.message = ""
        self.targets = []
        self._caption_key = None
        self._caption_rect = QtCore.QRectF()
        self.hide()

    def toggle(self):
        if not self.isHidden():
            self.hide()
            return
        self.completed = False
        self.setGeometry(self.review.rect())
        self.show()
        self.raise_()
        self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        from ..editor.synced_review import CAMERA_FIELDS

        for pane in self.review.panes:
            viewer = pane.viewer_widget
            canvas = getattr(getattr(viewer, "canvas", None), "native", viewer)
            canvas.installEventFilter(self)
            self._canvases.append(canvas)
            for field in CAMERA_FIELDS:
                emitter = getattr(pane.viewer.camera.events, field, None)
                if emitter is not None:
                    emitter.connect(self._camera_moved)
                    self._camera_emitters.append(emitter)
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        self.settle_timer.stop()
        for emitter in self._camera_emitters:
            emitter.disconnect(self._camera_moved)
        self._camera_emitters.clear()
        for canvas in self._canvases:
            canvas.removeEventFilter(self)
        self._canvases.clear()
        self._dragging_canvas = None
        self.caption.hide()
        for ring in self.rings:
            ring.hide()
        self._caption_key = None
        self.targets = []
        super().hideEvent(event)

    def _camera_moved(self, event=None):
        # The native strokes have their own clocks. Hiding their hosts stops
        # them immediately, even before napari publishes the new camera pose.
        for ring, rect in zip(self.rings, self.targets):
            ring.hide()
            self.update(rect.toAlignedRect())
        self.targets = []
        self.settle_timer.start()

    def eventFilter(self, canvas, event):
        kind = event.type()
        if kind == QtCore.QEvent.MouseMove:
            if event.buttons():
                self._dragging_canvas = canvas
                self._camera_moved()
            elif self._dragging_canvas is not None:
                # A release can be delivered outside this window, e.g. after
                # switching apps mid-drag. Hovering either canvas ends it.
                self._dragging_canvas = None
                self._camera_moved()
        elif self._dragging_canvas is canvas and kind in (
                QtCore.QEvent.MouseButtonRelease, QtCore.QEvent.UngrabMouse,
                QtCore.QEvent.WindowDeactivate, QtCore.QEvent.Hide,
                QtCore.QEvent.TouchEnd, QtCore.QEvent.TouchCancel):
            self._dragging_canvas = None
            self._camera_moved()
        elif kind in (QtCore.QEvent.Wheel, QtCore.QEvent.NativeGesture, QtCore.QEvent.TouchUpdate):
            self._camera_moved()
        return False

    def center_examples(self, pane):
        import numpy as np
        viewer = pane.viewer_widget
        if not hasattr(viewer, "canvas") or pane.viewer.dims.ndisplay != 3:
            return []
        canvas = viewer.canvas.native
        origin = canvas.mapTo(self.review, QtCore.QPoint())
        editor = getattr(pane, "editor", None)
        centers = pane.centers
        layers = []
        if centers is not None and centers.visible:
            indices = getattr(editor, "_center_layer_cell_indices", range(len(centers.data)))
            layers.append((centers, centers.data, indices))
        # The full editor draws its focused center separately from the other centers.
        control_name = "selected 3D center and XYZ handles"
        if editor is not None and control_name in pane.viewer.layers:
            controls = pane.viewer.layers[control_name]
            if controls.visible and len(controls.data):
                layers.append((controls, controls.data[:1], [editor.selected_index]))

        picks = self.review.selected_objects()
        selected = [self.review.review_cells[f][i] for f, i in picks
                    if 0 <= i < len(self.review.review_cells.get(f, []))]
        # The earlier frame decides the link type, even for target-first picks.
        required_label = None
        if selected:
            order = self.review.sequence_indices
            if order.index(picks[0][0]) < order.index(pane.frame_index):
                if not all(map(explicitly_abnormal, selected)):
                    required_label = False
            elif any(map(explicitly_abnormal, selected)):
                required_label = True
        result = []
        viewport = QtCore.QRectF(canvas.rect()).translated(QtCore.QPointF(origin))
        chrome = (self.review.toolbar_widget, self.review.navigation_widget)
        for layer, points, indices in layers:
            if not len(points):
                continue
            try:
                transform = viewer.layer_to_visual[layer].node.get_transform("visual", "canvas")
                mapped = np.asarray(transform.map(np.asarray(points)[:, ::-1]))
            except (AttributeError, KeyError, RuntimeError, ValueError):
                continue
            for (x, y, _, w), index in zip(mapped, indices):
                if index is None or not 0 <= index < len(pane.cells) or w <= 1e-8:
                    continue
                if required_label is not None and explicitly_abnormal(pane.cells[index]) != required_label:
                    continue
                x, y = x / w, y / w
                if not (0 <= x < canvas.width() and 0 <= y < canvas.height()):
                    continue
                rect = QtCore.QRectF(x + origin.x() - 28, y + origin.y() - 28, 56, 56)
                if not viewport.contains(rect) or any(rect.intersects(QtCore.QRectF(widget.geometry()))
                                                      for widget in chrome if widget.isVisible()):
                    continue
                if all(not rect.intersects(other) for other in result):
                    result.append(rect)
                if len(result) == len(self.rings):
                    return result
        return result

    def _current_step(self):
        r = self.review
        if self.completed:
            return "Linked. View the connection in the lineage tree.", []
        if not r._algorithm_action_allowed():
            return "Pause for review to edit lineage links.", []
        if not r._uses_annotations():
            return "Import a lineage CSV to start linking cells.", []
        if r.link_button.isEnabled():
            target = r.link_button
            rect = QtCore.QRectF(QtCore.QPointF(target.mapTo(r, QtCore.QPoint())),
                                 QtCore.QSizeF(target.size()))
            return "Click Link or press L.", [rect.adjusted(-3, -3, 3, 3)]

        visible = {pane.frame_index: pane for pane in r.panes if pane.isVisible()}
        pairs = [(a, b) for a, b in zip(r.sequence_indices, r.sequence_indices[1:])
                 if a in visible and b in visible]
        if not pairs:
            return "Show two consecutive frames to choose a pair.", []
        picks = r.selected_objects()
        frames = {frame for frame, _ in picks}
        if not picks:
            return "Click a cell center in the earlier frame.", self.center_examples(visible[pairs[0][0]])
        if len(frames) == 1:
            frame = picks[0][0]
            # Two provisional daughters need a source in the preceding pane.
            prefer_previous = len(picks) > 1 and any(
                not explicitly_abnormal(r.review_cells[f][i]) for f, i in picks
                if 0 <= i < len(r.review_cells.get(f, [])))
            for a, b in pairs:
                if a == frame and not prefer_previous:
                    return "Click its match in the next frame.", self.center_examples(visible[b])
            for a, b in pairs:
                if b == frame:
                    return "Click its match in the earlier frame.", self.center_examples(visible[a])
        return "Clear the selection and choose a matching pair.", []

    def _layout_caption(self):
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.GeneralFont)
        font.setWeight(max(QtGui.QFont.DemiBold, font.weight()))
        font.setPixelSize(max(24, round(QtGui.QFontMetricsF(font).height())))
        metrics = QtGui.QFontMetricsF(font)
        max_width = max(1, self.width() - 28)
        lines = []
        for word in self.message.split():
            if lines and metrics.horizontalAdvance(lines[-1] + " " + word) <= max_width:
                lines[-1] += " " + word
            else:
                lines.append(word)
        path = QtGui.QPainterPath()
        for row, line in enumerate(lines):
            glyphs = QtGui.QPainterPath()
            glyphs.addText(0, row * metrics.lineSpacing(), font, line)
            glyphs.translate(-glyphs.boundingRect().center().x(), 0)
            path.addPath(glyphs)
        bounds = path.boundingRect().adjusted(-4, -4, 4, 4)
        path.translate(-bounds.left(), -bounds.top())
        self._caption_path = path
        self._contours = [[[point.x(), point.y()] for point in polygon]
                          for polygon in path.toSubpathPolygons()]

        nav = self.review.navigation_widget
        bottom = nav.geometry().top() if nav.isVisible() else self.height()
        return QtCore.QRectF((self.width() - bounds.width()) / 2,
                             max(0, bottom - 14 - bounds.height()), bounds.width(), bounds.height())

    def refresh(self):
        if self.isHidden() or self._dragging_canvas is not None or self.settle_timer.isActive():
            return
        self.setGeometry(self.review.rect())
        self.message, targets = self._current_step()
        nav = self.review.navigation_widget
        key = (self.message, self.size(), nav.isVisible(), nav.geometry().top())
        step_changed = not self._caption_key or self._caption_key[0] != self.message
        # Send outlines only on layout or step changes. Moving cell centers
        # update their own small views without restarting the drawing cycle.
        if key != self._caption_key:
            self._caption_key = key
            self.setAccessibleName(self.message)
            previous = self._caption_rect
            self._caption_rect = self._layout_caption()
            self.caption.update(self._caption_rect, text=self.message, details={"contours": self._contours})
            self.update(previous.united(self._caption_rect).toAlignedRect())
        for i, ring in enumerate(self.rings):
            previous = self.targets[i] if i < len(self.targets) else QtCore.QRectF()
            rect = targets[i] if i < len(targets) else QtCore.QRectF()
            if rect == previous and not step_changed:
                continue
            if rect.isEmpty():
                ring.hide()
            else:
                ring.update(rect, details={"step": self.message})
            self.update(previous.united(rect).toAlignedRect())
        self.targets = targets

    def paintEvent(self, event):
        # Native regions own the entire drawing, including the space between
        # the letters. Minimal mode still needs legible, unboxed instructions.
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        if not self.caption.active and self._caption_key:
            glyphs = self._caption_path.translated(self._caption_rect.topLeft())
            painter.strokePath(glyphs, QtGui.QPen(QtGui.QColor(14, 18, 26), 3,
                                                  QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
            painter.fillPath(glyphs, QtCore.Qt.white)
        for ring, rect in zip(self.rings, self.targets):
            if not ring.active:
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.setPen(QtGui.QPen(QtCore.Qt.white, 3))
                radius = rect.height() / 2 - 2
                painter.drawRoundedRect(rect.adjusted(2, 2, -2, -2), radius, radius)
