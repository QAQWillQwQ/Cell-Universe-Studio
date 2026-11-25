"""A click-through walkthrough of a real synchronized lineage edit."""
from PyQt5 import QtCore, QtGui, QtWidgets

from .native_glass import NativeGlassRegion


class LinkGuide(QtWidgets.QWidget):
    def __init__(self, review):
        super().__init__(review)
        self.review = review
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.caption = NativeGlassRegion(self, role="guide_caption")
        self.rings = [NativeGlassRegion(self, role="guide_ring") for _ in range(3)]
        self.timer = QtCore.QTimer(self, interval=110)
        self.timer.timeout.connect(self.refresh)
        self.completed = False
        self.message = ""
        self.targets = []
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
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        self.caption.hide()
        for ring in self.rings:
            ring.hide()
        super().hideEvent(event)

    def center_examples(self, pane):
        layer = pane.centers
        if layer is None or not layer.visible or not len(layer.data):
            return []
        viewer = pane.viewer_widget
        if not hasattr(viewer, "canvas") or pane.viewer.dims.ndisplay != 3:
            return []
        import numpy as np
        try:
            transform = viewer.layer_to_visual[layer].node.get_transform("visual", "canvas")
            mapped = np.asarray(transform.map(np.asarray(layer.data)[:, ::-1]))
        except (AttributeError, KeyError, RuntimeError, ValueError):
            return []
        canvas = viewer.canvas.native
        origin = canvas.mapTo(self.review, QtCore.QPoint())
        result = []
        for x, y, _, w in mapped:
            if abs(w) < 1e-8:
                continue
            x, y = x / w, y / w
            if not (20 < x < canvas.width()-20 and 48 < y < canvas.height()-24):
                continue
            point = QtCore.QPointF(origin) + QtCore.QPointF(x, y)
            rect = QtCore.QRectF(point.x()-17, point.y()-17, 34, 34)
            if all(not rect.intersects(other) for other in result):
                result.append(rect)
            if len(result) == 3:
                break
        return result

    def refresh(self):
        r = self.review
        self.setGeometry(r.rect())
        self.targets = []
        visible = [p for p in r.panes if p.isVisible() and p.frame_index is not None]
        picks = r.selected_objects()
        if self.completed:
            self.message = "Linked. View the connection in the lineage tree."
        elif not r._algorithm_action_allowed():
            self.message = "Pause for review to edit lineage links."
        elif not r._uses_annotations():
            self.message = "Import a lineage CSV to start linking cells."
        elif r.link_button.isEnabled():
            self.message = "Click Link or press L to connect the selected cells."
            target = r.link_button
            self.targets = [QtCore.QRectF(QtCore.QPointF(target.mapTo(r, QtCore.QPoint())),
                                          QtCore.QSizeF(target.size())).adjusted(-2,-2,2,2)]
        else:
            pane = next(iter(visible), None)
            if picks:
                index = r.sequence_indices.index(picks[0][0]) if picks[0][0] in r.sequence_indices else -1
                following = r.sequence_indices[index+1:index+2] if index >= 0 else []
                pane = next((p for p in visible if p.frame_index in following), None)
            if pane is None:
                self.message = "Show two consecutive frames to choose a pair."
            elif picks:
                self.message = "Click the corresponding cell center in the next frame."
            else:
                self.message = "Click a cell center in the earlier frame."
            if pane is not None:
                self.targets = self.center_examples(pane)
        self.setAccessibleName(self.message)
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        font = QtGui.QFont(self.font())
        font.setPixelSize(16)
        font.setBold(True)
        painter.setFont(font)
        width = min(self.width()-8, painter.fontMetrics().horizontalAdvance(self.message)+28)
        rect = QtCore.QRectF((self.width()-width)/2, self.height()-112, width, 50)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(20, 24, 39, 190))
        painter.drawRoundedRect(rect, 15, 15)
        key = (self.message, width, font.toString())
        if getattr(self, "_caption_key", None) != key:
            self._caption_key = key
            path = QtGui.QPainterPath()
            metrics = painter.fontMetrics()
            words = self.message.split()
            lines = [words.pop(0)] if words else []
            for word in words:
                joined = lines[-1] + " " + word
                if metrics.horizontalAdvance(joined) <= width-8:
                    lines[-1] = joined
                else:
                    lines.append(word)
            y = (rect.height()-len(lines)*metrics.height())/2 + metrics.ascent()
            for line in lines:
                path.addText((width-metrics.horizontalAdvance(line))/2, y, font, line)
                y += metrics.height()
            self._contours = [[[point.x(), point.y()] for point in polygon]
                              for polygon in path.toSubpathPolygons()]
        if not self.caption.update(rect, text=self.message, details={"contours": self._contours}):
            painter.setPen(QtCore.Qt.white)
            painter.drawText(rect, QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, self.message)
        for i, ring in enumerate(self.rings):
            if i >= len(self.targets):
                ring.hide()
            elif not ring.update(self.targets[i], details={"step": self.message}):
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.setPen(QtGui.QPen(QtGui.QColor("#c6fff9"), 3))
                painter.drawRoundedRect(self.targets[i].adjusted(2,2,-2,-2), 15, 15)
