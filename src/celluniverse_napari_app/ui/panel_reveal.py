"""Reveal a fixed-size overlay without resizing its controls or the 3D canvas."""

from PyQt5 import QtCore, QtGui, QtWidgets


class PanelReveal(QtCore.QObject):
    settled = QtCore.pyqtSignal(bool)

    def __init__(self, panel: QtWidgets.QWidget, *, horizontal: bool):
        super().__init__(panel)
        self.panel = panel
        self.horizontal = horizontal
        self.target_visible = not panel.isHidden()
        self.progress = float(self.target_visible)
        self.animation = QtCore.QVariantAnimation(self)
        self.animation.valueChanged.connect(self._clip)
        self.animation.finished.connect(self.finish)

    @property
    def running(self):
        return self.animation.state() == QtCore.QAbstractAnimation.Running

    def set_visible(self, visible, animate=True):
        visible = bool(visible)
        if self.running and visible == self.target_visible and animate:
            return
        start = self.progress if self.running else float(not self.panel.isHidden())
        self.animation.stop()
        self.target_visible = visible
        if not animate or not self.panel.parentWidget().isVisible() or start == float(visible):
            self.finish()
            return
        self.panel.setProperty("studioPanelRevealActive", True)
        self._clip(start)
        self.panel.show()
        self.animation.setEasingCurve(QtCore.QEasingCurve.OutCubic if visible
                                      else QtCore.QEasingCurve.InOutCubic)
        self.animation.setDuration(max(50, round((220 if visible else 175) * abs(float(visible) - start))))
        self.animation.setStartValue(start)
        self.animation.setEndValue(float(visible))
        self.animation.start()

    def _clip(self, progress):
        self.progress = float(progress)
        width, height = self.panel.width(), self.panel.height()
        if self.horizontal:
            width = max(1, round(width * self.progress))
        else:
            height = max(1, round(height * self.progress))
        # A rounded leading edge unfolds from the control's side of the panel.
        radius = min(14, width / 2, height / 2)
        outline = QtGui.QPainterPath()
        outline.addRoundedRect(0, 0, width, height, radius, radius)
        region = QtGui.QRegion(outline.toFillPolygon().toPolygon())
        # Qt interprets an empty mask as completely visible.
        self.panel.setMask(region if not region.isEmpty() else QtGui.QRegion(0, 0, 1, 1))

    def finish(self):
        self.animation.stop()
        self.progress = float(self.target_visible)
        self.panel.setVisible(self.target_visible)
        self.panel.clearMask()
        if self.panel.property("studioPanelRevealActive"):
            self.panel.setProperty("studioPanelRevealActive", False)
        self.settled.emit(self.target_visible)
