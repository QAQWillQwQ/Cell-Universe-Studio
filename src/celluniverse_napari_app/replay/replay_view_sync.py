"""Settle embedded Vispy transforms after Qt layout and camera interactions."""
from qtpy import QtCore


class ReplayViewSync(QtCore.QObject):
    def __init__(self, viewer, widget, parent=None):
        super().__init__(parent)
        self.canvas = getattr(widget, "canvas", None)
        self._connections = []
        self._closed = False
        self._syncing = False
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._settle)
        if self.canvas is None:  # Model-only viewers have no projection to settle.
            return
        self.native = self.canvas.native
        self.native.installEventFilter(self)
        for name in ("zoom", "center", "angles", "perspective", "orientation"):
            emitter = getattr(viewer.camera.events, name, None)
            if emitter is not None:
                emitter.connect(self.schedule)
                self._connections.append(emitter)

    def eventFilter(self, watched, event):
        if event.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Show,
                            QtCore.QEvent.Wheel, QtCore.QEvent.NativeGesture):
            self.schedule()
        return False  # Keep native camera interaction and picking untouched.

    def schedule(self, *_):
        if not self._closed and not self._syncing and not self._timer.isActive():
            # Run after the current Qt event: a resize filter runs before Vispy
            # receives its new viewport. Coalesce a burst into one settled draw.
            self._timer.start(0)

    def _settle(self):
        if self._closed or self.canvas is None:
            return
        self._syncing = True
        try:
            # Refresh the shared projection, then each persistent visual's
            # data-to-world matrix. Do not reslice TIFFs or reset layer data.
            self.canvas.view.camera.view_changed()
            for visual in tuple(self.canvas.layer_to_visual.values()):
                visual._on_matrix_change()
                visual.node.update()
            self.canvas._scene_canvas.update()
        finally:
            self._syncing = False

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        for emitter in self._connections:
            emitter.disconnect(self.schedule)
        self._connections.clear()
        if self.canvas is not None:
            self.native.removeEventFilter(self)
