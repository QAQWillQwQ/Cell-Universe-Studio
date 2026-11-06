"""An exact dataset frame number entry, independent of slider indices."""
from PyQt5 import QtCore, QtGui, QtWidgets


class FrameNumberInput(QtWidgets.QLineEdit):
    frameIndexRequested = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._frames = ()
        self._current_index = 0
        self._select_on_mouse_press = False
        self.setObjectName("FrameNumberInput")
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setFixedSize(54, 28)
        self.setMaxLength(10)
        self.setValidator(QtGui.QIntValidator(0, 2147483647, self))
        self.setAccessibleName("Go to frame number")
        self.setToolTip("Enter a frame number and press Return to jump to that frame.")
        self.setStyleSheet(
            "QLineEdit { background: rgba(100, 120, 140, 28); "
            "border: 1px solid rgba(130, 160, 180, 90); border-radius: 9px; padding: 2px; }"
            "QLineEdit:focus { border: 1px solid #36bdb8; }"
        )
        self.returnPressed.connect(self._submit)
        self.editingFinished.connect(self._restore_current)

    def set_frames(self, numbers, current_index=0):
        self._frames = tuple(int(number) for number in numbers)
        self.setEnabled(bool(self._frames))
        self.set_current_index(current_index)

    def set_current_index(self, index):
        self._current_index = max(0, min(int(index), len(self._frames) - 1))
        # A background frame load must not erase the number being typed.
        if not self.hasFocus():
            self._restore_current()

    def _restore_current(self):
        self.setText(str(self._frames[self._current_index]) if self._frames else "")

    def _submit(self):
        try:
            number = int(self.text())
            index = self._frames.index(number)
        except (ValueError, TypeError):
            message = "This frame is not in the loaded TIFF sequence. Enter an available frame number."
            QtWidgets.QToolTip.showText(self.mapToGlobal(self.rect().topLeft()), message, self)
            self.selectAll()
            return
        self._current_index = index
        self.frameIndexRequested.emit(index)
        self.clearFocus()

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self._select_on_mouse_press = event.reason() == QtCore.Qt.MouseFocusReason
        self.selectAll()

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        if self._select_on_mouse_press:
            self._select_on_mouse_press = False
            self.selectAll()

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape:
            self._restore_current()
            self.clearFocus()
            event.accept()
            return
        super().keyPressEvent(event)
