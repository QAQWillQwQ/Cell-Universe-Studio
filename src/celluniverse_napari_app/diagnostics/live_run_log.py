"""Embedded and full screen views of one bounded live transcript."""
from collections import deque

from PyQt5 import QtCore, QtGui, QtWidgets

from ..ui.viewer_controls import CollapsibleSection, PanelHeightResizeHandle


class LiveRunLog(CollapsibleSection):
    height_changed = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__('Live run log', parent)
        self.fullscreen = QtWidgets.QPushButton('Full screen', self.header)
        self.fullscreen.setAccessibleName('Read live run log in full screen')
        self.header.layout().insertWidget(1, self.fullscreen)
        self.fullscreen.clicked.connect(self.open_fullscreen)
        self.editor = QtWidgets.QPlainTextEdit(self.body)
        self.editor.setReadOnly(True)
        self.editor.setAccessibleName('Live algorithm log')
        self.editor.setPlaceholderText('Run output will appear here.')
        self.editor.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.editor.setMaximumBlockCount(1000)
        self.editor.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(6, 3, 6, 6)
        self.body_layout.setSpacing(0)
        self.body_layout.addWidget(self.editor)
        self.resize_handle = PanelHeightResizeHandle(self.editor, self.body)
        self.resize_handle.setAccessibleName('Resize live run log')
        self.resize_handle.setToolTip('Drag to resize the live run log')
        self.body_layout.addWidget(self.resize_handle)
        self.resize_handle.heightRequested.connect(self._resize_editor)
        self._user_height = None
        self._apply_height()
        self.dialog = None
        self._pending = deque()
        self._length = 0
        self._skipped = False
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._flush)

    def _apply_height(self):
        line = self.editor.fontMetrics().lineSpacing()
        # Include document margins, styled editor padding and the horizontal
        # scrollbar that appears as soon as a long worker record is displayed.
        chrome = (int(2 * self.editor.document().documentMargin()) +
                  2 * self.editor.frameWidth() + self.editor.horizontalScrollBar().sizeHint().height() + 12)
        height = max(chrome + line, self._user_height or (chrome + 5 * line))
        margins = self.body_layout.contentsMargins()
        self.body.setFixedHeight(height + self.resize_handle.height() + margins.top() + margins.bottom())
        self.updateGeometry()
        self.height_changed.emit()

    def _resize_editor(self, height):
        self._user_height = height
        self._apply_height()

    def showEvent(self, event):
        super().showEvent(event)
        self._apply_height()

    def append(self, message):
        if not message:
            return
        budget = 128 * 1024
        if len(message) > budget:
            message = message[-budget:]
            self._skipped = True
        self._pending.append(message)
        self._length += len(message) + 1
        while self._length > budget + 1 and len(self._pending) > 1:
            self._length -= len(self._pending.popleft()) + 1
            self._skipped = True
        if not self._timer.isActive():
            self._timer.start()

    def _flush(self):
        # Wrap pathological single-line JSON into bounded document blocks.
        # Short, normal lines remain selectable and copyable as written.
        lines = ['[Earlier output exceeded the display buffer]'] if self._skipped else []
        # Bound layout work per event-loop turn, even when a child emits a
        # burst of long JSON records. The on-disk logs retain every byte.
        remaining = 16 * 1024
        while self._pending and remaining > 0:
            text = self._pending.popleft()
            split = len(text) > remaining
            if split:
                cut = text.rfind('\n', 0, remaining)
                if cut <= 0:
                    if remaining < 16 * 1024:
                        self._pending.appendleft(text)
                        break
                    cut = remaining
                rest = text[cut:]
                if rest.startswith('\n'):
                    rest = rest[1:]
                self._pending.appendleft(rest)
                self._length -= len(text) - len(rest)
                text = text[:cut]
            else:
                self._length -= len(text) + 1
            remaining = 0 if split else remaining - len(text) - 1
            for line in text.splitlines():
                lines.extend(line[i:i + 4096] for i in range(0, max(1, len(line)), 4096))
        self._skipped = False
        if self._pending:
            self._timer.start()
        else:
            self._length = 0
        if lines:
            self.editor.appendPlainText('\n'.join(lines[-self.editor.maximumBlockCount():]))

    def open_fullscreen(self):
        if self.dialog is not None:
            self.dialog.raise_()
            self.dialog.activateWindow()
            return
        dialog = QtWidgets.QDialog(self, QtCore.Qt.Window)
        dialog.setWindowTitle('Live algorithm log')
        dialog.setModal(False)
        self.dialog = dialog
        layout = QtWidgets.QVBoxLayout(dialog)
        leave = QtWidgets.QPushButton('Exit full screen', dialog)
        leave.clicked.connect(dialog.accept)
        layout.addWidget(leave, 0, QtCore.Qt.AlignRight)
        # Move the actual editor so new output, selection and transcript stay
        # synchronized. Closing or pressing Escape returns it to the panel.
        layout.addWidget(self.editor, 1)
        dialog.finished.connect(self._restore)
        dialog.showFullScreen()
        self.editor.setFocus()

    def _restore(self, _result):
        dialog, self.dialog = self.dialog, None
        self.body_layout.insertWidget(0, self.editor)
        self.editor.show()
        self.fullscreen.setFocus()
        dialog.deleteLater()
