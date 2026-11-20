"""Run controls and a compact recorded lineage view for the assisted monitor.

This module only presents engine state. It never chooses algorithm outputs or
accepts a frame implicitly when the user saves a draft.
"""
from __future__ import annotations

from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets

from ..runtime.file_dialog_history import choose_directory, choose_open_file
from ..tracking.cell_identity import node_id, parent_id


class AssistedRunPanel(QtWidgets.QWidget):
    start_requested = QtCore.pyqtSignal(dict)
    pause_requested = QtCore.pyqtSignal()
    resume_requested = QtCore.pyqtSignal(str)
    attach_requested = QtCore.pyqtSignal(str)
    edit_requested = QtCore.pyqtSignal()
    issue_selected = QtCore.pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.request = None
        self._state = 'idle'
        self._last_status = {}
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 10, 8, 8)
        self.setup = QtWidgets.QGroupBox('Run a dataset')
        form = QtWidgets.QFormLayout(self.setup)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem('Human assisted - pause for review', 'assisted')
        self.mode.addItem('Automatic - record warnings and continue', 'automatic')
        form.addRow('Mode', self.mode)
        self.engine_yaml = self.path_field(form, 'Algorithm YAML', 'YAML files (*.yaml *.yml);;All files (*)')
        self.input_dir = self.path_field(form, 'TIFF folder', folder=True)
        self.output_root = self.path_field(form, 'Session folder', folder=True)
        self.dataset = QtWidgets.QLineEdit()
        self.dataset.setPlaceholderText('e.g. Pos3')
        form.addRow('Dataset', self.dataset)
        self.start_frame = QtWidgets.QSpinBox(); self.start_frame.setRange(1, 999999)
        self.end_frame = QtWidgets.QSpinBox(); self.end_frame.setRange(1, 999999); self.end_frame.setValue(80)
        row = QtWidgets.QWidget(); row_layout = QtWidgets.QHBoxLayout(row); row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(self.start_frame); row_layout.addWidget(QtWidgets.QLabel('to')); row_layout.addWidget(self.end_frame)
        form.addRow('Frames', row)
        self.reviewed_csv = self.path_field(form, 'Reviewed start CSV', 'CSV files (*.csv);;All files (*)')
        self.reviewed_csv.setPlaceholderText('Optional; only frames through the start frame')
        self.delivery_csv = self.path_field(form, 'Final CSV', 'CSV files (*.csv);;All files (*)', save=True)
        self.delivery_csv.setPlaceholderText('Optional; default is in the session folder')
        explanation = QtWidgets.QLabel('A reviewed CSV supplies the starting frame. Later frames are predicted from TIFF. Review pauses happen before the next frame starts.')
        explanation.setWordWrap(True); explanation.setObjectName('MutedLabel'); form.addRow(explanation)
        layout.addWidget(self.setup)
        row = QtWidgets.QHBoxLayout()
        self.start_button = QtWidgets.QPushButton('Start algorithm')
        self.pause_button = QtWidgets.QPushButton('Pause after frame'); self.pause_button.setEnabled(False)
        row.addWidget(self.start_button); row.addWidget(self.pause_button); layout.addLayout(row)
        self.attach_button = QtWidgets.QPushButton('Open saved session…'); layout.addWidget(self.attach_button)
        self.start_button.clicked.connect(self._start)
        self.pause_button.clicked.connect(self.pause_requested)
        self.attach_button.clicked.connect(self._attach)
        self.state_label = QtWidgets.QLabel('Ready to start'); self.state_label.setWordWrap(True)
        self.state_label.setStyleSheet('font-weight: 600; padding: 6px;')
        layout.addWidget(self.state_label)
        self.progress = QtWidgets.QProgressBar(); self.progress.setRange(0, 1); self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.stage_label = QtWidgets.QLabel('No algorithm is running.'); self.stage_label.setWordWrap(True)
        self.stage_label.setTextFormat(QtCore.Qt.PlainText); layout.addWidget(self.stage_label)
        self.session_label = QtWidgets.QLabel(); self.session_label.setWordWrap(True)
        self.session_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.session_label.setObjectName('MutedLabel'); layout.addWidget(self.session_label)
        self.review_group = QtWidgets.QGroupBox('Review before continuing')
        review_layout = QtWidgets.QVBoxLayout(self.review_group)
        self.review_notice = QtWidgets.QLabel('Red outlines mark the objects requiring inspection. Review geometry and lineage together; saving alone does not resume the algorithm.')
        self.review_notice.setWordWrap(True); review_layout.addWidget(self.review_notice)
        self.issues = QtWidgets.QListWidget(); self.issues.setWordWrap(True); self.issues.setMinimumHeight(100); self.issues.setMaximumHeight(220)
        self.issues.currentItemChanged.connect(self._select_issue); review_layout.addWidget(self.issues)
        self.edit_button = QtWidgets.QPushButton('Inspect && correct in 3D editor')
        self.edit_button.clicked.connect(self.edit_requested); review_layout.addWidget(self.edit_button)
        correction_form = QtWidgets.QFormLayout()
        self.correction_csv = self.path_field(correction_form, 'Corrected CSV', 'CSV files (*.csv);;All files (*)')
        correction_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        review_layout.addLayout(correction_form)
        self.resume_button = QtWidgets.QPushButton('Confirm correction && resume')
        self.resume_button.clicked.connect(self._resume); review_layout.addWidget(self.resume_button)
        self.review_group.setVisible(False); layout.addWidget(self.review_group)
        layout.addStretch(1)

    def path_field(self, form, title, file_filter='', *, folder=False, save=False):
        widget = QtWidgets.QWidget(); row = QtWidgets.QHBoxLayout(widget); row.setContentsMargins(0, 0, 0, 0)
        line = QtWidgets.QLineEdit(); line.setMinimumWidth(80)
        button = QtWidgets.QPushButton('…'); button.setFixedWidth(36); button.setToolTip('Choose ' + title)
        def select():
            if folder:
                selected = choose_directory(self, title, 'assisted_monitor_folder', line.text())
            elif save:
                selected, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, line.text(), file_filter)
            else:
                selected = choose_open_file(self, title, 'assisted_monitor_file', line.text(), file_filter)
            if selected:
                line.setText(str(selected))
        button.clicked.connect(select); row.addWidget(line, 1); row.addWidget(button); form.addRow(title, widget)
        return line

    def _start(self):
        if self.end_frame.value() < self.start_frame.value():
            QtWidgets.QMessageBox.warning(self, 'Invalid frame range', 'The last frame must be at least the starting frame.')
            return
        config = {'mode': self.mode.currentData(), 'start': self.start_frame.value(), 'end': self.end_frame.value()}
        for key in ('engine_yaml', 'input_dir', 'output_root', 'dataset', 'reviewed_csv', 'delivery_csv'):
            value = getattr(self, key).text().strip()
            if value:
                config[key] = value
        self.start_requested.emit(config)

    def _attach(self):
        directory = choose_directory(self, 'Open an existing assisted session', 'assisted_monitor_folder', self.output_root.text())
        if directory:
            self.attach_requested.emit(str(directory))

    def _resume(self):
        if self._state in {'paused', 'ready', 'prepared'} and not self.request:
            self.resume_requested.emit('')
            return
        path = self.correction_csv.text().strip()
        if not path or not Path(path).is_file():
            QtWidgets.QMessageBox.warning(self, 'Correction is not saved', 'Save a corrected CSV in the review editor, or choose the saved CSV before confirming.')
            return
        self.resume_requested.emit(path)

    def _select_issue(self, current, previous):
        if current is not None:
            self.issue_selected.emit(current.data(QtCore.Qt.UserRole) or {})

    def set_request(self, request):
        self.request = dict(request)
        self.correction_csv.clear()
        self.issues.clear()
        for issue in request.get('issues', []):
            ids = ', '.join(str(x) for x in issue.get('cell_ids', []))
            message = str(issue.get('message') or issue.get('reason') or 'Inspect this object')
            previous_ids = ', '.join(str(x) for x in issue.get('previous_cell_ids', []))
            item = QtWidgets.QListWidgetItem(message + ('\nObjects: ' + ids if ids else '') + ('\nPrevious identities: ' + previous_ids if previous_ids else ''))
            item.setData(QtCore.Qt.UserRole, dict(issue)); self.issues.addItem(item)
        self.set_status(dict(self._last_status, status='needs_review', frame=request.get('frame'), session_dir=request.get('session_dir')))
        self.review_notice.setText(f"Frame {request.get('frame', '?')} is paused. Red outlines mark suspect objects. Correct geometry and lineage, save, then explicitly confirm to continue.")
        if self.issues.count(): self.issues.setCurrentRow(0)

    def set_correction(self, path):
        self.correction_csv.setText(str(path))
        self.stage_label.setText('Correction saved. Confirm correction & resume when your inspection is complete.')

    def set_status(self, state):
        incoming = dict(state)
        phase = str(incoming.get('state') or incoming.get('status') or self._state)
        phase = {'completed': 'complete', 'error': 'failed'}.get(phase, phase)
        incoming.pop('state', None)
        incoming['status'] = phase
        self._last_status.pop('state', None)
        if phase != 'failed':
            self._last_status.pop('error', None)
            self._last_status.pop('reason', None)
        self._last_status.update(incoming)
        state = self._last_status
        status = phase
        self._state = status
        busy = status in {'running', 'preparing', 'starting', 'approving', 'pause_requested', 'waiting'}
        self.start_button.setEnabled(not busy and status not in {'needs_review', 'paused', 'ready', 'prepared'})
        self.setup.setEnabled(not busy and status != 'needs_review')
        self.setup.setVisible(status not in {'running', 'preparing', 'starting', 'approving', 'pause_requested', 'waiting', 'needs_review', 'paused', 'ready', 'prepared'})
        self.attach_button.setEnabled(not busy)
        self.pause_button.setEnabled(status in {'running', 'waiting'})
        self.review_group.setVisible(status in {'needs_review', 'paused', 'ready', 'prepared'})
        if status not in {'needs_review', 'paused'}:
            self.request = None
        self.edit_button.setEnabled(status == 'needs_review' and self.request is not None)
        if status in {'paused', 'ready', 'prepared'} and not self.request:
            self.review_notice.setText('The saved frame is ready. Resume to calculate the next frame; no correction is currently pending.')
        self.resume_button.setEnabled(status in {'needs_review', 'paused', 'ready', 'prepared'})
        self.resume_button.setText('Resume algorithm' if status in {'paused', 'ready', 'prepared'} and not self.request else 'Confirm correction && resume')
        labels = {'running': 'Algorithm running', 'preparing': 'Preparing session', 'needs_review': 'Paused - inspection needed', 'paused': 'Paused safely', 'ready': 'Ready to resume', 'prepared': 'Ready to resume', 'waiting': 'Waiting for another session', 'complete': 'Complete - CSV ready', 'failed': 'Stopped - error needs attention'}
        self.state_label.setText(labels.get(status, status.replace('_', ' ').capitalize()))
        color = '#ff7385' if status in {'needs_review', 'failed'} else '#59d7ca'
        self.state_label.setStyleSheet(f'font-weight: 600; padding: 6px; color: {color};')
        frame = state.get('frame', state.get('current_frame'))
        stage = str(state.get('stage') or state.get('message') or '').replace('_', ' ')
        self.stage_label.setText(('Frame ' + str(frame) + ' · ' if frame is not None else '') + stage)
        if state.get('error') or state.get('reason'):
            self.stage_label.setText(self.stage_label.text() + '\n' + str(state.get('error') or state.get('reason')))
        start = int(state.get('start') or self.start_frame.value()); end = int(state.get('end') or self.end_frame.value())
        completed = state.get('accepted_frame', state.get('completed_frame', start - 1))
        self.progress.setRange(start - 1, max(start, end)); self.progress.setValue(int(completed or start - 1))
        self.progress.setFormat(f'Accepted through frame {completed} / {end}' if completed and int(completed) >= start else 'Waiting for first accepted frame')
        if status == 'needs_review': self.progress.setFormat(f'Frame {frame} waiting for inspection')
        if status == 'complete': self.progress.setValue(end); self.progress.setFormat(f'Complete through frame {end}')
        if state.get('session_dir'): self.session_label.setText(str(state['session_dir']))


class _FrameDot(QtWidgets.QGraphicsEllipseItem):
    def __init__(self, frame, key, x, y, color, callback):
        super().__init__(-3, -3, 6, 6)
        self.setPos(x, y); self.setBrush(QtGui.QBrush(color)); self.setPen(QtGui.QPen(QtCore.Qt.NoPen))
        self.frame, self.key, self.callback = frame, key, callback
        self.setToolTip(f'{key}\nFrame {frame}'); self.setCursor(QtCore.Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        self.callback(self.frame, self.key); event.accept()


class _LineageCanvas(QtWidgets.QGraphicsView):
    def wheelEvent(self, event):
        if event.angleDelta().y():
            self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
            amount = 1.18 if event.angleDelta().y() > 0 else 1 / 1.18
            self.scale(amount, amount); event.accept()
        else:
            super().wheelEvent(event)


class RecordedLineageView(QtWidgets.QWidget):
    """Time runs left to right; only recorded parent links are drawn."""
    record_selected = QtCore.pyqtSignal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self); layout.setContentsMargins(6, 6, 6, 6)
        row = QtWidgets.QHBoxLayout(); title = QtWidgets.QLabel('Recorded lineage'); title.setStyleSheet('font-weight: 600')
        row.addWidget(title, 1)
        fit = QtWidgets.QPushButton('Fit'); fit.clicked.connect(self.fit); row.addWidget(fit); layout.addLayout(row)
        self.caption = QtWidgets.QLabel('A lineage appears when a frame is ready.'); self.caption.setWordWrap(True); layout.addWidget(self.caption)
        self.scene = QtWidgets.QGraphicsScene(self)
        self.view = _LineageCanvas(self.scene); self.view.setRenderHint(QtGui.QPainter.Antialiasing)
        self.view.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.view.setMinimumHeight(170); layout.addWidget(self.view, 1)
        self._signature = None

    def set_frames(self, frames, suspect_ids=(), current_frame=None):
        suspects = set(map(str, suspect_ids))
        signature = (tuple((frame, tuple((node_id(c), parent_id(c)) for c in cells)) for frame, cells in sorted(frames.items())), tuple(sorted(suspects)), current_frame)
        if signature == self._signature: return
        self._signature = signature; self.scene.clear()
        tracks = {}; parents = {}; roots = {}
        for frame, cells in sorted(frames.items()):
            for index, cell in enumerate(cells):
                key = node_id(cell) or f'{frame}:{cell.name}:{index}'
                tracks.setdefault(key, []).append(frame)
                parent = parent_id(cell)
                if parent and parent != key: parents[key] = parent
        ordered = sorted(tracks, key=lambda key: (min(tracks[key]), key))
        if not ordered:
            self.caption.setText('No recorded identities in this CSV.'); return
        first = min(min(v) for v in tracks.values()); last = max(max(v) for v in tracks.values())
        x = lambda f: 190 + 18 * (f - first)
        ys = {key: index * 24 + 32 for index, key in enumerate(ordered)}
        for child, parent in parents.items():
            if parent in ys:
                self.scene.addLine(x(max(tracks[parent])), ys[parent], x(min(tracks[child])), ys[child], QtGui.QPen(QtGui.QColor('#718096'), 1.2))
        for key in ordered:
            color = QtGui.QColor('#ff405b') if key in suspects else QtGui.QColor('#64d4d2')
            values = sorted(set(tracks[key])); y = ys[key]
            label = self.scene.addSimpleText(key if len(key) < 28 else '…' + key[-27:]); label.setBrush(QtGui.QBrush(color)); label.setPos(0, y - 9); label.setToolTip(key)
            for a, b in zip(values, values[1:]):
                pen = QtGui.QPen(color, 1.3)
                if b != a + 1: pen.setStyle(QtCore.Qt.DashLine)
                self.scene.addLine(x(a), y, x(b), y, pen)
            for frame in values:
                dot = _FrameDot(frame, key, x(frame), y, color, self.record_selected.emit)
                if frame == current_frame: dot.setRect(-4, -4, 8, 8)
                self.scene.addItem(dot)
        for frame in sorted(set((first, last, current_frame if current_frame is not None else first))):
            label = self.scene.addSimpleText('f' + str(frame)); label.setBrush(QtGui.QBrush(QtGui.QColor('#aab4c6'))); label.setPos(x(frame) - 9, 0)
        self.caption.setText(f'{len(tracks)} identities · frames {first}–{last}. Click a point for its frame; scroll to zoom, drag to pan.')
        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-10, -8, 14, 10)); self.fit()

    def fit(self):
        if self.scene.items(): self.view.fitInView(self.scene.sceneRect(), QtCore.Qt.KeepAspectRatio)
