"""Run controls and a compact recorded lineage view for the assisted monitor.

This module only presents engine state. It never chooses algorithm outputs or
accepts a frame implicitly when the user saves a draft.
"""
from __future__ import annotations

from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets

from ..runtime.file_dialog_history import choose_directory, choose_open_file, choose_save_file
from ..runtime.run_layout import run_path
from ..tracking.cell_identity import node_id, parent_id
from ..ui.sync_review_chrome import ReviewGlassButton
from ..ui.value_controls import LiquidDisplayToggle

RESUMABLE_STATES = {'paused', 'ready', 'prepared'}


def _action_icon(widget, standard):
    icon = widget.style().standardIcon(standard)
    # Native standard play/pause icons are black on some Qt macOS palettes.
    # Tint their existing silhouettes so every action remains visible in dark glass.
    pix = icon.pixmap(20, 20)
    painter = QtGui.QPainter(pix)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceIn)
    painter.fillRect(pix.rect(), QtGui.QColor('#8ee8de'))
    painter.end()
    return QtGui.QIcon(pix)


class MonitorSwitch(LiquidDisplayToggle):
    """Use the same liquid glass ON/OFF switch as the 3D editor."""
    def __init__(self, parent=None):
        super().__init__(checked=False, parent=parent)
        self.setAccessibleName('Review alerts')


class BusyRunButton(ReviewGlassButton):
    def __init__(self, text='Run', parent=None):
        super().__init__(text, "play.fill", parent, accent="#52ef93")
        self.setProperty("starLink", True)
        self.setProperty("nativeGlassTooltips", True)
        self._clock = QtCore.QElapsedTimer()
        self._busy = False
        self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.setIcon(_action_icon(self, QtWidgets.QStyle.SP_MediaPlay))
        self.setToolTip('Run the complete algorithm')
        self._spinner_timer = QtCore.QTimer(self); self._spinner_timer.setInterval(32)
        self._spinner_timer.timeout.connect(self._advance)

    def set_busy(self, busy):
        if self._busy == bool(busy):
            return
        self._busy = bool(busy)
        self.setText('Running' if busy else 'Run')
        if busy:
            self._clock.start()
            if self.isVisible():
                self._spinner_timer.start()
            self._advance()
        else:
            self._spinner_timer.stop(); self.setIcon(_action_icon(self, QtWidgets.QStyle.SP_MediaPlay))

    def showEvent(self, event):
        super().showEvent(event)
        if self._busy:
            self._spinner_timer.start()

    def hideEvent(self, event):
        self._spinner_timer.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        if not self._busy:
            super().paintEvent(event)
            return
        if self._material.update(QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1),
                                 text=self.text(), symbol=self.symbol, color=self.accent,
                                 details={"fontSize": 13, "starLink": True, "runLoader": True}):
            # Core Animation owns both the rim and the square on macOS.
            self._spinner_timer.stop()
            return
        if self.isVisible() and not self._spinner_timer.isActive():
            self._spinner_timer.start()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        bounds = QtCore.QRectF(self.rect()).adjusted(2.5, 2.5, -2.5, -2.5)
        phase = (self._clock.elapsed() % 5000) / 2500
        sweep = (1 - abs(phase - 1)) * bounds.width() * .7
        rim = QtGui.QLinearGradient(sweep - bounds.width() * .3, 0, bounds.width(), bounds.height())
        for stop, color in ((.1, '#ffdb3b'), (.45, '#fe53bb'), (.67, '#8f51ea'), (.87, '#0044ff')):
            rim.setColorAt(stop, QtGui.QColor(color))
        painter.setPen(QtGui.QPen(QtGui.QBrush(rim), 3.5))
        body = QtGui.QLinearGradient(bounds.topLeft(), bounds.bottomRight())
        body.setColorAt(0., QtGui.QColor('#662b64'))
        body.setColorAt(1., QtGui.QColor('#352763'))
        painter.setBrush(body)
        painter.drawRoundedRect(bounds, bounds.height() / 2, bounds.height() / 2)
        icon_side = min(24, max(0, self.height() - 6))
        self.icon().paint(painter, QtCore.QRect(8, (self.height() - icon_side) // 2, icon_side, icon_side))
        painter.setPen(QtCore.Qt.white)
        painter.setFont(self.font())
        painter.drawText(self.rect().adjusted(8 + icon_side, 0, -8, 0), QtCore.Qt.AlignCenter, self.text())

    def _advance(self):
        phase = (self._clock.elapsed() % 500) / 500
        drop = 1 - abs(2 * phase - 1)
        pix = QtGui.QPixmap(24, 24)
        pix.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(pix)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(78, 235, 133, 100))
        painter.drawEllipse(QtCore.QPointF(12, 21), 5 + drop, 1.2)
        painter.translate(12, 7 + 7 * drop)
        painter.scale(1, 1 - .1 * drop)
        painter.rotate(90 * phase)
        painter.setBrush(QtGui.QColor("#52ef93"))
        painter.drawRoundedRect(QtCore.QRectF(-5, -5, 10, 10), 1 + drop, 1 + drop)
        painter.end()
        icon = QtGui.QIcon(pix)
        icon.addPixmap(pix, QtGui.QIcon.Disabled)
        self.setIcon(icon)


class AssistedRunPanel(QtWidgets.QWidget):
    start_requested = QtCore.pyqtSignal(dict)
    pause_requested = QtCore.pyqtSignal()
    resume_requested = QtCore.pyqtSignal(str)
    attach_requested = QtCore.pyqtSignal(str)
    edit_requested = QtCore.pyqtSignal()
    tiff_folder_requested = QtCore.pyqtSignal(str)
    issue_selected = QtCore.pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.request = None
        self._restart_session = None
        self._state = 'idle'
        self._last_status = {}
        self._path_buttons = {}
        self._final_destination = ''
        self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        self.setup = QtWidgets.QWidget()
        self.setup.setMinimumWidth(0)
        form = QtWidgets.QFormLayout(self.setup)
        form.setContentsMargins(0, 0, 0, 0)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        form.setVerticalSpacing(5)
        self.mode = QtWidgets.QComboBox(self)
        self.mode.addItem('Assisted', 'assisted')
        self.mode.addItem('Automatic', 'automatic')
        self.mode.hide()  # Public mode selector kept for saved sessions and API compatibility.
        self.monitor_switch = MonitorSwitch()
        self.monitor_switch.setToolTip('On: pause and alert for uncertain frames. Off: continue automatically.')
        self.mode.setCurrentIndex(self.mode.findData('automatic'))
        self.monitor_switch.toggled.connect(lambda on: self.mode.setCurrentIndex(0 if on else 1))
        self.mode.currentIndexChanged.connect(lambda index: self.monitor_switch.setChecked(index == 0))
        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(QtWidgets.QLabel('Review alerts'), 1)
        mode_row.addWidget(self.monitor_switch)
        form.addRow(mode_row)
        self.engine_yaml = self.path_field(form, 'Algorithm YAML', 'YAML files (*.yaml *.yml);;All files (*)')
        self.input_dir = self.path_field(form, 'TIFF folder', folder=True, chosen=self.tiff_folder_requested.emit)
        self.input_dir.editingFinished.connect(self._typed_tiff_folder)
        self.dataset = QtWidgets.QLineEdit()
        self.dataset.setMinimumWidth(0)
        self.dataset.setPlaceholderText('Dataset name, e.g. Pos3')
        form.addRow('Dataset', self.dataset)
        self.start_frame = QtWidgets.QSpinBox(); self.start_frame.setRange(0, 999999); self.start_frame.setValue(1)
        self.end_frame = QtWidgets.QSpinBox(); self.end_frame.setRange(0, 999999); self.end_frame.setValue(80)
        row = QtWidgets.QWidget(); row_layout = QtWidgets.QHBoxLayout(row); row_layout.setContentsMargins(0, 0, 0, 0)
        self.start_frame.setMinimumWidth(0); self.end_frame.setMinimumWidth(0)
        self.start_frame.setAccessibleName('Start frame')
        self.end_frame.setAccessibleName('Last frame')
        self.start_frame.setToolTip('Starting frame, inclusive')
        self.end_frame.setToolTip('Last frame, inclusive')
        row_layout.addWidget(self.start_frame, 1); row_layout.addWidget(QtWidgets.QLabel('to')); row_layout.addWidget(self.end_frame, 1)
        form.addRow('Frames', row)
        self.reviewed_csv = self.path_field(form, 'Start CSV', 'CSV files (*.csv);;All files (*)')
        self.reviewed_csv.setPlaceholderText('Optional: reviewed starting frame')
        self.reviewed_csv.setToolTip('Use the reviewed frame as the starting point. Later frames are computed from TIFF.')
        self.annotate_start_button = QtWidgets.QPushButton('Open start frame in Cell Initializer')
        self.annotate_start_button.setToolTip('Annotate the selected TIFF frame, save the CSV, then choose it as Start CSV.')
        self.annotate_start_button.setEnabled(False)
        self.input_dir.textChanged.connect(self._update_annotate_button)
        form.addRow(self.annotate_start_button)
        from .voxel_preview import VoxelPreview
        self.voxel_preview = VoxelPreview(self)
        form.addRow('Voxel size (X, Y, Z)', self.voxel_preview)
        self.manual_voxel_ratio = QtWidgets.QLineEdit()
        self.manual_voxel_ratio.setAccessibleName('Manual voxel ratio X:Y:Z')
        self.manual_voxel_ratio.setPlaceholderText('For uncalibrated TIFFs, e.g. 1:1:4')
        self.manual_voxel_ratio.setToolTip('Enter relative X:Y:Z spacing from the acquisition. A single value sets Z with equal X and Y.')
        form.addRow('Manual voxel ratio (X:Y:Z)', self.manual_voxel_ratio)
        self.input_dir.textChanged.connect(self.manual_voxel_ratio.clear)
        for changed in (self.input_dir.textChanged, self.start_frame.valueChanged, self.reviewed_csv.textChanged,
                        self.manual_voxel_ratio.textChanged):
            changed.connect(self._refresh_voxel_preview)
        self.delivery_csv = self.path_field(form, 'Final CSV', 'CSV files (*.csv);;All files (*)', save=True)
        self.delivery_csv.setPlaceholderText('Optional: saved in run folder')
        layout.addWidget(self.setup)
        destination_form = QtWidgets.QFormLayout()
        destination_form.setContentsMargins(0, 0, 0, 0)
        destination_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        destination_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        from ..runtime.assisted_run_controller import default_output_root
        self.settings = getattr(parent, 'settings', None) or QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        self.default_output_button = QtWidgets.QPushButton('Set as default')
        self.default_output_button.setToolTip('Use this output folder for future runs')
        self.default_output_button.clicked.connect(self._save_default_output)
        self.current_output = self.path_field(destination_form, 'Output folder for current run', folder=True)
        self.current_output.setReadOnly(True)
        self.current_output.setPlaceholderText('Available when a run starts or is opened')
        current_button = self._path_buttons[self.current_output]
        current_button.setAccessibleName('Open output folder for current run')
        current_button.setToolTip('Open this run folder in the file manager')
        current_button.setEnabled(False)
        self.current_output.textChanged.connect(lambda path: current_button.setEnabled(bool(path)))
        self.output_root = self.path_field(destination_form, 'Save new runs in', folder=True,
                                           action=self.default_output_button)
        self.output_root.setText(default_output_root(self.settings))
        self.output_root.setPlaceholderText('Choose where to create each run folder')
        layout.addLayout(destination_form)
        self._used_output_folder = None
        row = QtWidgets.QHBoxLayout()
        self.start_button = BusyRunButton('Run')
        self.pause_button = self._button('Pause', QtWidgets.QStyle.SP_MediaPause, 'Pause and keep the last completed frame')
        self.pause_button.setEnabled(False)
        row.addWidget(self.start_button, 1); row.addWidget(self.pause_button, 1); layout.addLayout(row)
        self.attach_button = self._button('Open saved run…', QtWidgets.QStyle.SP_DirOpenIcon, 'Choose a saved run to load in this Monitor')
        layout.addWidget(self.attach_button)
        self.start_button.clicked.connect(self._start)
        self.pause_button.clicked.connect(self.pause_requested)
        self.attach_button.clicked.connect(self._attach)
        from .algorithm_runtime_view import AlgorithmRuntimeView
        self.runtime_widget = AlgorithmRuntimeView()
        for name in ('state_label', 'progress', 'stage_label', 'stage_progress', 'session_label'):
            setattr(self, name, getattr(self.runtime_widget, name))
        layout.addWidget(self.runtime_widget)
        self.review_group = QtWidgets.QGroupBox('Review')
        self.review_group.setMinimumWidth(0)
        review_layout = QtWidgets.QVBoxLayout(self.review_group)
        review_layout.setContentsMargins(8, 8, 8, 8)
        self.review_notice = QtWidgets.QLabel('Inspect red objects, save, then continue.')
        self.review_notice.setWordWrap(True); review_layout.addWidget(self.review_notice)
        self.issues = QtWidgets.QListWidget(); self.issues.setWordWrap(True); self.issues.setMinimumHeight(95); self.issues.setMaximumHeight(190)
        self.issues.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.issues.itemClicked.connect(self._select_issue)
        self.issues.itemActivated.connect(self._select_issue)
        review_layout.addWidget(self.issues)
        self.edit_button = self._button('Edit in 3D', QtWidgets.QStyle.SP_FileDialogDetailedView, 'Inspect and correct geometry and lineage')
        self.edit_button.clicked.connect(self.edit_requested); review_layout.addWidget(self.edit_button)
        correction_form = QtWidgets.QFormLayout()
        correction_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        self.correction_csv = self.path_field(correction_form, 'Saved correction', 'CSV files (*.csv);;All files (*)')
        review_layout.addLayout(correction_form)
        self.resume_button = self._button('Confirm & continue', QtWidgets.QStyle.SP_DialogApplyButton, 'Accept saved correction and continue from this frame')
        self.resume_button.clicked.connect(self._resume); review_layout.addWidget(self.resume_button)
        self.review_group.setVisible(False); layout.addWidget(self.review_group)

    def _button(self, text, icon, tooltip):
        button = QtWidgets.QPushButton(text)
        button.setIcon(_action_icon(self, icon))
        button.setToolTip(tooltip)
        button.setMinimumWidth(0)
        button.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        return button

    def _refresh_voxel_preview(self):
        self.voxel_preview.set_inputs(self.input_dir.text().strip(), self.start_frame.value(),
                                      self.reviewed_csv.text().strip(), self.manual_voxel_ratio.text().strip())

    def _typed_tiff_folder(self):
        if self.input_dir.isModified():
            self.input_dir.setModified(False)
            path = self.input_dir.text().strip()
            if path:
                self.tiff_folder_requested.emit(path)

    def _update_annotate_button(self):
        self.annotate_start_button.setEnabled(bool(self.input_dir.text().strip()) and not self.input_dir.isReadOnly())

    def path_field(self, form, title, file_filter='', *, folder=False, save=False, action=None, chosen=None):
        widget = QtWidgets.QWidget(); widget.setMinimumWidth(0)
        row = QtWidgets.QHBoxLayout(widget); row.setContentsMargins(0, 0, 0, 0); row.setSpacing(4)
        line = QtWidgets.QLineEdit(); line.setMinimumWidth(0)
        line.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        line.textChanged.connect(line.setToolTip)
        button = QtWidgets.QToolButton(); button.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_DirOpenIcon))
        button.setFixedSize(30, 28); button.setToolTip('Choose ' + title); button.setAccessibleName('Choose ' + title)
        self._path_buttons[line] = button
        def select():
            value = line.text().strip() or (self._final_destination if save else '')
            if line.isReadOnly():
                if value:
                    from .run_history_dialog import _open_path
                    path = Path(value).expanduser()
                    # The final CSV is created on completion. Its output folder
                    # can already be inspected while the algorithm is running.
                    if save and not path.exists():
                        path = path.parent
                    try:
                        _open_path(path, reveal=not folder)
                    except OSError as exc:
                        QtWidgets.QMessageBox.warning(self, title, str(exc))
                return
            category = 'monitor_' + title
            if folder:
                selected = choose_directory(self, title, category, value, prefer_current=True)
            elif save:
                selected = choose_save_file(self, title, category, value, file_filter, prefer_current=True)
            else:
                selected = choose_open_file(self, title, category, value, file_filter, prefer_current=True)
            if selected:
                (chosen or line.setText)(str(selected))
        button.clicked.connect(select)
        row.addWidget(line, 1)
        row.addWidget(button)
        if action is not None:
            row.addWidget(action)
        form.addRow(title, widget)
        return line

    def _save_default_output(self):
        from ..runtime.assisted_run_controller import RUN_OUTPUT_SETTING, _require_external
        parent = Path(self.output_root.text().strip()).expanduser()
        try:
            _require_external(parent / 'session')
            if parent.exists() and not parent.is_dir():
                raise ValueError('Choose a folder for run outputs.')
            self.settings.setValue(RUN_OUTPUT_SETTING, str(parent))
            self.settings.sync()
            if self.settings.status() != QtCore.QSettings.NoError:
                raise OSError('The output preference could not be saved.')
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, 'Output folder', str(exc))
            return
        self.output_root.setText(str(parent))
        QtWidgets.QToolTip.showText(self.default_output_button.mapToGlobal(
            self.default_output_button.rect().bottomLeft()), 'Default output folder saved', self.default_output_button)

    def next_output_folder(self):
        from ..runtime.assisted_run_controller import default_output_root
        current = self.output_root.text().strip()
        if current == self._used_output_folder:
            return default_output_root(self.settings)
        return current

    def _start(self):
        if self._state in RESUMABLE_STATES and not self._restart_session:
            self.resume_requested.emit('')
            return
        if self.end_frame.value() < self.start_frame.value():
            QtWidgets.QMessageBox.warning(self, 'Invalid frame range', 'The last frame must be at least the starting frame.')
            return
        required = [('Algorithm YAML', self.engine_yaml), ('TIFF folder', self.input_dir), ('Output folder', self.output_root), ('Dataset name (e.g. Pos0)', self.dataset)]
        missing = [title for title, field in required if not field.text().strip()]
        if missing:
            QtWidgets.QMessageBox.warning(self, 'Finish setup', 'Choose: ' + ', '.join(missing) + '.')
            next(field for _, field in required if not field.text().strip()).setFocus()
            return
        config = {'mode': self.mode.currentData(), 'start': self.start_frame.value(), 'end': self.end_frame.value(),
                  'manual_voxel_ratio': self.manual_voxel_ratio.text().strip()}
        for key in ('engine_yaml', 'input_dir', 'output_root', 'dataset', 'reviewed_csv', 'delivery_csv'):
            value = getattr(self, key).text().strip()
            if value:
                config[key] = value
        from ..runtime.assisted_run_controller import session_path
        config['output_root'] = str(session_path(config['output_root'], config['dataset']))
        self.start_requested.emit(config)

    def _attach(self):
        directory = choose_directory(self, 'Open saved run', 'monitor_saved_run',
                                     self.current_output.text() or self.output_root.text(), prefer_current=True)
        if directory:
            self.attach_requested.emit(str(directory))

    def show_run_config(self, session, config):
        self.current_output.setText(str(session))
        for key in ('engine_yaml', 'input_dir', 'reviewed_csv', 'dataset'):
            getattr(self, key).setText(str(config.get(key) or ''))
        self.manual_voxel_ratio.setText(str(config.get('manual_voxel_ratio') or ''))
        for key, control in (('start', self.start_frame), ('end', self.end_frame)):
            if isinstance(config.get(key), int):
                control.setValue(config[key])
        mode = self.mode.findData(config.get('mode', 'automatic'))
        if mode >= 0:
            self.mode.setCurrentIndex(mode)
        output = Path(config['delivery_csv']) if config.get('delivery_csv') else run_path(session, 'result.csv')
        # A saved run may be opened from a moved or copied session folder.
        original = config.get('output_root')
        if original and output.is_relative_to(original):
            output = Path(session) / output.relative_to(original)
        self._final_destination = str(output)
        # A new Run should not overwrite the last run's delivered file.
        self.delivery_csv.clear()
        self.delivery_csv.setPlaceholderText(self._final_destination)
        self.delivery_csv.setToolTip(self._final_destination)
        if 'voxel_calibration_source' in config:
            self.voxel_preview.show_recorded(config)

    def stage_restart(self):
        self._final_destination = ''
        self.delivery_csv.setPlaceholderText('Optional: saved in run folder')
        self.delivery_csv.setToolTip(self.delivery_csv.text())
        self._restart_session = self._last_status.get("session_dir")
        self.set_status(self._last_status)

    def _resume(self):
        if self._state in RESUMABLE_STATES:
            self._start()
            return
        path = self.correction_csv.text().strip()
        if not path or not Path(path).is_file():
            QtWidgets.QMessageBox.warning(self, 'Correction is not saved', 'Save a corrected CSV in the review editor, or choose the saved CSV before confirming.')
            return
        self.resume_requested.emit(path)

    def _select_issue(self, current):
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
        self.review_notice.setText(f"Frame {request.get('frame', '?')} paused. Inspect red objects, save, then continue.")
        if self.issues.count(): self.issues.setCurrentRow(0)

    def set_correction(self, path):
        self.correction_csv.setText(str(path))
        self.stage_label.setText('Correction saved. Confirm to continue.')

    def set_status(self, state):
        incoming = dict(state)
        if incoming.get('session_dir') and self._last_status.get('session_dir') and incoming['session_dir'] != self._last_status['session_dir']:
            self._last_status.clear()
            self.request = None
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
        if self._restart_session != state.get("session_dir") or busy:
            self._restart_session = None
        restart = bool(self._restart_session)
        self.start_button.setEnabled(not busy and (restart or status != 'needs_review'))
        self.start_button.setToolTip('Continue from the last completed frame'
                                    if status in RESUMABLE_STATES and not restart else 'Run the complete algorithm')
        self.setup.setEnabled(True)
        locked = busy or status == 'needs_review' or (
            status in RESUMABLE_STATES and bool(self.current_output.text()) and not restart)
        for control in (self.monitor_switch, self.dataset, self.start_frame, self.end_frame, self.manual_voxel_ratio):
            control.setEnabled(not locked)
        if status == 'idle':
            self.current_output.clear()
            self._final_destination = ''
            self.delivery_csv.setPlaceholderText('Optional: saved in run folder')
            self.delivery_csv.setToolTip(self.delivery_csv.text())
        for field, title in ((self.engine_yaml, 'Algorithm YAML'), (self.input_dir, 'TIFF folder'),
                             (self.reviewed_csv, 'Start CSV'), (self.delivery_csv, 'Final CSV')):
            field.setReadOnly(locked)
            button = self._path_buttons[field]
            button.setEnabled(not locked or bool(field.text()) or (field is self.delivery_csv and bool(self._final_destination)))
            hint = ('Show ' if locked else 'Choose ') + title
            button.setToolTip(hint)
            button.setAccessibleName(hint)
        self._update_annotate_button()
        still = status in {'pause_requested', 'paused', 'needs_review'}
        if self.start_button.property('starLinkStill') != still:
            self.start_button.setProperty('starLinkStill', still)
            self.start_button.update()
        self.start_button.set_busy(busy and not still)
        self.attach_button.setEnabled(not busy)
        self.pause_button.setEnabled(busy and status != 'pause_requested')
        self.pause_button.setText('Pausing…' if status == 'pause_requested' else 'Pause')
        self.review_group.setVisible(status in {'needs_review', 'paused', 'ready', 'prepared'})
        if status != 'needs_review':
            self.request = None
        self.edit_button.setEnabled((status == 'needs_review' and self.request is not None)
                                    or (status == 'paused' and bool(state.get('accepted_csv'))))
        if status in {'paused', 'ready', 'prepared'} and not self.request:
            self.review_notice.setText(f"Reviewed CSV ready. Run from frame {self.start_frame.value()}."
                if restart else "Click Run to continue from the last completed frame, or edit it in 3D first.")
        self.resume_button.setEnabled(status in {'needs_review', 'paused', 'ready', 'prepared'})
        self.resume_button.setText('Continue' if status in {'paused', 'ready', 'prepared'} and not self.request else 'Confirm && continue')
        labels = {'idle': 'Ready', 'running': 'Algorithm running', 'preparing': 'Preparing session', 'needs_review': 'Paused - inspection needed', 'paused': 'Paused safely', 'ready': 'Ready to resume', 'prepared': 'Ready to resume', 'waiting': 'Waiting for another session', 'complete': 'Complete - CSV ready', 'failed': 'Stopped - error needs attention'}
        labels['pause_requested'] = 'Pausing… Waiting for the algorithm to stop'
        self.state_label.setText(labels.get(status, status.replace('_', ' ').capitalize()))
        color = '#ff7385' if status in {'needs_review', 'failed'} else '#59d7ca'
        state_style = f'font-weight: 600; padding: 6px; color: {color};'
        if self.state_label.styleSheet() != state_style:
            self.state_label.setStyleSheet(state_style)
        frame = state.get('frame', state.get('current_frame'))
        detail = state.get('progress') if isinstance(state.get('progress'), dict) else {}
        stage = str(state.get('stage_label') or detail.get('stage_label') or state.get('stage') or state.get('message') or '').replace('_', ' ')
        self.stage_label.setText(('Frame ' + str(frame) + ' · ' if frame is not None else '') + stage)
        if state.get('error') or state.get('reason'):
            self.stage_label.setText(self.stage_label.text() + '\n' + str(state.get('error') or state.get('reason')))
        start = int(state.get('start') or self.start_frame.value()); end = int(state.get('end') or self.end_frame.value())
        completed = state.get('accepted_frame', state.get('completed_frame', start - 1))
        # QProgressBar.setValue can repaint synchronously. Pick *one* coordinate
        # system before touching it, especially when the starting frame is a seed.
        if detail.get('total_frames') is not None:
            total = int(detail['total_frames'])
            accepted = int(detail.get('accepted_frames') or 0)
            computed = int(detail.get('completed_frames') or 0)
            low, high = 0, max(1, total)
            value = accepted if total else int(status == 'complete')
            label = f'%p% · Accepted {accepted}/{total} · Computed {computed}/{total}'
        else:
            low, high = start - 1, max(start, end)
            value = int(completed or low)
            label = f'%p% · Accepted {value} / {end}' if value >= start else '0% · Waiting for first frame'
            if status == 'needs_review':
                label = f'Frame {frame} waiting for inspection'
            elif status == 'complete':
                value, label = end, f'Complete through frame {end}'
        if (low, high) != (self.progress.minimum(), self.progress.maximum()):
            self.progress.setRange(low, high)
        if label != self.progress.format():
            self.progress.setFormat(label)
        if value != self.progress.value():
            self.progress.setValue(value)
        self._update_stage_progress(state, busy and not still)
        self.runtime_widget.update_timing(state)
        if state.get('session_dir'):
            path = str(state['session_dir'])
            if self._state == 'preparing':
                parent = Path(path).parent
                choice = self.output_root.text().strip()
                self._used_output_folder = choice if Path(choice).expanduser().resolve() == parent.resolve() else str(parent)
            if phase == 'complete' and self.output_root.text().strip() == self._used_output_folder:
                self.output_root.setText(self.next_output_folder())
                self._used_output_folder = None
            self.session_label.setText('Run folder: ' + Path(path).name)
            self.session_label.setToolTip(path)

    def _update_stage_progress(self, state, busy):
        detail = state.get('progress') if isinstance(state.get('progress'), dict) else {}
        percent = state.get('stage_percent', detail.get('stage_percent', detail.get('percent')))
        if percent is None and detail.get('stage_fraction') is not None:
            percent = 100.0 * float(detail['stage_fraction'])
        done = state.get('stage_completed', detail.get('completed'))
        total = state.get('stage_total', detail.get('total'))
        if percent is None and done is not None and total:
            percent = 100.0 * float(done) / float(total)
        if percent is not None:
            self.stage_progress.setRange(0, 1000)
            self.stage_progress.setValue(max(0, min(1000, round(float(percent) * 10))))
            self.stage_progress.setFormat(f'Stage: {float(percent):.1f}%')
        elif busy:
            self.stage_progress.setRange(0, 0)
            self.stage_progress.setFormat('Stage running')
        else:
            self.stage_progress.setRange(0, 1)
            self.stage_progress.setValue(1 if self._state == 'complete' else 0)
            self.stage_progress.setFormat('Stage complete' if self._state == 'complete' else 'Stage paused' if self._state in {'paused', 'needs_review'} else 'Stage: waiting')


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
