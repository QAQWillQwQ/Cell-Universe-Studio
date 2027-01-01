"""Readable live workflow and measured execution time, without invented progress."""
from __future__ import annotations

from copy import deepcopy
import math
from PyQt5 import QtCore, QtGui, QtWidgets


FLOW_GROUPS = (
    ('segmentation', 'Cell Illuminate', ('segmentation',)),
    ('perturbation', 'Perturbation', ('perturbation', 'residual_cost')),
    ('initial_tracking', 'Initial tracking', ('initial_tracking',)),
    ('scene_review', 'Scene review', ('scene_review', 'six_model_review')),
    ('multiframe_joint', 'Across frames', ('multiframe_joint',)),
    ('volume_review', 'Volume review', ('volume_review',)),
    ('io_validation', 'Export & checks', ('io_validation', 'other')),
)


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
        return value if math.isfinite(value) and value >= 0 else None
    except (ValueError, TypeError):
        return None


def format_duration(value):
    value = _number(value)
    if value is None:
        return 'Not recorded'
    if value < 60:
        return f'{value:.2f} s'
    minutes, seconds = divmod(value, 60)
    if minutes < 60:
        return f'{int(minutes)}m {seconds:04.1f}s'
    hours, minutes = divmod(int(minutes), 60)
    return f'{hours}h {minutes:02d}m {seconds:04.1f}s'


class _FlowStep(QtWidgets.QFrame):
    selected = QtCore.pyqtSignal(str)

    def __init__(self, key, title, number, parent=None):
        super().__init__(parent)
        self.key = key
        self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setCursor(QtCore.Qt.PointingHandCursor); self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setAccessibleName(title + ' timing details')
        layout = QtWidgets.QVBoxLayout(self); layout.setContentsMargins(9, 7, 9, 7); layout.setSpacing(4)
        self.heading = QtWidgets.QLabel(f'{number:02d}  {title}')
        self.heading.setWordWrap(True)
        self.state = QtWidgets.QLabel('Not recorded')
        self.time = QtWidgets.QLabel('—')
        for label in (self.heading, self.state, self.time):
            label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
            label.setMinimumWidth(0); label.setWordWrap(True)
            layout.addWidget(label)
        self.time.setStyleSheet('font-weight: 600;')
        self._state = self._selected = None
        self.set_state('unknown', None)

    def set_state(self, status, seconds, selected=False, pulse=False):
        if (status, selected) != (self._state, self._selected):
            color = {'running':'#66e5d5', 'completed':'#8edab4', 'failed':'#ff8b9f'}.get(status, '#a5b4cb')
            if status != self._state:
                self._state_text = {'running':'Running', 'completed':'Done', 'failed':'Step failed', 'measured':'Measured', 'pending':'Waiting', 'unknown':'Not recorded', 'not_applicable':'Not applicable', 'stale':'Waiting for update'}.get(status, status)
                self.state.setStyleSheet('color: ' + color + '; font-size: 11px;')
            self.setStyleSheet('QFrame {background: rgba(40, 55, 76, 100); border: '+('2' if selected else '1')+'px solid '+(color if selected or status == 'running' else 'rgba(160, 184, 213, 65)')+'; border-radius: 9px;} QLabel {background: transparent; border: 0;}')
            self._state, self._selected = status, selected
        self.set_pulse(pulse)
        value = format_duration(seconds) if seconds is not None else '—'
        if value != self.time.text():
            self.time.setText(value)

    def set_pulse(self, pulse):
        label = ('◉ ' if pulse else '● ') + self._state_text
        if self.state.text() != label:
            self.state.setText(label)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.selected.emit(self.key); event.accept()
        else:
            super().mousePressEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key_Space, QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.selected.emit(self.key); event.accept()
        else:
            super().keyPressEvent(event)


class AlgorithmRuntimeView(QtWidgets.QWidget):
    """Shows measurements from logs; absent timing stays explicitly absent."""
    height_changed = QtCore.pyqtSignal()
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self._state = {}; self._timing = {}; self._selected_group = None
        self._pulse = False; self._columns = 0; self._table_signature = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6); layout.setSpacing(9)
        self.state_label = QtWidgets.QLabel('Ready'); self.state_label.setWordWrap(True)
        self.state_label.setStyleSheet('font-weight: 600;')
        layout.addWidget(self.state_label)
        self.progress = QtWidgets.QProgressBar(); self.progress.setRange(0, 1); self.progress.setValue(0); self.progress.setFormat('0%')
        self.progress.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        layout.addWidget(self.progress)
        self.stage_label = QtWidgets.QLabel('Choose input and press Run.'); self.stage_label.setWordWrap(True)
        self.stage_label.setTextFormat(QtCore.Qt.PlainText); layout.addWidget(self.stage_label)
        # Keep the existing controller API; the flow animation now represents an
        # unknown stage completion instead of duplicating another progress bar.
        self.stage_progress = QtWidgets.QProgressBar(self); self.stage_progress.hide()
        self.session_label = QtWidgets.QLabel(); self.session_label.setWordWrap(True)
        self.session_label.setObjectName('MutedLabel'); layout.addWidget(self.session_label)
        totals = QtWidgets.QHBoxLayout()
        self.elapsed = self._metric('Elapsed', totals)
        self.total_compute = self._metric('Algorithm time', totals)
        self.review_wait = self._metric('Review wait', totals)
        self.frame_time = self._metric('Current frame', totals)
        layout.addLayout(totals)
        self.flow_caption = QtWidgets.QLabel('Timing for latest frame'); self.flow_caption.setWordWrap(True)
        self.flow_caption.setStyleSheet('font-weight: 600;')
        layout.addWidget(self.flow_caption)
        self.flow_widget = QtWidgets.QWidget(); self.flow_widget.setMinimumWidth(0)
        self.flow_grid = QtWidgets.QGridLayout(self.flow_widget)
        self.flow_grid.setContentsMargins(0, 0, 0, 0); self.flow_grid.setSpacing(7)
        self.steps = {}
        for number, (key, title, keys) in enumerate(FLOW_GROUPS, 1):
            step = _FlowStep(key, title, number)
            step.selected.connect(self._select_group); self.steps[key] = step
        layout.addWidget(self.flow_widget)
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel('Measured time'))
        self.frame_picker = QtWidgets.QComboBox(); self.frame_picker.setMinimumWidth(0)
        self.frame_picker.addItem('Latest frame', 'latest'); self.frame_picker.addItem('All frames', None)
        self.frame_picker.currentIndexChanged.connect(self._render_timing)
        controls.addWidget(self.frame_picker, 1)
        self.latest_button = QtWidgets.QToolButton(); self.latest_button.setText('Latest')
        self.latest_button.clicked.connect(lambda: self.frame_picker.setCurrentIndex(0))
        controls.addWidget(self.latest_button)
        self.all_steps = QtWidgets.QToolButton(); self.all_steps.setText('All steps')
        self.all_steps.clicked.connect(lambda: self._select_group(None))
        controls.addWidget(self.all_steps); layout.addLayout(controls)
        self.measurement_note = QtWidgets.QLabel('Timing is not recorded in this run.')
        self.measurement_note.setWordWrap(True); self.measurement_note.setObjectName('MutedLabel')
        layout.addWidget(self.measurement_note)
        self.telemetry_warning = QtWidgets.QLabel(); self.telemetry_warning.setWordWrap(True)
        self.telemetry_warning.setStyleSheet('color: #efc680;')
        self.telemetry_warning.hide(); layout.addWidget(self.telemetry_warning)
        self.table = QtWidgets.QTreeWidget()
        self.table.setHeaderLabels(['Step', 'Own time', 'Measured share', 'Calls'])
        self.table.setRootIsDecorated(True); self.table.setAlternatingRowColors(False)
        self.table.setMinimumWidth(0); self.table.setUniformRowHeights(True)
        self.table.itemExpanded.connect(lambda _item: self._resize_timing_table())
        self.table.itemCollapsed.connect(lambda _item: self._resize_timing_table())
        self.table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.table.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for column in (1, 2, 3):
            self.table.header().setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeToContents)
        self.table.setToolTip('Own time excludes nested steps. Shares use measured own time only. Select a row for inclusive timing.')
        self.table.currentItemChanged.connect(self._show_component)
        layout.addWidget(self.table)
        self.detail_label = QtWidgets.QLabel(); self.detail_label.setWordWrap(True)
        self.detail_label.setObjectName('MutedLabel'); layout.addWidget(self.detail_label)
        self._timer = QtCore.QTimer(self); self._timer.setInterval(650); self._timer.timeout.connect(self._animate)
        self._height_timer = QtCore.QTimer(self); self._height_timer.setSingleShot(True)
        self._height_timer.timeout.connect(self.height_changed)
        self._arrange_steps(); self._render_timing()

    def _metric(self, title, row):
        box = QtWidgets.QFrame(); box.setMinimumWidth(0)
        box.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        inner = QtWidgets.QVBoxLayout(box); inner.setContentsMargins(7, 5, 7, 5)
        caption = QtWidgets.QLabel(title); caption.setWordWrap(True); caption.setObjectName('MutedLabel')
        value = QtWidgets.QLabel('Not recorded'); value.setWordWrap(True); value.setStyleSheet('font-weight: 600; font-size: 15px;')
        inner.addWidget(caption); inner.addWidget(value); row.addWidget(box, 1)
        return value

    def resizeEvent(self, event):
        super().resizeEvent(event); self._arrange_steps()

    def _arrange_steps(self):
        available = max(2, min(7, max(1, self.width() - 16) // 140))
        columns = 7 if available >= 7 else 4 if available >= 4 else available
        if columns == self._columns:
            return
        self._columns = columns
        for index, step in enumerate(self.steps.values()):
            self.flow_grid.addWidget(step, index // columns, index % columns)
        for column in range(7):
            self.flow_grid.setColumnStretch(column, 1 if column < columns else 0)

    def update_timing(self, state):
        self._state = dict(state)
        self._timing = dict(state.get('timing') or {})
        warning = str(self._timing.get('warning') or self._timing.get('error') or '')
        self.telemetry_warning.setText(warning); self.telemetry_warning.setVisible(bool(warning))
        self.elapsed.setText(format_duration(self._timing.get('total_elapsed_seconds')))
        self.total_compute.setText(format_duration(self._timing.get('total_compute_seconds')))
        self.review_wait.setText(format_duration(self._timing.get('total_review_wait_seconds')))
        self.frame_time.setText(format_duration(self._timing.get('current_frame_seconds')))
        self.frame_time.parentWidget().layout().itemAt(0).widget().setText('Live frame ' + str(self._timing.get('current_frame', state.get('frame', '—'))))
        current = self.frame_picker.currentData()
        frames = self._timing.get('frames') or []
        keys = [row.get('frame') for row in frames if row.get('frame') is not None]
        existing = [self.frame_picker.itemData(i) for i in range(2, self.frame_picker.count())]
        if keys != existing:
            blocker = QtCore.QSignalBlocker(self.frame_picker)
            self.frame_picker.clear(); self.frame_picker.addItem('Latest frame', 'latest'); self.frame_picker.addItem('All frames', None)
            for frame in keys:
                self.frame_picker.addItem(f'Frame {frame}', frame)
            index = self.frame_picker.findData(current)
            self.frame_picker.setCurrentIndex(max(0, index)); del blocker
        self._render_timing()

    def _selected_frame(self):
        selected = self.frame_picker.currentData()
        frames = self._timing.get('frames') or []
        if selected is None:
            return None
        if selected == 'latest':
            current = self._timing.get('current_frame', self._state.get('frame'))
            return next((row for row in frames if row.get('frame') == current), frames[-1] if frames else {})
        return next((row for row in frames if row.get('frame') == selected), {})

    def _components(self):
        frame = self._selected_frame()
        if frame is None:
            return self._timing.get('components') or []
        return frame.get('components') or []

    def _select_group(self, key):
        self._selected_group = key; self._render_timing()

    def _animate(self):
        self._pulse = not self._pulse
        for step in self.steps.values():
            if step._state == 'running':
                step.set_pulse(self._pulse)

    def _sync_pulse_timer(self):
        busy = (self._state.get('state') or self._state.get('status')) == 'running'
        animate = self.isVisible() and busy and any(step._state == 'running' for step in self.steps.values())
        if animate and not self._timer.isActive():
            self._timer.start()
        elif not animate and self._timer.isActive():
            self._timer.stop()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_pulse_timer()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._timer.stop()

    def _render_steps(self, components):
        by_key = {row.get('key'): row for row in components}
        selected = self._selected_frame()
        running = (self._state.get('state') or self._state.get('status')) == 'running'
        is_live = running and (selected is None or selected.get('frame') == self._timing.get('current_frame', self._state.get('frame')))
        active = (self._timing.get('active_component') or self._timing.get('current_component')) if is_live else None
        for key, title, keys in FLOW_GROUPS:
            rows = [by_key[k] for k in keys if k in by_key]
            values = [_number(row.get('exclusive_seconds')) for row in rows]
            seconds = sum(value for value in values if value is not None) if any(value is not None for value in values) else None
            states = [str(row.get('status') or '') for row in rows]
            if not is_live:
                states = [('completed' if selected and selected.get('completed') else 'unknown') if value in {'running', 'active'} else value for value in states]
            if states and all(value == 'not_applicable' for value in states):
                status = 'not_applicable'
            elif 'failed' in states:
                status = 'failed'
            elif active in keys or (not active and ('running' in states or 'active' in states)):
                status = 'running'
            elif 'measured' in states:
                status = 'measured'
            elif rows and any(state in {'completed','complete','done'} for state in states):
                status = 'completed'
            elif rows and any(state in {'pending','not_started'} for state in states):
                status = 'pending'
            else:
                status = 'unknown'
            if status == 'running' and self._timing.get('heartbeat_stale'):
                status = 'stale'
            self.steps[key].set_state(status, seconds, self._selected_group == key, self._pulse and status == 'running')
        self._sync_pulse_timer()

    def _render_timing(self, *_args):
        components = self._components(); self._render_steps(components)
        values = [_number(row.get('exclusive_seconds')) for row in components]
        measured = sum(value for value in values if value is not None)
        selected = self._selected_frame()
        scope = 'All frames' if selected is None else ('Frame ' + str(selected.get('frame', self._state.get('frame', '—'))))
        if selected and selected.get('completed'):
            scope += ' · completed'
        self.flow_caption.setText('Timing · ' + scope)
        self.measurement_note.setText('Own time excludes nested work; shares use recorded time.' if components else 'Timing not recorded.')
        # The elapsed clock can tick without changing any table measurement.
        table_values = (self._selected_group, components)
        if table_values == getattr(self, '_table_values', None):
            return
        self._table_values = deepcopy(table_values)
        by_key = {row.get('key'): row for row in components}
        groups = [(key, title, tuple(k for k in keys if k in by_key))
                  for key, title, keys in FLOW_GROUPS
                  if self._selected_group is None or self._selected_group == key]
        # A ticking frame clock and changing measurements do not change the
        # tree structure. Keep the existing items, expansion and scroll offset.
        structure_changed = groups != self._table_signature
        if structure_changed:
            self._table_signature = groups
            self._build_table_rows(groups)
        for index, (_, _, keys) in enumerate(groups):
            group = self.table.topLevelItem(index)
            for j, component in enumerate(keys):
                row = by_key[component]
                item = group.child(j)
                own = _number(row.get('exclusive_seconds'))
                share = f'{own / measured * 100:.1f}%' if own is not None and measured > 0 else '—'
                columns = (str(row.get('label') or component.replace('_', ' ').title()),
                           'Not applicable' if row.get('status') == 'not_applicable' else format_duration(own),
                           share, str(row.get('calls')) if row.get('calls') is not None else '—')
                for column, value in enumerate(columns):
                    if item.text(column) != value:
                        item.setText(column, value)
                if row != item.data(0, QtCore.Qt.UserRole):
                    item.setData(0, QtCore.Qt.UserRole, dict(row))
        self._show_component(self.table.currentItem(), None)
        if structure_changed:
            self._resize_timing_table()

    def _build_table_rows(self, groups):
        role = QtCore.Qt.UserRole + 1
        current = self.table.currentItem()
        selected_key = current.data(0, role) if current is not None else None
        expanded = {self.table.topLevelItem(i).data(0, role): self.table.topLevelItem(i).isExpanded()
                    for i in range(self.table.topLevelItemCount())}
        scroll = self.table.verticalScrollBar().value()
        blocker = QtCore.QSignalBlocker(self.table)
        self.table.clear()
        for key, title, keys in groups:
            group = QtWidgets.QTreeWidgetItem(self.table, [title, '' if keys else 'Not recorded', '', ''])
            group.setData(0, role, ('group', key))
            if selected_key == ('group', key):
                self.table.setCurrentItem(group)
            for component in keys:
                item = QtWidgets.QTreeWidgetItem(group)
                item.setData(0, role, ('component', component))
                if selected_key == ('component', component):
                    self.table.setCurrentItem(item)
            group.setExpanded(expanded.get(('group', key), True))
        del blocker
        self.table.verticalScrollBar().setValue(scroll)

    def _resize_timing_table(self):
        # The page owns normal scrolling. Only unusually long component lists
        # receive an inner scrollbar, rather than hiding half a normal report.
        visible = []
        def collect(item):
            if item.isHidden():
                return
            visible.append(item)
            if item.isExpanded():
                for index in range(item.childCount()):
                    collect(item.child(index))
        for index in range(self.table.topLevelItemCount()):
            collect(self.table.topLevelItem(index))
        row_height = max([18, self.table.fontMetrics().height() + 4] +
            [self.table.sizeHintForIndex(self.table.indexFromItem(item)).height() for item in visible])
        height = min(1000, max(150, self.table.header().sizeHint().height() +
            self.table.frameWidth() * 2 + 12 + row_height * len(visible)))
        if self.table.minimumHeight() != height or self.table.maximumHeight() != height:
            self.table.setFixedHeight(height)
            self.updateGeometry()
            self._height_timer.start(0)

    def _show_component(self, current, previous):
        row = current.data(0, QtCore.Qt.UserRole) if current is not None else None
        if not row:
            self.detail_label.clear(); return
        details = str(row.get('label') or row.get('key')) + ': ' + format_duration(row.get('exclusive_seconds')) + ' own time for this step; core call incl.: ' + format_duration(row.get('inclusive_seconds')) + '.'
        if row.get('failures'):
            details += f" Calls reporting an error: {row['failures']}."
        self.detail_label.setText(details)
        self.detail_label.setToolTip('Core call scope: ' + str(row.get('inclusive_scope') or 'not recorded') + '. This core call may cover only part of the step; these times are not added together.')
