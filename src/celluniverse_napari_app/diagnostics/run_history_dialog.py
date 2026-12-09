"""Browse the main algorithm's runs and their saved outputs."""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets


class _Signals(QtCore.QObject):
    done = QtCore.pyqtSignal(int, object, str)


class _ReadOrDelete(QtCore.QRunnable):
    def __init__(self, ticket, action):
        super().__init__()
        self.ticket = ticket
        self.action = action
        self.signals = _Signals()

    def run(self):
        try:
            result = self.action()
        except Exception as exc:
            self.signals.done.emit(self.ticket, None, str(exc))
        else:
            self.signals.done.emit(self.ticket, result, '')


def _open_path(path, reveal):
    if not path.exists():
        raise FileNotFoundError(f'Output is unavailable. Check the drive or refresh the list.\n{path}')
    if reveal and path.is_file():
        if sys.platform == 'darwin':
            subprocess.Popen(['/usr/bin/open', '-R', str(path)])
            return
        if sys.platform == 'win32':
            subprocess.Popen(['explorer.exe', '/select,', str(path)])
            return
        path = path.parent
    if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path))):
        raise OSError(f'Could not open {path}')


class RunHistoryDialog(QtWidgets.QDialog):
    removed = QtCore.pyqtSignal(object)
    edit_csv_requested = QtCore.pyqtSignal(str)

    def __init__(self, history, protected_runs, parent):
        super().__init__(parent)
        self.history = history
        self.protected_runs = protected_runs
        self.setWindowTitle('Run history')
        self.resize(1020, 560)
        self._tickets = {}
        self._latest = {}
        self._serial = 0
        self._deleting = False
        self._records = {}
        self._selected_path = None
        self._located_path = None
        layout = QtWidgets.QVBoxLayout(self)
        self.manual_filter = QtWidgets.QCheckBox('Manual correction restarts only')
        layout.addWidget(self.manual_filter)
        self.runs_table = self._table(['Dataset', 'Started', 'Start frame', 'Saved through', 'Status', 'Started from'])
        self.runs_table.setAccessibleName('Main algorithm runs')
        self.runs_table.setRootIsDecorated(False)
        self.folder_label = QtWidgets.QLabel()
        self.folder_label.setTextFormat(QtCore.Qt.PlainText)
        self.folder_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.folder_label.setWordWrap(True)
        self.files_table = self._table(['Output', 'File'])
        self.files_table.setAccessibleName('Run outputs')
        self.files_table.setRootIsDecorated(False)
        details = QtWidgets.QWidget()
        details_layout = QtWidgets.QVBoxLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.addWidget(self.folder_label)
        details_layout.addWidget(self.files_table)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.runs_table)
        splitter.addWidget(details)
        splitter.setSizes([220, 220])
        layout.addWidget(splitter, 1)
        actions = QtWidgets.QHBoxLayout()
        self.refresh_button = QtWidgets.QPushButton('Refresh')
        self.locate_button = QtWidgets.QPushButton('Locate run…')
        self.locate_button.setToolTip('Include an existing run saved in another location')
        self.folder_button = QtWidgets.QPushButton('Open run folder')
        self.details_button = QtWidgets.QPushButton('Run files…')
        self.edit_button = QtWidgets.QPushButton('Open in Cell Initializer')
        self.file_button = QtWidgets.QPushButton('Open file')
        self.reveal_button = QtWidgets.QPushButton('Show in Finder' if sys.platform == 'darwin' else 'Show in folder')
        self.delete_button = QtWidgets.QPushButton('Delete run…')
        for button in (self.refresh_button, self.locate_button, self.details_button, self.folder_button,
                       self.edit_button, self.file_button, self.reveal_button):
            actions.addWidget(button)
        actions.addStretch(1)
        actions.addWidget(self.delete_button)
        layout.addLayout(actions)
        self.runs_table.itemSelectionChanged.connect(self._select_run)
        self.runs_table.itemDoubleClicked.connect(self._show_details)
        self.manual_filter.toggled.connect(self.refresh)
        self.details_button.clicked.connect(self._show_details)
        self.edit_button.clicked.connect(self._edit_selected_csv)
        self.files_table.itemSelectionChanged.connect(self.update_actions)
        self.files_table.itemDoubleClicked.connect(lambda *_: self._open(file=True))
        self.refresh_button.clicked.connect(self.refresh)
        self.locate_button.clicked.connect(self._locate)
        self.folder_button.clicked.connect(lambda: self._open(file=False))
        self.file_button.clicked.connect(lambda: self._open(file=True))
        self.reveal_button.clicked.connect(lambda: self._open(file=True, reveal=True))
        self.delete_button.clicked.connect(self._confirm_delete)
        self.update_actions()

    @staticmethod
    def _table(columns):
        table = QtWidgets.QTreeWidget()
        table.setColumnCount(len(columns))
        table.setHeaderLabels(columns)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        table.setUniformRowHeights(True)
        table.header().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        table.header().setStretchLastSection(True)
        return table

    def _run_action(self, kind, action, callback):
        self._serial += 1
        task = _ReadOrDelete(self._serial, action)
        self._latest[kind] = self._serial
        self._tickets[self._serial] = (kind, task, callback)
        task.signals.done.connect(self._finished, QtCore.Qt.QueuedConnection)
        QtCore.QThreadPool.globalInstance().start(task)

    def _finished(self, ticket, result, error):
        kind, _, callback = self._tickets.pop(ticket)
        if self._latest[kind] != ticket:
            return
        callback(result, error)

    def refresh(self):
        if self._deleting:
            return
        self._run_action('runs', self.history.runs, self._show_runs)

    def _locate(self):
        from ..runtime.file_dialog_history import choose_directory
        folder = choose_directory(self, 'Choose an existing Studio run folder', 'monitor_history_run',
                                  self._selected_path.parent if self._selected_path else None, prefer_current=True)
        if not folder:
            return
        def done(_, error):
            if error:
                QtWidgets.QMessageBox.warning(self, 'Could not open run folder', error)
            else:
                self._located_path = Path(folder)
                self.refresh()
        self._run_action('locate', lambda: self.history.remember(folder), done)

    def _show_runs(self, records, error):
        if error:
            self.folder_label.setText(error)
            return
        previous = self._located_path or self._selected_path
        self._located_path = None
        self._records = {r.path: r for r in records}
        with QtCore.QSignalBlocker(self.runs_table):
            self.runs_table.clear()
            selected = None
            for record in records:
                started = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M') if record.created else '—'
                if self.manual_filter.isChecked() and record.start_kind != 'Manual correction':
                    continue
                fields = [record.dataset or '—', started, record.start, record.accepted,
                          record.state.replace('_', ' ').capitalize(), record.start_kind or '—']
                item = QtWidgets.QTreeWidgetItem(['—' if x is None else str(x) for x in fields])
                item.setData(0, QtCore.Qt.UserRole, str(record.path))
                item.setToolTip(0, str(record.path))
                item.setToolTip(5, str(record.source or record.path))
                self.runs_table.addTopLevelItem(item)
                if record.path == previous:
                    selected = item
            self.runs_table.setCurrentItem(selected or self.runs_table.topLevelItem(0))
        self._select_run()

    def _select_run(self):
        item = self.runs_table.currentItem()
        self._selected_path = Path(item.data(0, QtCore.Qt.UserRole)) if item else None
        self.files_table.clear()
        record = self._records.get(self._selected_path)
        self.folder_label.setText(str(record.path) if record else 'No main algorithm runs found.')
        self.update_actions()
        if record:
            def show(files, error):
                if self._selected_path == record.path:
                    self._show_files(files, error)
            self._run_action('files', lambda: self.history.files(record), show)

    def _show_files(self, files, error):
        self.files_table.clear()
        if error:
            self.folder_label.setText(f'{self._selected_path}\n{error}')
            return
        for output in files:
            item = QtWidgets.QTreeWidgetItem([output.label, output.path.name])
            item.setData(0, QtCore.Qt.UserRole, str(output.path))
            item.setToolTip(1, str(output.path))
            self.files_table.addTopLevelItem(item)
        self.files_table.setCurrentItem(self.files_table.topLevelItem(0))
        self.update_actions()

    @QtCore.pyqtSlot()
    def update_actions(self):
        selected = self._selected_path is not None
        file = self.files_table.currentItem() is not None
        self.folder_button.setEnabled(selected)
        self.details_button.setEnabled(selected)
        current = self.files_table.currentItem()
        self.edit_button.setEnabled(bool(current and Path(current.data(0, QtCore.Qt.UserRole)).suffix.lower() == '.csv'))
        protected = selected and self._selected_path in self.protected_runs()
        self.delete_button.setEnabled(selected and not protected)
        self.delete_button.setToolTip('Pause the run, let the current review finish loading, and save pending edits.'
                                     if protected else 'Permanently delete the selected run and its outputs')
        self.file_button.setEnabled(file)
        self.reveal_button.setEnabled(file)

    def _show_details(self, *_):
        record = self._records.get(self._selected_path)
        if not record:
            return
        from .run_files_dialog import RunFilesDialog
        if not hasattr(self, '_details'):
            self._details = RunFilesDialog(self)
            self._details.edit_csv_requested.connect(self._edit_csv)
        self._details.present(record)

    def _edit_selected_csv(self):
        item = self.files_table.currentItem()
        if item:
            self._edit_csv(item.data(0, QtCore.Qt.UserRole))

    def _edit_csv(self, source):
        path = Path(source)
        if not path.is_file():
            QtWidgets.QMessageBox.warning(self, 'CSV unavailable', str(path))
            return
        if hasattr(self, '_details'):
            self._details.hide()
        self.hide()
        self.edit_csv_requested.emit(str(path))

    def _open(self, *, file, reveal=False):
        item = self.files_table.currentItem()
        path = Path(item.data(0, QtCore.Qt.UserRole)) if file and item else self._selected_path
        if path:
            try:
                _open_path(path, reveal)
            except OSError as exc:
                QtWidgets.QMessageBox.warning(self, 'Output unavailable', str(exc))

    def _confirm_delete(self):
        record = self._records.get(self._selected_path)
        if not record or record.path in self.protected_runs():
            self.update_actions()
            return
        try:
            exports = tuple(self.history.deletion_outputs(record))
        except (ValueError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self, 'Cannot delete run', str(exc))
            return
        message = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, 'Delete run permanently?',
            f'Delete this run folder and everything inside it?\n\n{record.path}', parent=self)
        message.setTextFormat(QtCore.Qt.PlainText)
        if exports:
            message.setInformativeText('Also delete these exported files:\n' + '\n'.join(map(str, exports)))
        delete = message.addButton('Delete permanently', QtWidgets.QMessageBox.DestructiveRole)
        cancel = message.addButton(QtWidgets.QMessageBox.Cancel)
        message.setDefaultButton(cancel)
        message.setEscapeButton(cancel)
        message.exec_()
        if message.clickedButton() is not delete:
            return
        active = self.protected_runs()
        if record.path in active:
            self.update_actions()
            return
        self._deleting = True
        self.progress = QtWidgets.QProgressDialog('Deleting run output…', None, 0, 0, self)
        self.progress.setWindowModality(QtCore.Qt.ApplicationModal)
        self.progress.setCancelButton(None)
        self.progress.setMinimumDuration(0)
        self.progress.show()
        def done(_, error):
            self._deleting = False
            self.progress.close()
            self.progress.deleteLater()
            if error:
                QtWidgets.QMessageBox.warning(self, 'Cannot delete run', error)
            else:
                if hasattr(self, '_details') and self._details.record.path == record.path:
                    self._details.hide()
                self.removed.emit(record.path)
            self.refresh()
        self._run_action('delete', lambda: self.history.delete(record, active=active, expected_outputs=exports), done)
