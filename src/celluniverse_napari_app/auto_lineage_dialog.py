"""Generate lineage candidates without changing the current editing workspace."""
from __future__ import annotations

from dataclasses import fields
import math
from pathlib import Path
import time

from PyQt5 import QtCore, QtWidgets

from .file_dialog_history import choose_directory, choose_open_file, choose_open_files
from .loading_indicators import LoadingIndicator


class _LineageJob(QtCore.QObject):
    progress = QtCore.pyqtSignal(int, int, int, int, str)
    result = QtCore.pyqtSignal(object)
    error = QtCore.pyqtSignal(str)
    finished = QtCore.pyqtSignal()

    def __init__(self, action):
        super().__init__()
        self.action = action

    @QtCore.pyqtSlot()
    def run(self):
        try:
            self.result.emit(self.action(self))
        except Exception as exc:
            self.error.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.finished.emit()

    def cancelled(self):
        return QtCore.QThread.currentThread().isInterruptionRequested()


def _option_form(option_class, excluded=()):
    """Expose scalar algorithm controls; defaults are not dataset conditions."""
    group = QtWidgets.QGroupBox("Adjustable parameters")
    form = QtWidgets.QFormLayout(group)
    widgets = {}
    defaults = option_class()
    for field in fields(option_class):
        value = getattr(defaults, field.name)
        if field.name in excluded or not isinstance(value, (int, float, bool)):
            continue
        metadata = field.metadata
        if isinstance(value, bool):
            control = QtWidgets.QCheckBox()
            control.setChecked(value)
        elif isinstance(value, int):
            control = QtWidgets.QSpinBox()
            control.setRange(int(metadata.get("min", 1)), int(metadata.get("max", 100000)))
            control.setValue(value)
        else:
            control = QtWidgets.QDoubleSpinBox()
            control.setDecimals(max(4, min(12, int(math.ceil(-math.log10(abs(value)))) + 2)) if value else 4)
            control.setRange(float(metadata.get("min", 0.)), float(metadata.get("max", 10000.)))
            control.setSingleStep(float(metadata.get("step", .05)))
            control.setValue(value)
        control.setAccessibleName(field.name)
        control.setToolTip(str(metadata.get("help", field.name.replace("_", " "))))
        form.addRow(str(metadata.get("label", field.name.replace("_", " ").capitalize())), control)
        widgets[field.name] = control
    return group, widgets


def _values(widgets):
    return {key: widget.isChecked() if isinstance(widget, QtWidgets.QCheckBox) else widget.value()
            for key, widget in widgets.items()}


class AutoLineageDialog(QtWidgets.QDialog):
    """Explicit inputs -> isolated proposal -> new CSV -> human visual review."""

    candidateReady = QtCore.pyqtSignal(object, object)
    pairRequested = QtCore.pyqtSignal(object)
    saveRequested = QtCore.pyqtSignal()
    stateChanged = QtCore.pyqtSignal()

    def __init__(self, editor, *, parent=None, embedded=False):
        super().__init__(parent or editor.window())
        from .auto_lineage import LineageOptions
        from .auto_lineage_evidence import ValleyOptions

        self.editor = editor
        self.embedded = embedded
        if embedded:
            self.setWindowFlags(QtCore.Qt.Widget)
        self.volume_paths = tuple(editor.volume_paths)
        self.scale_zyx = tuple(editor._layer_scale())
        self.z_scale = editor.z_display_scale()
        self.dataset_name = editor._output_dataset_short_name()
        self.prepared = None
        self.proposal = None
        self.exported = None
        self.reviewed_frames = set()
        self._thread = None
        self._job = None
        self._close_when_finished = False
        self._started = None
        self._opened_review = False
        self._viewed_pairs = set()
        self.setWindowTitle("Automatic lineage - candidate and review")
        self.setObjectName("AutoLineageDialog")
        self.setMinimumSize(570, 480)
        screen = QtWidgets.QApplication.primaryScreen()
        bounds = screen.availableGeometry() if screen is not None else QtCore.QRect(0, 0, 1060, 910)
        self.resize(max(570, min(1000, bounds.width() - 60)), max(480, min(850, bounds.height() - 60)))
        outer = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "Build candidates from trusted lineage + later GT CSVs. Original files and open cell edits stay unchanged.\n"
            f"Dataset: {self.dataset_name}. CSV shapes are ellipsoids, not voxel masks. This is not a trained temporal ML model or verified GT.")
        intro.setWordWrap(True)
        outer.addWidget(intro)
        self.tabs = QtWidgets.QTabWidget()
        outer.addWidget(self.tabs, 1)
        inputs = QtWidgets.QWidget()
        input_layout = QtWidgets.QVBoxLayout(inputs)
        self.seed_path = QtWidgets.QLineEdit()
        self.seed_path.setReadOnly(True)
        self.seed_path.setPlaceholderText("Choose existing trusted lineage, for example frames 1-15")
        seed_row = QtWidgets.QHBoxLayout()
        seed_row.addWidget(self.seed_path, 1)
        self.seed_button = QtWidgets.QPushButton("Trusted lineage CSV...")
        self.seed_button.clicked.connect(self._choose_seed)
        seed_row.addWidget(self.seed_button)
        input_layout.addLayout(seed_row)
        self.later_files = QtWidgets.QListWidget()
        self.later_files.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.later_files.setAccessibleName("Later single or multi frame GT CSV files")
        input_layout.addWidget(self.later_files, 1)
        later_row = QtWidgets.QHBoxLayout()
        self.add_button = QtWidgets.QPushButton("Add later GT CSVs...")
        self.add_button.clicked.connect(self._choose_later)
        self.remove_button = QtWidgets.QPushButton("Remove selected")
        self.remove_button.clicked.connect(self._remove_selected)
        self.inspect_button = QtWidgets.QPushButton("Check selected frames")
        self.inspect_button.clicked.connect(self.inspect_inputs)
        for button in (self.add_button, self.remove_button, self.inspect_button):
            later_row.addWidget(button)
        input_layout.addLayout(later_row)
        self.inventory = QtWidgets.QLabel("Choose one trusted CSV and all following GT files. Overlapping versions or missing frames must be resolved first.")
        self.inventory.setWordWrap(True)
        self.inventory.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        input_layout.addWidget(self.inventory)
        anchor_row = QtWidgets.QHBoxLayout()
        anchor_row.addWidget(QtWidgets.QLabel("Keep trusted lineage through frame"))
        self.anchor = QtWidgets.QSpinBox()
        self.anchor.setRange(0, 100000000)
        self.anchor.setEnabled(False)
        anchor_row.addWidget(self.anchor)
        anchor_row.addStretch(1)
        self.calibration = QtWidgets.QLabel("Voxel spacing Z/Y/X: " + ", ".join(f"{v:g}" for v in self.scale_zyx))
        anchor_row.addWidget(self.calibration)
        input_layout.addLayout(anchor_row)
        self.tabs.addTab(inputs, "1. Files and frames")

        settings_scroll = QtWidgets.QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_body = QtWidgets.QWidget()
        settings_layout = QtWidgets.QVBoxLayout(settings_body)
        self.options_group, self.option_widgets = _option_form(LineageOptions, ("scale_zyx",))
        settings_layout.addWidget(self.options_group)
        self.use_images = QtWidgets.QCheckBox("Use TIFF 3D bridge contrast as optional division evidence (slower)")
        self.use_images.setToolTip("No image score is fabricated if TIFF is missing, flat or invalid. Geometry matching remains available and the missing evidence is logged.")
        settings_layout.addWidget(self.use_images)
        self.valley_group, self.valley_widgets = _option_form(ValleyOptions)
        self.valley_group.setTitle("Optional TIFF sampling parameters")
        self.valley_group.setEnabled(False)
        self.use_images.toggled.connect(self.valley_group.setEnabled)
        settings_layout.addWidget(self.valley_group)
        settings_layout.addStretch(1)
        settings_scroll.setWidget(settings_body)
        self.tabs.addTab(settings_scroll, "2. Parameters")

        result_page = QtWidgets.QWidget()
        result_layout = QtWidgets.QVBoxLayout(result_page)
        self.result_summary = QtWidgets.QLabel("No candidate yet. All new links need visual review; reported costs are not calibrated probabilities.")
        self.result_summary.setWordWrap(True)
        result_layout.addWidget(self.result_summary)
        self.review_tree = QtWidgets.QTreeWidget()
        self.review_tree.setHeaderLabels(("Frame pair / event", "Parent", "Children", "Cost", "Evidence and review"))
        self.review_tree.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.review_tree.setColumnWidth(0, 180)
        self.review_tree.setColumnWidth(4, 380)
        self.review_tree.itemChanged.connect(self._review_changed)
        self.review_tree.itemDoubleClicked.connect(lambda *_args: self.open_selected_review())
        result_layout.addWidget(self.review_tree, 1)
        review_row = QtWidgets.QHBoxLayout()
        self.export_button = QtWidgets.QPushButton("Export new candidate CSV...")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_candidate)
        self.review_button = QtWidgets.QPushButton("Open selected pair in 2 views")
        self.review_button.setEnabled(False)
        self.review_button.clicked.connect(self.open_selected_review)
        self.next_button = QtWidgets.QPushButton("Next unchecked pair")
        self.next_button.setEnabled(False)
        self.next_button.clicked.connect(self.next_unchecked)
        for button in (self.export_button, self.review_button, self.next_button):
            review_row.addWidget(button)
        result_layout.addLayout(review_row)
        self.review_note = QtWidgets.QLabel(
            "Export first, then inspect every adjacent frame in the existing 3D review. Check a pair only after viewing it. "
            "Correct links with the normal editing controls and save that CSV; do not regenerate over corrected results.")
        self.review_note.setWordWrap(True)
        result_layout.addWidget(self.review_note)
        self.receipt_button = QtWidgets.QPushButton("Save human review checklist...")
        self.receipt_button.setEnabled(False)
        self.receipt_button.clicked.connect(self.save_review_checklist)
        result_layout.addWidget(self.receipt_button)
        self.tabs.addTab(result_page, "3. Candidate and review")

        self.status = QtWidgets.QLabel("Ready - no data has been changed")
        outer.addWidget(self.status)
        self.indicator = LoadingIndicator(self, orb_size=70)
        self.indicator.setFixedHeight(95)
        self.indicator.setRange(0, 100)
        self.indicator.setValue(0)
        self.indicator.hide()
        outer.addWidget(self.indicator)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(3000)
        self.log.setMaximumHeight(130)
        self.log.setAccessibleName("Automatic lineage live log")
        outer.addWidget(self.log)
        footer = QtWidgets.QHBoxLayout()
        self.elapsed = QtWidgets.QLabel("Elapsed: 0.0 s")
        footer.addWidget(self.elapsed)
        footer.addStretch(1)
        self.generate_button = QtWidgets.QPushButton("Generate lineage candidate")
        self.generate_button.setEnabled(False)
        self.generate_button.clicked.connect(self.generate)
        footer.addWidget(self.generate_button)
        self.cancel_button = QtWidgets.QPushButton("Close")
        self.cancel_button.clicked.connect(self._cancel_or_close)
        footer.addWidget(self.cancel_button)
        outer.addLayout(footer)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._update_elapsed)
        self.anchor.valueChanged.connect(self._invalidate_result)
        for widget in (*self.option_widgets.values(), *self.valley_widgets.values(), self.use_images):
            signal = widget.toggled if isinstance(widget, QtWidgets.QCheckBox) else widget.valueChanged
            signal.connect(self._invalidate_result)
        if embedded:
            self.setMinimumSize(0, 0)
            self.cancel_button.hide()
            self.export_button.setText("Save current edited lineage...")
            self.review_button.setText("Show selected pair in Napari 3D")
            self.review_note.setText("Generate to open a recoverable 3D editing workspace. No CSV export is required before review.")

    @property
    def running(self):
        return self._thread is not None and self._thread.isRunning()

    def _append_log(self, message):
        stamp = time.monotonic() - self._started if self._started is not None else 0.
        self.log.appendPlainText(f"[{stamp:7.2f}s] {message}")

    def _update_elapsed(self):
        if self._started is not None:
            self.elapsed.setText(f"Elapsed: {time.monotonic() - self._started:.1f} s")

    def _choose_seed(self):
        selected = choose_open_file(self, "Choose trusted lineage CSV", "auto_lineage_seed", self.editor.output_dir.text(), "GT CSV (*.csv)")
        if selected:
            self.seed_path.setText(selected)
            self._invalidate_inputs()

    def _choose_later(self):
        selected = choose_open_files(self, "Choose later single or multi frame GT CSVs", "auto_lineage_later", self.seed_path.text(), "GT CSV (*.csv)")
        existing = {self.later_files.item(i).data(QtCore.Qt.UserRole) for i in range(self.later_files.count())}
        for name in selected:
            if name not in existing:
                item = QtWidgets.QListWidgetItem(Path(name).name)
                item.setData(QtCore.Qt.UserRole, name)
                item.setToolTip(name)
                self.later_files.addItem(item)
                existing.add(name)
        if selected:
            self._invalidate_inputs()

    def _remove_selected(self):
        for item in self.later_files.selectedItems():
            self.later_files.takeItem(self.later_files.row(item))
        self._invalidate_inputs()

    def _invalidate_inputs(self):
        self.prepared = None
        self.anchor.setEnabled(False)
        self.inventory.setText("Selection changed. Check frames again before generating.")
        self._invalidate_result()
        self.stateChanged.emit()

    def _invalidate_result(self, *_args):
        if self.running:
            return
        self.proposal = None
        self.exported = None
        self.reviewed_frames.clear()
        self._opened_review = False
        self._viewed_pairs.clear()
        self.review_tree.clear()
        for button in (self.export_button, self.review_button, self.receipt_button, self.next_button):
            button.setEnabled(False)
        self.generate_button.setEnabled(self.prepared is not None and not self.prepared.gaps
                                       and not getattr(self, "prepared_for_review_only", False))
        self.stateChanged.emit()

    def _set_busy(self, busy):
        for widget in (self.tabs, self.generate_button, self.inspect_button):
            widget.setEnabled(not busy)
        self.generate_button.setEnabled(not busy and self.prepared is not None and not self.prepared.gaps)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setText("Cancel" if busy else "Close")
        self.indicator.setVisible(busy)
        if busy:
            self._started = time.monotonic()
            self.timer.start()
        else:
            self._update_elapsed()
            self.timer.stop()

    def _start_job(self, action, receiver):
        if self.running:
            return
        self._set_busy(True)
        self._thread = QtCore.QThread(self)
        self._job = _LineageJob(action)
        self._job.moveToThread(self._thread)
        self._thread.started.connect(self._job.run)
        self._job.progress.connect(self._progress)
        self._job.result.connect(receiver)
        self._job.error.connect(self._failed)
        self._job.finished.connect(self._thread.quit)
        self._job.finished.connect(self._job.deleteLater)
        self._thread.finished.connect(self._job_finished)
        self._thread.start()

    def _job_finished(self):
        thread = self._thread
        self._thread = self._job = None
        thread.deleteLater()
        self._set_busy(False)
        if self._close_when_finished:
            self.close()

    def _failed(self, message):
        self.status.setText("Stopped - no source or workspace edits were changed")
        self._append_log(message)
        if "cancel" not in message.casefold():
            QtWidgets.QMessageBox.warning(self, "Automatic lineage stopped", message)

    def _progress(self, before, after, completed, total, message):
        if before == after == 0:
            self._append_log(message)
            return
        self.indicator.setRange(0, max(1, total))
        self.indicator.setValue(completed)
        self.status.setText(f"Frame {before} -> {after} | {completed}/{total} | {message}")
        self._append_log(f"f{before} -> f{after}: {message}")

    def inspect_inputs(self):
        from .auto_lineage_io import load_selection
        paths = [Path(self.seed_path.text())] if self.seed_path.text() else []
        paths += [Path(self.later_files.item(i).data(QtCore.Qt.UserRole)) for i in range(self.later_files.count())]
        if not self.seed_path.text() or self.later_files.count() == 0:
            QtWidgets.QMessageBox.information(self, "Choose GT files", "Choose one trusted lineage CSV and at least one later GT CSV.")
            return
        self._invalidate_inputs()
        self.indicator.setRange(0, 0)
        self.status.setText("Reading CSV geometry, frame coverage and source identities...")
        self._start_job(lambda _job: load_selection(paths, list(self.volume_paths), self.z_scale,
                                                   self.scale_zyx, self.dataset_name), self._inputs_ready)

    def _inputs_ready(self, prepared):
        self.prepared_for_review_only = False
        self.prepared = prepared
        seed = Path(self.seed_path.text()).expanduser().resolve()
        seed_frames = prepared.frames_by_source.get(seed, ())
        if not seed_frames:
            self.prepared = None
            self._failed("The trusted CSV contains no usable frames.")
            return
        anchor = max(seed_frames)
        later = [frame for frame, records in prepared.rows_by_frame.items()
                 if any(Path(record.source).resolve() != seed for record in records)]
        if not later or min(later) <= anchor:
            self.prepared = None
            self._failed("Later GT CSVs must start strictly after the trusted CSV. Choose one version for each frame.")
            return
        self.anchor.blockSignals(True)
        self.anchor.setRange(anchor, anchor)
        self.anchor.setValue(anchor)
        self.anchor.blockSignals(False)
        self.anchor.setEnabled(True)
        gap_text = ", ".join(map(str, prepared.gaps)) or "none"
        self.inventory.setText(f"{len(prepared.frames)} frames: {prepared.frames[0]}-{prepared.frames[-1]}; "
                               f"trusted through {anchor}. Missing frames: {gap_text}.\n"
                               f"{sum(map(len, prepared.cells_by_frame.values()))} observed cells; source CSVs remain unchanged.")
        if prepared.warnings:
            self.inventory.setText(self.inventory.text() + "\n" + "\n".join(prepared.warnings))
            for warning in prepared.warnings:
                self._append_log(warning)
        if prepared.gaps:
            self.status.setText("Missing GT frames - fill every gap before generating")
            self._append_log("Blocked gaps: " + gap_text)
        else:
            self.status.setText("Frames continuous. Review parameters, then generate a candidate.")
            self._append_log(f"Inputs checked; seed through f{anchor}, extend to f{prepared.frames[-1]}")

    def generate(self):
        from .auto_lineage import LineageOptions, propose_lineage
        if self.prepared is None or self.prepared.gaps or getattr(self, "prepared_for_review_only", False):
            return
        options = LineageOptions(scale_zyx=self.scale_zyx, **_values(self.option_widgets))
        prepared, anchor = self.prepared, self.anchor.value()
        self._invalidate_result()
        use_images = self.use_images.isChecked()
        image_values = _values(self.valley_widgets)
        self.tabs.setCurrentIndex(2)
        self.status.setText("Building isolated lineage candidate...")
        self.indicator.setRange(0, len(prepared.frames) - 1)

        def action(job):
            evidence = None
            if use_images:
                evidence = self._image_provider(image_values, job)
            return propose_lineage(prepared.cells_by_frame, anchor_frame=anchor, options=options,
                                   progress=job.progress.emit, cancelled=job.cancelled, image_evidence=evidence)
        self._start_job(action, self._candidate_ready)

    def _image_provider(self, settings, job):
        from .auto_lineage_evidence import ValleyOptions, TiffValleyEvidence
        from .initial_state_tool import read_volume
        mapping = {frame: self.volume_paths[index] for frame, index in self.prepared.frame_indices.items()}
        return TiffValleyEvidence(lambda frame: read_volume(mapping[frame]), scale_zyx=self.scale_zyx,
                                 options=ValleyOptions(**settings), cancelled=job.cancelled,
                                 log=lambda message: job.progress.emit(0, 0, 0, 1, message))

    def _candidate_ready(self, proposal):
        self.proposal = proposal
        self.reviewed_frames.clear()
        self.review_tree.clear()
        grouped = {}
        for event in proposal.events:
            key = (event.frame_from, event.frame_to)
            if key not in grouped:
                row = QtWidgets.QTreeWidgetItem((f"f{key[0]} -> f{key[1]}", "", "", "", "Unchecked - inspect in 3D"))
                row.setData(0, QtCore.Qt.UserRole, key)
                row.setFlags(row.flags() | QtCore.Qt.ItemIsUserCheckable)
                row.setCheckState(0, QtCore.Qt.Unchecked)
                self.review_tree.addTopLevelItem(row)
                grouped[key] = row
            text = event.reason
            if event.review_required:
                text = "Needs review: " + text
            item = QtWidgets.QTreeWidgetItem((event.kind, event.parent, ", ".join(event.children), f"{event.score:.3f}", text))
            item.setToolTip(4, str(event.evidence))
            grouped[key].addChild(item)
        if self.review_tree.topLevelItemCount():
            self.review_tree.setCurrentItem(self.review_tree.topLevelItem(0))
        unresolved = sum(event.kind in {"ambiguous", "birth", "death"} for event in proposal.events)
        divisions = sum(event.kind == "division" for event in proposal.events)
        self.result_summary.setText(f"Candidate ready: {divisions} division events; {unresolved} unmatched or ambiguous events. "
                                    "All observations retained. Costs are not probabilities. Export a new CSV, then review every transition.")
        self.status.setText("Candidate completed - human visual acceptance required")
        self._append_log(str(proposal.summary))
        self.export_button.setEnabled(True)
        self.next_button.setEnabled(True)
        if self.embedded:
            self.review_button.setEnabled(True)
            self.result_summary.setText(self.result_summary.text().replace(
                "Export a new CSV, then review every transition.", "Review and edit directly in Napari 3D; save a new CSV when ready."))
        self.candidateReady.emit(self.prepared, proposal)
        QtWidgets.QApplication.alert(self, 3000)

    def export_candidate(self):
        if self.embedded:
            self.saveRequested.emit()
            return
        from .auto_lineage_io import export_proposal
        if self.proposal is None:
            return
        directory = choose_directory(self, "Export candidate to a new CSV (original GT unchanged)", "auto_lineage_output", self.editor.output_dir.text())
        if not directory:
            return
        try:
            self.exported = export_proposal(self.prepared, self.proposal, Path(directory))
        except (ValueError, OSError, RuntimeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Candidate was not saved", str(exc))
            return
        self.export_button.setEnabled(False)
        self.review_button.setEnabled(True)
        self.receipt_button.setEnabled(True)
        self.review_note.setText(f"Candidate: {self.exported[0]}\n"
                                 "Open pairs in 3D, correct wrong links with the existing controls, and save using Ctrl/Command+S. "
                                 "The checklist is human acknowledgement, not a guarantee of biological correctness.")
        self._append_log(f"New candidate saved: {self.exported[0]}; evidence: {self.exported[1]}")

    def _selected_pair(self):
        item = self.review_tree.currentItem()
        if item is not None and item.parent() is not None:
            item = item.parent()
        return item.data(0, QtCore.Qt.UserRole) if item is not None else None

    def open_selected_review(self):
        pair = self._selected_pair()
        if pair and self.embedded:
            self.pairRequested.emit(pair)
            return
        if not pair or not self.exported:
            return
        editor = self.editor
        if tuple(editor.volume_paths) != self.volume_paths:
            QtWidgets.QMessageBox.warning(self, "Dataset changed", "Return to the dataset used to generate this candidate before opening its review.")
            return
        if editor._has_unsaved_initializer_changes():
            QtWidgets.QMessageBox.information(self, "Save current edits first", "Current cell or lineage edits are unsaved. Save them before opening or advancing candidate review. Nothing was replaced.")
            return
        try:
            if not self._opened_review:
                answer = QtWidgets.QMessageBox.question(self, "Open candidate for review?",
                    "Replace the currently imported annotation view with the new candidate? Existing saved CSV files stay unchanged.",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel)
                if answer != QtWidgets.QMessageBox.Yes:
                    return
                editor.load_gallery_result_cells_csv(self.exported[0])
                self._opened_review = True
            elif not self._confirm_saved_review_source():
                return
            index = self.prepared.frame_indices[pair[0]]
            editor.set_sequence_index(index)
            if getattr(editor, "current_volume_index", index) != index:
                QtWidgets.QMessageBox.information(self, "Frame change cancelled", "Resolve the current frame's pending result before opening another review pair.")
                return
            editor.open_synced_review(2)
            self._viewed_pairs.add(tuple(pair))
            self._append_log(f"Opened f{pair[0]} -> f{pair[1]} for human inspection; save corrections before moving on")
        except (ValueError, OSError, RuntimeError, StopIteration) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot open candidate review", str(exc))

    def _review_changed(self, item, column):
        pair = item.data(0, QtCore.Qt.UserRole)
        if column != 0 or not pair:
            return
        if item.checkState(0) == QtCore.Qt.Checked:
            if tuple(pair) not in self._viewed_pairs:
                self.review_tree.blockSignals(True)
                item.setCheckState(0, QtCore.Qt.Unchecked)
                self.review_tree.blockSignals(False)
                self.status.setText("Open this frame pair in 3D before marking it checked")
                return
            self.reviewed_frames.add(pair[1])
            item.setText(4, "Manually checked")
        else:
            self.reviewed_frames.discard(pair[1])
            item.setText(4, "Unchecked - inspect in 3D")
        self.stateChanged.emit()

    def next_unchecked(self):
        count = self.review_tree.topLevelItemCount()
        current = self.review_tree.currentItem()
        if current is not None and current.parent() is not None:
            current = current.parent()
        start = self.review_tree.indexOfTopLevelItem(current) if current is not None else -1
        for offset in range(1, count + 1):
            item = self.review_tree.topLevelItem((start + offset) % count)
            if item.checkState(0) != QtCore.Qt.Checked:
                self.review_tree.setCurrentItem(item)
                self.review_tree.scrollToItem(item)
                return

    def save_review_checklist(self):
        from .auto_lineage_io import save_review_receipt
        if not self.exported:
            return
        if self._opened_review and self.editor._has_unsaved_initializer_changes():
            QtWidgets.QMessageBox.information(self, "Save corrections first", "Save current cell and lineage corrections before recording the checklist.")
            return
        if self._opened_review and not self._confirm_saved_review_source():
            return
        try:
            result = save_review_receipt(self.exported[0], self.reviewed_frames,
                                         [self.review_tree.topLevelItem(i).data(0, QtCore.Qt.UserRole)[1]
                                          for i in range(self.review_tree.topLevelItemCount())])
            self._append_log(f"Human checklist saved: {result}")
            self.status.setText(f"Human checklist: {len(self.reviewed_frames)}/{self.review_tree.topLevelItemCount()} transitions checked")
        except (ValueError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self, "Review checklist not saved", str(exc))

    def _confirm_saved_review_source(self):
        """Save As may change the source; never stamp the old uncorrected CSV."""
        from .auto_lineage_io import load_selection
        current = {Path(path).resolve() for path in self.editor._gallery_csv_sources}
        if Path(self.exported[0]).resolve() in current:
            return True
        selected = choose_open_file(self, "Select the currently loaded, saved corrected lineage CSV",
                                    "auto_lineage_reviewed_csv", self.exported[0], "GT CSV (*.csv)")
        if not selected:
            return False
        path = Path(selected).resolve()
        if path not in current:
            QtWidgets.QMessageBox.warning(self, "Different annotation view", "Select the corrected CSV that is currently loaded in this dataset. Nothing was changed.")
            return False
        try:
            checked = load_selection([path], list(self.volume_paths), self.z_scale,
                                     self.scale_zyx, self.dataset_name)
            if checked.frames != self.prepared.frames:
                raise ValueError("The corrected CSV must cover the same selected frame range.")
        except (ValueError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot use corrected CSV", str(exc))
            return False
        self.exported = (path, self.exported[1])
        self._append_log(f"Human selected saved correction for subsequent review receipts: {path}")
        return True

    def _cancel_or_close(self):
        if self.running:
            self._thread.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.status.setText("Cancelling safely - waiting for the current solver step")
        else:
            self.close()

    def reject(self):
        if self.running:
            self._close_when_finished = True
            self._cancel_or_close()
            return
        super().reject()

    def closeEvent(self, event):
        if self.running:
            self._close_when_finished = True
            self._cancel_or_close()
            event.ignore()
        else:
            super().closeEvent(event)
