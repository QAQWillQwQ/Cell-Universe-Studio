"""CSV first video export: choose, review the match, export."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time

from PyQt5 import QtCore, QtGui, QtWidgets

from ..runtime.file_dialog_history import choose_directory, choose_open_file, choose_save_file
from ..runtime.output_storage import output_root
from ..ui.loading_indicators import LoadingIndicator
from .video_source import (
    QUALITY_PRESETS, RESOLUTIONS, export_worker_command, inspect_video_source,
    prepare_video_source, write_export_job,
)


class _Signals(QtCore.QObject):
    done = QtCore.pyqtSignal(int, object, str)


class _Inspect(QtCore.QRunnable):
    def __init__(self, token, path, settings, folder):
        super().__init__()
        self.token, self.path, self.settings, self.folder = token, path, settings, folder
        self.signals = _Signals()

    def run(self):
        class Snapshot:
            def __init__(self, values):
                self.values = values
            def value(self, key, default=None):
                return self.values.get(key, default)
        try:
            source = inspect_video_source(self.path, Snapshot(self.settings), self.folder)
            if len(source.matches) == 1:
                prepare_video_source(source, source.matches[0])
            self.signals.done.emit(self.token, source, "")
        except Exception as error:
            self.signals.done.emit(self.token, None, str(error))


class VideoExportPanel(QtWidgets.QWidget):
    def __init__(self, parent=None, *, settings=None):
        super().__init__(parent)
        self.settings = settings if settings is not None else QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        self.process = None
        self.source = None
        self.match = None
        self._token = 0
        self._workers = {}
        self._buffer = ""
        self._job_directory = None
        self._completed = False
        self._build_ui()

    def _build_ui(self):
        main = QtWidgets.QVBoxLayout(self)
        main.setContentsMargins(28, 22, 28, 22)
        main.setSpacing(14)
        title = QtWidgets.QLabel("Create a lineage video")
        font = title.font(); font.setPointSize(24); font.setBold(True); title.setFont(font)
        main.addWidget(title)
        main.addWidget(QtWidgets.QLabel("Choose one GT CSV. Studio finds its images and frames, then exports a four panel MP4 or animated GIF."))

        form = QtWidgets.QGroupBox()
        form.setObjectName("VideoExportFormSurface")
        layout = QtWidgets.QVBoxLayout(form)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        selection = QtWidgets.QHBoxLayout()
        self.choose_btn = QtWidgets.QPushButton("Choose GT CSV…")
        self.choose_btn.setMinimumHeight(42)
        self.choose_btn.clicked.connect(self.choose_csv)
        self.lineage_csv = QtWidgets.QLineEdit()
        self.lineage_csv.setReadOnly(True)
        self.lineage_csv.setPlaceholderText("Single frame or multi-frame GT CSV")
        selection.addWidget(self.choose_btn)
        selection.addWidget(self.lineage_csv, 1)
        layout.addLayout(selection)
        self.summary = QtWidgets.QLabel("1  Choose GT CSV    →    2  Check the matched dataset    →    3  Export movie")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.review = QtWidgets.QLabel()
        self.review.setWordWrap(True)
        self.review.hide()
        layout.addWidget(self.review)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Format"))
        self.file_format = QtWidgets.QComboBox()
        self.file_format.addItems(["MP4", "GIF"])
        row.addWidget(self.file_format)
        row.addWidget(QtWidgets.QLabel("Resolution"))
        self.quality = QtWidgets.QComboBox()
        for (width, height), label in RESOLUTIONS.items():
            self.quality.addItem(f"{label} · {width} × {height}", (width, height))
        row.addWidget(self.quality)
        row.addWidget(QtWidgets.QLabel("Quality"))
        self.encoding = QtWidgets.QComboBox()
        for label, (crf, colors) in QUALITY_PRESETS.items():
            self.encoding.addItem(label)
            self.encoding.setItemData(self.encoding.count() - 1,
                                      f"MP4: H.264 CRF {crf}  ·  GIF: up to {colors} colors per frame",
                                      QtCore.Qt.ToolTipRole)
        row.addWidget(self.encoding)
        row.addSpacing(18)
        row.addWidget(QtWidgets.QLabel("Dataset frames / second"))
        self.fps = QtWidgets.QSpinBox(); self.fps.setRange(1, 24); self.fps.setValue(4)
        row.addWidget(self.fps)
        self.duration = QtWidgets.QLabel()
        row.addWidget(self.duration)
        row.addStretch()
        layout.addLayout(row)
        self.fps.valueChanged.connect(self._duration)

        destination = QtWidgets.QHBoxLayout()
        destination.addWidget(QtWidgets.QLabel("Save to"))
        self.output_mp4 = QtWidgets.QLineEdit(str(output_root(self.settings) / "Videos" / "cell_showcase.mp4"))
        self.output_mp4.setPlaceholderText("Choose an export destination")
        self.destination_btn = QtWidgets.QPushButton("Choose…")
        self.destination_btn.clicked.connect(self.choose_output)
        destination.addWidget(self.output_mp4, 1)
        destination.addWidget(self.destination_btn)
        layout.addLayout(destination)

        self.options_btn = QtWidgets.QToolButton()
        self.options_btn.setText("Adjust images or frame range")
        self.options_btn.setCheckable(True)
        self.options_btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.options_btn.setArrowType(QtCore.Qt.RightArrow)
        layout.addWidget(self.options_btn)
        self.options = QtWidgets.QWidget()
        advanced = QtWidgets.QFormLayout(self.options)
        advanced.setContentsMargins(0, 0, 0, 0)
        self.tif_dir = QtWidgets.QLineEdit()
        self.tif_dir.setReadOnly(True)
        self.tif_dir.setPlaceholderText("Automatically matched from the GT CSV")
        tiff_row = QtWidgets.QHBoxLayout(); tiff_row.addWidget(self.tif_dir, 1)
        self.folder_btn = QtWidgets.QPushButton("Locate TIFF folder…")
        self.folder_btn.clicked.connect(self.choose_tiffs)
        tiff_row.addWidget(self.folder_btn)
        advanced.addRow("Original images", tiff_row)
        frames = QtWidgets.QHBoxLayout()
        self.first_frame = QtWidgets.QSpinBox(); self.last_frame = QtWidgets.QSpinBox()
        for spin in (self.first_frame, self.last_frame):
            spin.setRange(0, 999999); spin.setValue(1); spin.valueChanged.connect(self._duration)
        frames.addWidget(self.first_frame); frames.addWidget(QtWidgets.QLabel("to")); frames.addWidget(self.last_frame)
        self.rotate = QtWidgets.QCheckBox("Slow 3D rotation"); self.rotate.setChecked(True)
        frames.addWidget(self.rotate); frames.addStretch()
        advanced.addRow("Frames", frames)
        self.options.hide()
        self.options_btn.toggled.connect(lambda shown: (self.options.setVisible(shown), self.options_btn.setArrowType(QtCore.Qt.DownArrow if shown else QtCore.Qt.RightArrow)))
        layout.addWidget(self.options)
        main.addWidget(form)
        self.form = form

        actions = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("Export MP4")
        self.file_format.currentTextChanged.connect(self._format_changed)
        self.run_btn.setMinimumHeight(42); self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self.run_export)
        self.stop_btn = QtWidgets.QPushButton("Cancel export"); self.stop_btn.hide()
        self.stop_btn.clicked.connect(self.stop_export)
        self.open_btn = QtWidgets.QPushButton("Open video"); self.open_btn.hide()
        self.open_btn.clicked.connect(self.open_video)
        actions.addWidget(self.run_btn); actions.addWidget(self.stop_btn); actions.addWidget(self.open_btn); actions.addStretch()
        self.status = QtWidgets.QLabel("Ready when you are")
        actions.addWidget(self.status)
        main.addLayout(actions)
        self.export_loading = LoadingIndicator(self, compact=True)
        self.export_loading.hide(); main.addWidget(self.export_loading)

        self.preview_stack = QtWidgets.QStackedWidget()
        standby = QtWidgets.QLabel("Preview appears here after export")
        standby.setObjectName("VideoExportOutputSurface")
        standby.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_stack.addWidget(standby)
        self.preview = QtWidgets.QLabel()
        self.preview.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.preview_stack.addWidget(self.preview)
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_stack.setMinimumSize(480, 230)
        main.addWidget(self.preview_stack, 1)
        self.details = QtWidgets.QToolButton(); self.details.setText("Export details"); self.details.setCheckable(True)
        main.addWidget(self.details)
        self.log = QtWidgets.QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(500)
        self.log.setMaximumHeight(150); self.log.hide()
        self.details.toggled.connect(self.log.setVisible); main.addWidget(self.log)
        self.timer = QtCore.QTimer(self); self.timer.setInterval(500)
        self.timer.timeout.connect(self._elapsed)

    def choose_csv(self):
        path = choose_open_file(self, "Choose GT CSV for video", "video_export_csv", self.lineage_csv.text(), "GT CSV (*.csv)")
        if path:
            self.lineage_csv.setText(path)
            self.tif_dir.clear()
            self.inspect_source()

    def choose_tiffs(self):
        path = choose_directory(self, "Locate original TIFF frames", "video_export_folder", self.tif_dir.text())
        if path:
            self.tif_dir.setText(path)
            self.inspect_source(path)

    def inspect_source(self, folder=None):
        self._token += 1
        self.source = self.match = None
        self.run_btn.setEnabled(False)
        self.summary.setText("Reading GT frames and matching the original images…")
        self.review.hide()
        self.export_loading.show(); self.export_loading.setLabelText("Matching dataset…")
        self.export_loading.setRange(0, 0); self.export_loading.setBusy(True)
        values = {key: self.settings.value(key) for key in self.settings.allKeys()}
        worker = _Inspect(self._token, self.lineage_csv.text(), values, folder)
        worker.signals.done.connect(self._inspected)
        self._workers[self._token] = worker
        QtCore.QThreadPool.globalInstance().start(worker)

    def _inspected(self, token, source, error):
        self._workers.pop(token, None)
        if token != self._token:
            return
        self.export_loading.setBusy(False); self.export_loading.hide()
        if error:
            self.summary.setText(error)
            self.options_btn.setChecked(True)
            return
        self.source = source
        if len(source.matches) != 1:
            message = "No matching image folder was found." if not source.matches else "Several image folders match; choose the correct acquisition."
            self.summary.setText(message + " Locate the original TIFF folder below.")
            self.options_btn.setChecked(True)
            return
        self.match = source.matches[0]
        self.tif_dir.setText(str(self.match.source_path))
        start, end = source.selection.frames[0], source.selection.frames[-1]
        for spin, value in ((self.first_frame, start), (self.last_frame, end)):
            spin.setRange(start, end); spin.setValue(value)
        self.summary.setText(f"{source.selection.dataset_name}  ·  Frames {start}–{end}  ·  {len(source.selection.frames)} frames\nImages: {self.match.source_path}")
        self.review.setText("This CSV is marked Needs Review. The video will show this status; review the lineage before presenting it as verified GT.")
        self.review.setVisible(source.needs_review)
        self.output_mp4.setText(str(Path(self.output_mp4.text()).parent / f"{source.selection.dataset_name}_f{start}-{end}_lineage.{self.file_format.currentText().lower()}"))
        self.run_btn.setEnabled(True); self.status.setText("Dataset matched")
        self._duration()

    def _duration(self):
        if hasattr(self, "last_frame"):
            seconds = max(0, self.last_frame.value() - self.first_frame.value() + 1) / self.fps.value()
            self.duration.setText(f"≈ {seconds:.1f} s video")

    def _format_changed(self, name):
        path = self.output_mp4.text().strip()
        if path and Path(path).name:
            self.output_mp4.setText(str(Path(path).with_suffix("." + name.lower())))
        self.run_btn.setText("Export " + name)

    def choose_output(self):
        name = self.file_format.currentText()
        suffix = "." + name.lower()
        path = choose_save_file(self, "Save lineage video", "video_export_output", self.output_mp4.text(), f"{name} (*{suffix})")
        if path:
            self.output_mp4.setText(path if path.lower().endswith(suffix) else path + suffix)

    def run_export(self):
        if self.process is not None:
            return
        if self.source is None or self.match is None:
            QtWidgets.QMessageBox.warning(self, "Choose GT CSV", "Choose a GT CSV and match its original TIFF folder first.")
            return
        if self.first_frame.value() > self.last_frame.value():
            QtWidgets.QMessageBox.warning(self, "Frame range", "The first frame must not be later than the last frame.")
            return
        output = Path(self.output_mp4.text()).expanduser()
        if not self.output_mp4.text().strip() or output.suffix.lower() != "." + self.file_format.currentText().lower():
            QtWidgets.QMessageBox.warning(self, "Video destination", f"Choose a .{self.file_format.currentText().lower()} filename before exporting.")
            return
        overwrite = output.exists()
        if overwrite and QtWidgets.QMessageBox.question(self, "Replace video?", f"Replace this video after the new export succeeds?\n{output}", QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
            return
        self._job_directory = tempfile.TemporaryDirectory(prefix="studio-video-")
        job = Path(self._job_directory.name) / "job.json"
        self._cancel_file = Path(self._job_directory.name) / "cancel"
        width, height = self.quality.currentData()
        try:
            write_export_job(job, self.source, self.match, output=str(output), width=width, height=height,
                             quality=self.encoding.currentText(), data_fps=self.fps.value(), rotate=self.rotate.isChecked(), overwrite=overwrite,
                             cancel_file=str(self._cancel_file),
                             first_frame=self.first_frame.value(), last_frame=self.last_frame.value())
        except Exception as error:
            self._job_directory.cleanup(); self._job_directory = None
            QtWidgets.QMessageBox.warning(self, "Could not export", str(error))
            return
        self.log.clear(); self._buffer = ""; self._completed = False
        self._output = output; self._started = time.monotonic(); self._stage = "Starting export"
        self.open_btn.hide()
        process = QtCore.QProcess(self); self.process = process
        command = export_worker_command(["--job", str(job)])
        process.setProgram(command[0]); process.setArguments(command[1:])
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(self._read_output)
        process.finished.connect(self._finished)
        process.errorOccurred.connect(self._error)
        self.form.setEnabled(False); self.run_btn.setEnabled(False); self.stop_btn.show()
        self.export_loading.setRange(0, 0); self.export_loading.setLabelText("Rendering video…")
        self.export_loading.setBusy(True); self.export_loading.show()
        self.timer.start(); process.start()

    def _elapsed(self):
        self.status.setText(f"{self._stage}  ·  {time.monotonic() - self._started:.0f} s")

    def _read_output(self):
        if self.process is None:
            return
        self._buffer += bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self.log.appendPlainText(line)
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("event") == "progress":
                self._stage = f"Frame {event['frame']} · {event['completed']}/{event['total']}"
                self.export_loading.setRange(0, event["total"])
                self.export_loading.setValue(event["completed"])
            elif event.get("event") == "complete":
                self._completed = True
            elif event.get("event") == "error":
                self._stage = event["message"]

    def _finished(self, code, _status):
        self._read_output()
        successful = code == 0 and self._completed
        self.timer.stop(); self.export_loading.setBusy(False); self.export_loading.hide()
        self.form.setEnabled(True); self.run_btn.setEnabled(self.match is not None); self.stop_btn.hide()
        self.status.setText(f"Export complete · {time.monotonic() - self._started:.1f} s" if successful else "Export stopped — see details")
        if successful:
            self.open_btn.show()
            self._preview_pixmap = QtGui.QPixmap(str(self._output.with_suffix(".gif.preview.jpg" if self._output.suffix.lower() == ".gif" else ".preview.jpg")))
            self._update_preview()
        else:
            self.details.setChecked(True)
        if self.process is not None:
            self.process.deleteLater(); self.process = None
        if self._job_directory is not None:
            self._job_directory.cleanup(); self._job_directory = None

    def _error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.log.appendPlainText(self.process.errorString())
            self._finished(1, QtCore.QProcess.CrashExit)

    def stop_export(self):
        if self.process is not None:
            self._stage = "Cancelling"
            # A shared marker works on Windows as well as macOS. The worker
            # cleans its partial movie before it exits.
            self._cancel_file.touch()

    def prepare_for_application_close(self):
        if self.process is None:
            return True
        answer = QtWidgets.QMessageBox.question(
            self, "Export in progress", "Cancel the video export and close Studio?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
        if answer != QtWidgets.QMessageBox.Yes:
            return False
        self.stop_export()
        process = self.process
        if process is not None:
            process.waitForFinished(3000)
        return self.process is None

    def open_video(self):
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self._output)))

    def _update_preview(self):
        if hasattr(self, "_preview_pixmap") and not self._preview_pixmap.isNull():
            self.preview_stack.setCurrentWidget(self.preview)
            self.preview.setPixmap(self._preview_pixmap.scaled(self.preview.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_preview()
