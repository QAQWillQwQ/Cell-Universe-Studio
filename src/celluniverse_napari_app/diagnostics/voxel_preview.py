"""Show the starting frame's calibration while the Run form is still editable."""
from pathlib import Path
import math

from PyQt5 import QtCore, QtWidgets


class _Result(QtCore.QObject):
    ready = QtCore.pyqtSignal(object, object, str)


class _ReadCalibration(QtCore.QRunnable):
    def __init__(self, inputs):
        super().__init__()
        self.inputs = inputs
        self.result = _Result()

    def run(self):
        folder, frame, csv, ratio = self.inputs
        try:
            from ..runtime.assisted_csv_start import run_voxel_calibration
            from ..runtime.tiff_sequence_inputs import discover_frames
            image = discover_frames(Path(folder), frame, frame)[frame]
            calibration = run_voxel_calibration(image, frame, csv or None, ratio)
        except Exception as exc:
            self.result.ready.emit(self.inputs, {}, str(exc))
        else:
            self.result.ready.emit(self.inputs, calibration, "")


class VoxelPreview(QtWidgets.QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWordWrap(True)
        self.setTextFormat(QtCore.Qt.PlainText)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self._start_read)
        self.inputs = None
        self.job = None
        self.set_inputs("", 1, "")

    def set_inputs(self, folder, frame, csv, ratio=""):
        self.inputs = (folder, frame, csv, ratio) if folder else None
        self.setText("Reading voxel sizes…" if folder else "Choose the input TIFF folder.")
        if folder:
            self.timer.start()
        else:
            self.timer.stop()

    def _start_read(self):
        if self.job is None and self.inputs is not None:
            self.job = _ReadCalibration(self.inputs)
            self.job.result.ready.connect(self._read_finished)
            QtCore.QThreadPool.globalInstance().start(self.job)

    @QtCore.pyqtSlot(object, object, str)
    def _read_finished(self, inputs, calibration, error):
        self.job = None
        if inputs != self.inputs:
            if not self.timer.isActive():
                self._start_read()
            return
        if error:
            self.setText(error)
        else:
            self._show_calibration(calibration)

    def show_recorded(self, calibration):
        self.timer.stop()
        self.inputs = None
        self._show_calibration(calibration)

    def _show_calibration(self, calibration):
        sizes = calibration.get("voxel_spacing_xyz")
        ratio = calibration.get("voxel_ratio_xyz")
        if not sizes and not ratio:
            self.setText("No confirmed voxel sizes. The algorithm uses the selected workflow's scale.")
            return
        try:
            x, y, z = map(float, sizes or ratio)
            if not all(math.isfinite(v) and v > 0 for v in (x, y, z)):
                raise ValueError()
        except (ValueError, TypeError):
            self.setText("The recorded voxel calibration is invalid. Check the acquisition settings.")
            return
        if sizes:
            source = calibration.get("voxel_calibration_source", "")
            self.setText(f"X {x:g}  ·  Y {y:g}  ·  Z {z:g} µm  ({source})")
        else:
            self.setText(f"X:Y:Z = {x:g}:{y:g}:{z:g} (relative). Physical size in µm is unknown.")
