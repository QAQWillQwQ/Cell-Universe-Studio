from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets

from ..runtime.file_dialog_history import choose_directory, choose_open_file, choose_save_file
from ..ui.liquid_glass import paint_liquid_glass, widget_uses_dark_glass
from ..ui.loading_indicators import LoadingIndicator, OrbProgressDialog
from ..ui.native_glass import (
    apply_macos_vibrancy,
    remove_macos_vibrancy,
    system_uses_dark_appearance,
)
from ..runtime.output_storage import (
    STORAGE_REVISION_SETTING,
    StoredOutput,
    delete_stored_output,
    human_size,
    output_root,
    scan_outputs,
    set_output_root,
)
from ..ui.theme import apply_theme
from ..ui.visual_style import (
    VISUAL_STYLE_SETTING, apply_visual_style, fancy_effects_enabled,
    normalize_visual_style, visual_style_controller,
)
from ..ui.ui_activity import ui_activity_monitor
from .workspace_process import (
    cancel_workspace_reservation,
    following_workspace_number,
    reserve_workspace,
)
from ..runtime import paths
from ..ui.visual_shell import PageGlassController, SharedWorkspaceSurface


PROJECT_ROOT = paths.project_root()
NEXT_WORKSPACE_NUMBER_KEY = "multi_window/next_workspace_number"
# Keep the experimental implementation, but neither navigation nor old page
# callbacks may initialize Chromium in the scientific editor process.
ARCHIVED_PAGE_KEYS = frozenset({"webgl_tracks"})
SHOWCASE_SCRIPT = paths.cpp_root() / "scripts/build_embryo_showcase_mp4.py"
DEFAULT_TIF_DIR = paths.output_root() / "Visualization" / "ALL_1~171_VISUAL_TIF"
DEFAULT_LINEAGE_CSV = (
    paths.output_root()
    / "✅C.elegans_developing embryo_CorrectOutput 11.76G"
    / "Yiding_Embryo_1~171_FinalLineageTree.csv"
)
DEFAULT_GT_CSV = paths.cpp_root() / "config/embryo/ground_truth/embryo_FixedGroundTruth.csv"
DEFAULT_VIDEO_OUTPUT = (
    output_root() / "Videos" / "cell_showcase.mp4"
)


class VideoExportPanel(QtWidgets.QWidget):
    """Small GUI wrapper around the existing OpenCV showcase script."""

    def __init__(self, parent: QtWidgets.QWidget | None = None, *, settings: QtCore.QSettings | None = None) -> None:
        super().__init__(parent)
        self.settings = settings if settings is not None else QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        self.process: QtCore.QProcess | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        main = QtWidgets.QVBoxLayout(self)

        form_box = QtWidgets.QGroupBox("Showcase MP4 export")
        form_box.setObjectName("VideoExportFormSurface")
        form = QtWidgets.QFormLayout(form_box)
        self.tif_dir = self._input_path_line("tif_dir", DEFAULT_TIF_DIR, folder=True)
        self.lineage_csv = self._input_path_line("lineage_csv", DEFAULT_LINEAGE_CSV)
        self.gt_csv = self._input_path_line("gt_csv", DEFAULT_GT_CSV)
        destination = str(self.settings.value("video_export/output_mp4", "") or "").strip()
        self.output_mp4 = self._path_line(Path(destination).expanduser() if destination else output_root(self.settings) / "Videos" / "cell_showcase.mp4")
        self.tif_dir.setPlaceholderText("Choose the TIFF folder you want to export")
        self.lineage_csv.setPlaceholderText("Choose your multi-frame lineage CSV")
        self.gt_csv.setPlaceholderText("Choose the GT CSV used for this showcase export")
        self.output_mp4.setPlaceholderText("Choose where to save the exported MP4")
        form.addRow("tif folder", self._path_picker(self.tif_dir, folder=True))
        form.addRow("lineage csv", self._path_picker(self.lineage_csv))
        form.addRow("fixed GT csv", self._path_picker(self.gt_csv))
        form.addRow("output mp4", self._path_picker(self.output_mp4, save=True))

        frame_row = QtWidgets.QHBoxLayout()
        self.first_frame = self._spin(0, 9999, self._stored_frame("first_frame", 1))
        # A fresh user has not selected the historical 171-frame embryo demo.
        legacy_demo = self.tif_dir.text() == str(DEFAULT_TIF_DIR) and self.lineage_csv.text() == str(DEFAULT_LINEAGE_CSV)
        initial_last = 171 if legacy_demo else 1
        self.last_frame = self._spin(0, 9999, self._stored_frame("last_frame", initial_last))
        self.display_last_frame = self._spin(0, 9999, self._stored_frame("display_last_frame", initial_last))
        frame_row.addWidget(QtWidgets.QLabel("first"))
        frame_row.addWidget(self.first_frame)
        frame_row.addWidget(QtWidgets.QLabel("last"))
        frame_row.addWidget(self.last_frame)
        frame_row.addWidget(QtWidgets.QLabel("display last"))
        frame_row.addWidget(self.display_last_frame)
        form.addRow("frames", frame_row)

        render_row = QtWidgets.QHBoxLayout()
        self.fps = self._double_spin(0.1, 120.0, 4.0, 1.0)
        self.width = self._spin(320, 8192, 3840)
        self.height = self._spin(240, 8192, 2160)
        self.png_only = QtWidgets.QCheckBox("PNG only")
        self.keep_frames = QtWidgets.QCheckBox("keep PNG frames")
        self.keep_frames.setChecked(True)
        render_row.addWidget(QtWidgets.QLabel("fps"))
        render_row.addWidget(self.fps)
        render_row.addWidget(QtWidgets.QLabel("width"))
        render_row.addWidget(self.width)
        render_row.addWidget(QtWidgets.QLabel("height"))
        render_row.addWidget(self.height)
        render_row.addWidget(self.png_only)
        render_row.addWidget(self.keep_frames)
        form.addRow("render", render_row)

        tuning_row = QtWidgets.QHBoxLayout()
        self.review_scale = self._double_spin(0.5, 6.0, 2.0, 0.25)
        self.ring_opacity = self._double_spin(0.05, 1.0, 0.82, 0.05)
        self.disable_rotation = QtWidgets.QCheckBox("disable 3D rotation")
        tuning_row.addWidget(QtWidgets.QLabel("review scale"))
        tuning_row.addWidget(self.review_scale)
        tuning_row.addWidget(QtWidgets.QLabel("ring opacity"))
        tuning_row.addWidget(self.ring_opacity)
        tuning_row.addWidget(self.disable_rotation)
        form.addRow("visual style", tuning_row)

        main.addWidget(form_box)

        output_surface = QtWidgets.QFrame()
        output_surface.setObjectName("VideoExportOutputSurface")
        output_layout = QtWidgets.QVBoxLayout(output_surface)
        output_layout.setContentsMargins(12, 10, 12, 12)
        buttons = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("Run export")
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.run_btn.clicked.connect(self.run_export)
        self.stop_btn.clicked.connect(self.stop_export)
        buttons.addWidget(self.run_btn)
        buttons.addWidget(self.stop_btn)
        buttons.addStretch(1)
        output_layout.addLayout(buttons)

        self.export_loading = LoadingIndicator(output_surface, compact=True)
        self.export_loading.setLabelText("Exporting video…")
        output_layout.addWidget(self.export_loading)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(4000)
        output_layout.addWidget(self.log, 1)
        main.addWidget(output_surface, 1)

    def _input_path_line(self, key: str, default: Path, *, folder: bool = False) -> QtWidgets.QLineEdit:
        setting = "video_export/" + key
        if self.settings.contains(setting):
            saved = str(self.settings.value(setting, "") or "").strip()
            # Keep a user's choice visible even while their drive is offline.
            return self._path_line(Path(saved).expanduser() if saved else None)
        existing = default.is_dir() if folder else default.is_file()
        return self._path_line(default if existing else None)

    def _stored_frame(self, key: str, default: int) -> int:
        try:
            return max(0, min(9999, int(self.settings.value("video_export/" + key, default))))
        except (TypeError, ValueError):
            return default

    def _path_line(self, path: Path | None) -> QtWidgets.QLineEdit:
        line = QtWidgets.QLineEdit(str(path) if path is not None else "")
        line.setMinimumWidth(520)
        return line

    def _path_picker(
        self,
        line: QtWidgets.QLineEdit,
        *,
        folder: bool = False,
        save: bool = False,
    ) -> QtWidgets.QWidget:
        box = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        button = QtWidgets.QPushButton("Browse")

        def choose() -> None:
            current = line.text()
            if folder:
                path = choose_directory(self, "Choose folder", "video_export_folder", current)
            elif save:
                path = choose_save_file(
                    self,
                    "Choose output",
                    "video_export_output",
                    current,
                    "MP4 files (*.mp4)",
                )
            else:
                path = choose_open_file(
                    self,
                    "Choose file",
                    "video_export_csv",
                    current,
                    "CSV files (*.csv);;All files (*)",
                )
            if path:
                line.setText(path)

        button.clicked.connect(choose)
        layout.addWidget(line, 1)
        layout.addWidget(button)
        return box

    def _spin(self, low: int, high: int, value: int) -> QtWidgets.QSpinBox:
        spin = QtWidgets.QSpinBox()
        spin.setRange(low, high)
        spin.setValue(value)
        return spin

    def _double_spin(self, low: float, high: float, value: float, step: float) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(3)
        spin.setSingleStep(step)
        spin.setValue(value)
        return spin

    def build_command(self) -> list[str]:
        from ..runtime.portable_config import discover_ml_python
        command = [
            str(discover_ml_python()) if getattr(sys, "frozen", False) else sys.executable,
            "-u",
            str(SHOWCASE_SCRIPT),
            "--tif-dir",
            self.tif_dir.text(),
            "--lineage-csv",
            self.lineage_csv.text(),
            "--gt",
            self.gt_csv.text(),
            "--output",
            self.output_mp4.text(),
            "--first-frame",
            str(self.first_frame.value()),
            "--last-frame",
            str(self.last_frame.value()),
            "--display-last-frame",
            str(self.display_last_frame.value()),
            "--fps",
            str(self.fps.value()),
            "--width",
            str(self.width.value()),
            "--height",
            str(self.height.value()),
            "--review-render-scale",
            str(self.review_scale.value()),
            "--review-ring-opacity",
            str(self.ring_opacity.value()),
        ]
        if self.png_only.isChecked():
            command.append("--png-only")
        if self.keep_frames.isChecked():
            command.append("--keep-frames")
        if self.disable_rotation.isChecked():
            command.append("--disable-3d-rotation")
        return command

    def run_export(self) -> None:
        if self.process is not None:
            return
        missing = []
        for label, field, folder in (("TIFF folder", self.tif_dir, True), ("lineage CSV", self.lineage_csv, False), ("GT CSV", self.gt_csv, False)):
            text = field.text().strip()
            candidate = Path(text).expanduser() if text else None
            if candidate is None or not (candidate.is_dir() if folder else candidate.is_file()):
                missing.append(label)
        if not self.output_mp4.text().strip():
            missing.append("output MP4")
        if missing:
            QtWidgets.QMessageBox.warning(self, "Choose export files", "Choose valid paths before exporting:\n" + "\n".join(missing))
            return
        if not SHOWCASE_SCRIPT.is_file():
            QtWidgets.QMessageBox.critical(self, "Missing script", f"Cannot find:\n{SHOWCASE_SCRIPT}")
            return
        for key in ("tif_dir", "lineage_csv", "gt_csv", "output_mp4"):
            self.settings.setValue("video_export/" + key, getattr(self, key).text().strip())
        for key in ("first_frame", "last_frame", "display_last_frame"):
            self.settings.setValue("video_export/" + key, getattr(self, key).value())
        self.settings.sync()
        command = self.build_command()
        self.log.appendPlainText("$ " + " ".join(command))
        self.process = QtCore.QProcess(self)
        self.process.setProgram(command[0])
        self.process.setArguments(command[1:])
        self.process.setWorkingDirectory(str(PROJECT_ROOT))
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read_process_output)
        self.process.finished.connect(self._process_finished)
        self.process.errorOccurred.connect(self._process_error)
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.export_loading.setRange(0, 0)
        self.export_loading.setBusy(True)
        self.process.start()

    def stop_export(self) -> None:
        if self.process is None:
            return
        self.log.appendPlainText("[APP] stopping export process")
        self.export_loading.setLabelText("Stopping export…")
        self.process.terminate()
        QtCore.QTimer.singleShot(3000, self._force_kill_if_running)

    def _force_kill_if_running(self) -> None:
        if self.process is not None and self.process.state() != QtCore.QProcess.NotRunning:
            self.process.kill()

    def _read_process_output(self) -> None:
        if self.process is None:
            return
        text = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if text:
            self.log.appendPlainText(text.rstrip())
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def _process_finished(self, exit_code: int, status: QtCore.QProcess.ExitStatus) -> None:
        if self.process is not None:
            self._read_process_output()
        self.log.appendPlainText(f"[APP] export finished exit={exit_code} status={status}")
        self.process = None
        self.export_loading.setBusy(False)
        self.export_loading.setLabelText("Exporting video…")
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def _process_error(self, error) -> None:
        if error != QtCore.QProcess.FailedToStart:
            return  # A running process still finishes through the normal slot.
        details = self.process.errorString() if self.process is not None else "Could not start export"
        self.log.appendPlainText(f"[APP] export failed to start: {details}")
        self.process = None
        self.export_loading.setBusy(False)
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)


class HomePage(QtWidgets.QWidget):
    def __init__(
        self,
        open_page,
        settings: QtCore.QSettings,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._open_page = open_page
        self.settings = settings
        self._storage_records: dict[str, StoredOutput] = {}
        self._storage_revision: int | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        outer_layout = QtWidgets.QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("HomeScrollArea")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        contents = QtWidgets.QWidget()
        contents.setObjectName("HomeContents")
        layout = QtWidgets.QVBoxLayout(contents)
        layout.setContentsMargins(42, 36, 42, 42)
        layout.setSpacing(24)

        title = QtWidgets.QLabel("Cell Universe Studio")
        title.setObjectName("HomeTitle")
        title_shadow = QtWidgets.QGraphicsDropShadowEffect(title)
        title_shadow.setBlurRadius(18.0)
        title_shadow.setOffset(0.0, 2.0)
        title_shadow.setColor(QtGui.QColor(0, 0, 0, 210))
        title.setGraphicsEffect(title_shadow)
        subtitle = QtWidgets.QLabel(
            "Local tools for building initial cell states, monitoring algorithm output, and exporting embryo review media."
        )
        subtitle.setObjectName("HomeSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        card_grid = QtWidgets.QGridLayout()
        card_grid.setHorizontalSpacing(18)
        card_grid.setVerticalSpacing(18)
        card_grid.addWidget(
            self._card(
                "Cell Initializer",
                "Open one TIFF frame, run Cell Lumen detection, edit 3D ellipsoid cells, and save Initial_frame.csv.",
                "Open Cell Initializer",
                "initializer",
            ),
            0,
            0,
        )
        card_grid.addWidget(
            self._card(
                "Algorithm Monitor",
                "Watch a running CellUniverse output folder, render the newest frame first, and inspect prediction outlines with GT centers.",
                "Open Algorithm Monitor",
                "monitor",
            ),
            0,
            1,
        )
        card_grid.addWidget(
            self._card(
                "Showcase Video Export",
                "Create MP4 review videos from existing TIFF stacks, lineage CSV files, and fixed ground truth data.",
                "Open Video Export",
                "video",
            ),
            1,
            0,
            1,
            2,
        )
        layout.addLayout(card_grid)
        layout.addWidget(self._storage_panel())
        layout.addStretch(1)
        scroll.setWidget(contents)
        outer_layout.addWidget(scroll)

    def _storage_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QFrame()
        panel.setObjectName("StorageManagerCard")
        panel_layout = QtWidgets.QVBoxLayout(panel)
        panel_layout.setContentsMargins(24, 20, 24, 22)
        panel_layout.setSpacing(12)

        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Generated files")
        title.setObjectName("HomeCardTitle")
        self.storage_summary = QtWidgets.QLabel("Checking saved output...")
        self.storage_summary.setObjectName("StorageSummary")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.storage_summary)
        panel_layout.addLayout(header)

        description = QtWidgets.QLabel(
            "Review Cell Lumen and FineShape results, see disk usage, or remove output you no longer need."
        )
        description.setObjectName("HomeCardBody")
        description.setWordWrap(True)
        panel_layout.addWidget(description)

        location_row = QtWidgets.QHBoxLayout()
        location_label = QtWidgets.QLabel("Save location")
        location_label.setObjectName("StorageFieldLabel")
        self.storage_path = QtWidgets.QLineEdit(str(output_root(self.settings)))
        self.storage_path.setObjectName("StoragePath")
        self.storage_path.setReadOnly(True)
        self.storage_path.setCursorPosition(0)
        self.reveal_storage_button = QtWidgets.QPushButton("Show folder")
        self.reveal_storage_button.clicked.connect(self.reveal_storage)
        self.change_storage_button = QtWidgets.QPushButton("Change folder")
        self.change_storage_button.clicked.connect(self.change_storage_folder)
        refresh_button = QtWidgets.QPushButton("Refresh")
        refresh_button.clicked.connect(lambda: self.refresh_storage(force=True))
        location_row.addWidget(location_label)
        location_row.addWidget(self.storage_path, 1)
        location_row.addWidget(self.reveal_storage_button)
        location_row.addWidget(self.change_storage_button)
        location_row.addWidget(refresh_button)
        panel_layout.addLayout(location_row)

        self.storage_table = QtWidgets.QTreeWidget()
        self.storage_table.setObjectName("StorageOutputTable")
        self.storage_table.setHeaderLabels(
            ("Result", "Dataset", "Frame", "Type", "YAML", "Size", "Location")
        )
        self.storage_table.setRootIsDecorated(False)
        self.storage_table.setAlternatingRowColors(True)
        self.storage_table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.storage_table.setMinimumHeight(170)
        self.storage_table.setSortingEnabled(True)
        self.storage_table.itemSelectionChanged.connect(self._sync_storage_actions)
        self.storage_table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.storage_table.customContextMenuRequested.connect(self._storage_context_menu)
        self.storage_table.itemDoubleClicked.connect(
            lambda _item, _column: self.reveal_selected_output()
        )
        header_view = self.storage_table.header()
        header_view.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for column in range(1, 7):
            header_view.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeToContents)
        panel_layout.addWidget(self.storage_table)

        actions = QtWidgets.QHBoxLayout()
        self.storage_note = QtWidgets.QLabel(
            "Old output is shown as Legacy. Nothing is moved or deleted automatically."
        )
        self.storage_note.setObjectName("StorageNote")
        self.open_selected_output_button = QtWidgets.QPushButton("Show selected")
        self.open_selected_output_button.clicked.connect(self.reveal_selected_output)
        self.delete_selected_output_button = QtWidgets.QPushButton("Delete selected")
        self.delete_selected_output_button.setObjectName("DestructiveButton")
        self.delete_selected_output_button.clicked.connect(self.delete_selected_outputs)
        actions.addWidget(self.storage_note, 1)
        actions.addWidget(self.open_selected_output_button)
        actions.addWidget(self.delete_selected_output_button)
        panel_layout.addLayout(actions)
        self._sync_storage_actions()
        return panel

    def refresh_storage(self, *, force: bool = True) -> None:
        revision = int(self.settings.value(STORAGE_REVISION_SETTING, 0) or 0)
        if not force and self._storage_revision == revision:
            return
        self.storage_path.setText(str(output_root(self.settings)))
        self.storage_path.setCursorPosition(0)
        records = scan_outputs(self.settings)
        self._storage_records = {str(record.path): record for record in records}
        self.storage_table.setSortingEnabled(False)
        self.storage_table.clear()
        for record in records:
            item = QtWidgets.QTreeWidgetItem(
                (
                    record.name,
                    record.dataset,
                    record.frame,
                    record.output_type.replace("_", " "),
                    record.config_name,
                    human_size(record.size_bytes),
                    record.location,
                )
            )
            item.setData(0, QtCore.Qt.UserRole, str(record.path))
            item.setTextAlignment(2, QtCore.Qt.AlignCenter)
            item.setTextAlignment(5, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            item.setToolTip(0, str(record.path))
            self.storage_table.addTopLevelItem(item)
        self.storage_table.setSortingEnabled(True)
        total = sum(record.size_bytes for record in records)
        managed = sum(1 for record in records if record.location == "Managed")
        legacy = len(records) - managed
        self.storage_summary.setText(
            f"{human_size(total)} used · {managed} saved result{'s' if managed != 1 else ''}"
            + (f" · {legacy} legacy item{'s' if legacy != 1 else ''}" if legacy else "")
        )
        if not records:
            empty = QtWidgets.QTreeWidgetItem(
                ("No generated files yet", "", "", "", "", "", "")
            )
            empty.setDisabled(True)
            self.storage_table.addTopLevelItem(empty)
        self._storage_revision = revision
        self._sync_storage_actions()

    def _selected_storage_records(self) -> list[StoredOutput]:
        selected: list[StoredOutput] = []
        for item in self.storage_table.selectedItems():
            path = str(item.data(0, QtCore.Qt.UserRole) or "")
            record = self._storage_records.get(path)
            if record is not None:
                selected.append(record)
        return selected

    def _sync_storage_actions(self) -> None:
        selected = bool(self._selected_storage_records()) if hasattr(self, "storage_table") else False
        if hasattr(self, "open_selected_output_button"):
            self.open_selected_output_button.setEnabled(selected)
        if hasattr(self, "delete_selected_output_button"):
            self.delete_selected_output_button.setEnabled(selected)

    def reveal_storage(self) -> None:
        root = output_root(self.settings)
        root.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(root)))

    def _storage_context_menu(self, position) -> None:
        """Right click a selection of results to open them together.

        A diagnostic report and the fine shape result it was written against
        are two halves of one frame, so opening several at once is the normal
        case. Both kinds record the TIFF they came from, which is what lets
        this jump straight to the right frame.
        """

        try:
            records = self._selected_storage_records()
        except Exception:
            import traceback

            traceback.print_exc()
            return
        menu = QtWidgets.QMenu(self.storage_table)
        if not records:
            hint = menu.addAction("Select one or more results first")
            hint.setEnabled(False)
            menu.exec_(self.storage_table.viewport().mapToGlobal(position))
            return
        count = len(records)
        visualise = menu.addAction(
            f"Import {count} file{'s' if count != 1 else ''} to visualize"
        )
        visualise.triggered.connect(lambda: self._import_records_to_viewer(records))
        menu.addSeparator()
        menu.addAction("Show in Finder").triggered.connect(self.reveal_selected_output)
        menu.addAction("Delete selected").triggered.connect(self.delete_selected_outputs)
        menu.exec_(self.storage_table.viewport().mapToGlobal(position))

    def _import_records_to_viewer(self, records) -> None:
        """Hand the chosen results to the Cell Initializer.

        Wrapped end to end because this runs as a Qt slot, and on macOS an
        unhandled exception in a slot takes the whole process down rather than
        surfacing. It did exactly that when this called open_page instead of
        _open_page: the app just vanished with no dialog at all.
        """

        try:
            page = self._open_page("initializer")
            importer = getattr(page, "import_generated_files", None)
            if not callable(importer):
                QtWidgets.QMessageBox.warning(
                    self, "Cannot import", "The Cell Initializer is unavailable."
                )
                return
            importer([record.path for record in records])
        except Exception as exc:
            import traceback

            traceback.print_exc()
            QtWidgets.QMessageBox.critical(
                self,
                "Import failed",
                f"The selected results could not be opened.\n\n{exc}",
            )

    def reveal_selected_output(self) -> None:
        records = self._selected_storage_records()
        if not records:
            return
        path = records[0].path
        # Reveal and highlight the file itself. Opening the parent folder left
        # the user to find one report among many by name.
        if sys.platform == "darwin" and path.is_file():
            try:
                subprocess.Popen(["/usr/bin/open", "-R", str(path)])
                return
            except OSError:
                pass
        target = path if path.is_dir() else path.parent
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(target)))

    def change_storage_folder(self) -> None:
        selected = choose_directory(
            self,
            "Choose Cell Universe Studio save folder",
            "generated_output_root",
            output_root(self.settings),
        )
        if not selected:
            return
        try:
            set_output_root(self.settings, Path(selected))
        except OSError as exc:
            QtWidgets.QMessageBox.critical(
                self,
                "Cannot use folder",
                f"Cell Universe Studio cannot write to this folder:\n{selected}\n\n{exc}",
            )
            return
        self.refresh_storage()

    def delete_selected_outputs(self) -> None:
        records = self._selected_storage_records()
        if not records:
            return
        size = sum(record.size_bytes for record in records)
        answer = QtWidgets.QMessageBox.warning(
            self,
            "Delete generated files?",
            f"Delete {len(records)} selected item{'s' if len(records) != 1 else ''} "
            f"and free about {human_size(size)}?\n\nThis cannot be undone.",
            QtWidgets.QMessageBox.Cancel | QtWidgets.QMessageBox.Yes,
            QtWidgets.QMessageBox.Cancel,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        failures: list[str] = []
        for record in records:
            try:
                delete_stored_output(record)
            except OSError as exc:
                failures.append(f"{record.name}: {exc}")
        self.refresh_storage()
        if failures:
            QtWidgets.QMessageBox.warning(
                self,
                "Some files were not deleted",
                "\n".join(failures),
            )

    def _card(
        self,
        title: str,
        body: str,
        button_text: str,
        page_key: str,
    ) -> QtWidgets.QWidget:
        card = QtWidgets.QFrame()
        card.setObjectName("HomeCard")
        card_layout = QtWidgets.QVBoxLayout(card)
        card_layout.setContentsMargins(24, 22, 24, 24)
        card_layout.setSpacing(12)
        title_label = QtWidgets.QLabel(title)
        title_label.setObjectName("HomeCardTitle")
        body_label = QtWidgets.QLabel(body)
        body_label.setObjectName("HomeCardBody")
        body_label.setWordWrap(True)
        button = QtWidgets.QPushButton(button_text)
        button.clicked.connect(lambda: self._open_page(page_key))
        card_layout.addWidget(title_label)
        card_layout.addWidget(body_label)
        card_layout.addStretch(1)
        card_layout.addWidget(button)
        return card


class InitializerWindow(QtWidgets.QMainWindow):
    """A separate top level window with its own complete Initializer state."""

    def __init__(self, owner: "CellUniverseLocalApp", workspace_id: str) -> None:
        super().__init__(owner)
        self.owner = owner
        from ..editor.initial_state_tool import InitialStateBuilder

        self.builder = InitialStateBuilder(
            settings=owner.settings,
            workspace_id=workspace_id,
        )
        self.builder.newViewerRequested.connect(owner._open_new_initializer_window)
        self.setCentralWidget(self.builder)
        self.setWindowTitle("Cell Universe Studio 3D Workspace")
        self.resize(1680, 1040)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)

    def closeEvent(self, event) -> None:
        if not self.builder.prepare_for_application_close():
            event.ignore()
            return
        self.owner._initializer_windows.discard(self)
        super().closeEvent(event)


def launch_initializer_process(settings: QtCore.QSettings) -> bool:
    try:
        preferred_number = int(settings.value(NEXT_WORKSPACE_NUMBER_KEY, 2) or 2)
    except (TypeError, ValueError):
        preferred_number = 2
    number = reserve_workspace(preferred_number)
    if number is None:
        return False
    settings.setValue(NEXT_WORKSPACE_NUMBER_KEY, following_workspace_number(number))
    settings.sync()
    arguments = ["--workspace-only", "--workspace-number", str(number)]
    contents = os.environ.get("CELL_GENESIS_APP_CONTENTS")
    local_launcher = os.environ.get("CELL_GENESIS_LOCAL_LAUNCHER")
    if local_launcher:
        program = local_launcher
    elif getattr(sys, "frozen", False):
        program = sys.executable
    elif contents:
        bundle = Path(contents) / "Helpers" / f"Cell Universe Studio {number}.app"
        if not bundle.is_dir():
            cancel_workspace_reservation(number)
            return False
        program = "/usr/bin/open"
        arguments = [str(bundle)]
    else:
        program = sys.executable
        if not getattr(sys, "frozen", False):
            arguments = ["-m", "celluniverse_napari_app.bootstrap", *arguments]
    launched = QtCore.QProcess.startDetached(program, arguments)
    success = bool(launched[0] if isinstance(launched, tuple) else launched)
    if not success:
        cancel_workspace_reservation(number)
    return success


class StandaloneInitializerWindow(QtWidgets.QMainWindow):
    """Independent Initializer process with its own Dock identity and draft state."""

    def __init__(self, workspace_number: int) -> None:
        super().__init__()
        from ..editor.initial_state_tool import InitialStateBuilder

        self.workspace_number = int(workspace_number)
        self.settings = QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        self.builder = InitialStateBuilder(
            settings=self.settings,
            workspace_id=f"window_{self.workspace_number}",
        )
        self.builder.newViewerRequested.connect(self._open_another_workspace)
        self.setCentralWidget(self.builder)
        self.setWindowTitle(f"Cell Universe Studio · Window {self.workspace_number}")
        self.setWindowIcon(QtWidgets.QApplication.instance().windowIcon())
        self.resize(1680, 1040)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        self._process_exit_started = False

    @QtCore.pyqtSlot()
    def _open_another_workspace(self) -> None:
        if not launch_initializer_process(self.settings):
            QtWidgets.QMessageBox.warning(self, "Cannot open window", "The new 3D workspace could not be started.")

    def closeEvent(self, event) -> None:
        if not self.builder.prepare_for_application_close():
            event.ignore()
            return
        if self._process_exit_started:
            event.accept()
            return
        self._process_exit_started = True
        print(
            f"[workspace {self.workspace_number}] close approved; stopping the 3D workspace",
            flush=True,
        )
        # The recovery copy has already been flushed by the confirmation above.
        # Close the editor once so its Napari timers and workers are asked to stop.
        self.builder.close()
        super().closeEvent(event)
        event.accept()
        app = QtWidgets.QApplication.instance()
        if app is not None:
            QtCore.QTimer.singleShot(0, lambda: app.exit(0))
        # TIFF loading can leave native Napari or VisPy workers alive after the
        # last Qt window closes.  They must not keep an already closed helper
        # application in the Dock.  Give normal cleanup a short opportunity,
        # then end only this numbered workspace process if it is still alive.
        fallback = threading.Timer(1.0, os._exit, args=(0,))
        fallback.daemon = True
        fallback.start()


class GlassNavButton(QtWidgets.QPushButton):
    """Page tab drawn as a real piece of glass instead of a styled rectangle.

    The stylesheet version was a flat rounded fill, which read as painted-on
    next to the rest of the window. This runs the same lens path as the
    timeline knob, so the label underneath is what the glass bends.
    """

    def __init__(self, text: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAttribute(QtCore.Qt.WA_Hover, True)

    def sizeHint(self) -> QtCore.QSize:
        metrics = QtGui.QFontMetrics(self._label_font())
        return QtCore.QSize(metrics.horizontalAdvance(self.text()) + 28, 30)

    def _label_font(self) -> QtGui.QFont:
        font = QtGui.QFont(self.font())
        # Pixel size, not point size, so the tabs match the rest of the app's
        # 13px text exactly instead of landing wherever the widget default
        # happened to be.
        font.setPixelSize(13)
        font.setWeight(QtGui.QFont.DemiBold if self.isChecked() else QtGui.QFont.Normal)
        return font

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        if not fancy_effects_enabled():
            return super().paintEvent(event)
        del event
        widget_painter = QtGui.QPainter(self)
        widget_painter.setRenderHint(QtGui.QPainter.Antialiasing)
        dark = widget_uses_dark_glass(self)
        accent = self.palette().color(QtGui.QPalette.Highlight)
        active = self.isChecked()
        hovered = self.underMouse() and self.isEnabled()
        body = QtCore.QRectF(self.rect()).adjusted(1.0, 3.0, -1.0, -3.0)
        radius = body.height() / 2.0

        # Only the colour wash goes under the glass. The label used to go in
        # there too, so the lens bent the letters themselves and the text came
        # out soft and warped. Glass belongs behind type, never over it.
        ratio = float(self.devicePixelRatioF())
        layer = QtGui.QImage(
            max(1, int(round(self.width() * ratio))),
            max(1, int(round(self.height() * ratio))),
            QtGui.QImage.Format_ARGB32,
        )
        layer.setDevicePixelRatio(ratio)
        layer.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(layer)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        if active:
            wash = QtGui.QLinearGradient(body.topLeft(), body.bottomLeft())
            top = QtGui.QColor(accent)
            top.setAlpha(150 if dark else 130)
            bottom = QtGui.QColor(accent)
            bottom.setAlpha(70 if dark else 60)
            wash.setColorAt(0.0, top)
            wash.setColorAt(1.0, bottom)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QBrush(wash))
            painter.drawRoundedRect(body, radius, radius)
        painter.end()

        widget_painter.drawImage(0, 0, layer)
        if active or hovered or self.isDown():
            cast = QtGui.QColor(accent)
            cast.setAlpha(96 if active else 52)
            paint_liquid_glass(
                widget_painter,
                body,
                radius,
                dark=dark,
                backdrop=layer,
                tint=cast,
                pressed=self.isDown(),
            )

        # Text last, straight onto the widget, so it stays exactly as sharp as
        # ordinary Qt text.
        widget_painter.setRenderHint(QtGui.QPainter.TextAntialiasing, True)
        widget_painter.setFont(self._label_font())
        label_color = self.palette().color(QtGui.QPalette.WindowText)
        if not self.isEnabled():
            label_color.setAlpha(110)
        elif active:
            # The wash under an active tab darkens the plate, so the label
            # needs the contrast colour that pairs with it.
            label_color = self.palette().color(QtGui.QPalette.HighlightedText)
        widget_painter.setPen(label_color)
        widget_painter.drawText(
            QtCore.QRectF(self.rect()), QtCore.Qt.AlignCenter, self.text()
        )


class GlassTitleLabel(QtWidgets.QLabel):
    """The app name set as glass lettering rather than flat system text."""

    def __init__(self, text: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)

    def _title_font(self) -> QtGui.QFont:
        font = QtGui.QFont(self.font())
        font.setPointSizeF(16.5)
        font.setWeight(QtGui.QFont.Black)
        font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 0.4)
        return font

    def sizeHint(self) -> QtCore.QSize:
        metrics = QtGui.QFontMetrics(self._title_font())
        return QtCore.QSize(metrics.horizontalAdvance(self.text()) + 12, 34)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        if not fancy_effects_enabled():
            return super().paintEvent(event)
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.TextAntialiasing, True)
        dark = widget_uses_dark_glass(self)
        font = self._title_font()
        metrics = QtGui.QFontMetrics(font)
        baseline = (self.height() + metrics.capHeight()) / 2.0

        glyphs = QtGui.QPainterPath()
        glyphs.addText(QtCore.QPointF(4.0, baseline), font, self.text())

        # Drop shadow first, so the letters sit above the bar rather than in it.
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(0, 0, 0, 120 if dark else 46))
        painter.translate(0.0, 1.2)
        painter.drawPath(glyphs)
        painter.translate(0.0, -1.2)

        # Glass body: bright at the top where light enters, thinner through
        # the middle, picking the accent back up along the bottom edge.
        accent = self.palette().color(QtGui.QPalette.Highlight)
        bounds = glyphs.boundingRect()
        fill = QtGui.QLinearGradient(bounds.topLeft(), bounds.bottomLeft())
        if dark:
            fill.setColorAt(0.0, QtGui.QColor(255, 255, 255, 255))
            fill.setColorAt(0.48, QtGui.QColor(226, 234, 248, 214))
            fill.setColorAt(0.78, QtGui.QColor(196, 208, 230, 236))
            fill.setColorAt(1.0, QtGui.QColor(accent.red(), accent.green(), accent.blue(), 232))
        else:
            fill.setColorAt(0.0, QtGui.QColor(96, 108, 132, 255))
            fill.setColorAt(0.46, QtGui.QColor(38, 48, 70, 255))
            fill.setColorAt(0.80, QtGui.QColor(22, 30, 48, 255))
            fill.setColorAt(1.0, QtGui.QColor(accent.red(), accent.green(), accent.blue(), 226))
        painter.setBrush(QtGui.QBrush(fill))
        painter.drawPath(glyphs)

        # A specular band clipped to the letters is what sells them as glass
        # rather than as a gradient fill.
        painter.save()
        painter.setClipPath(glyphs)
        sheen_rect = QtCore.QRectF(
            bounds.left(), bounds.top(), bounds.width(), bounds.height() * 0.44
        )
        sheen = QtGui.QLinearGradient(sheen_rect.topLeft(), sheen_rect.bottomLeft())
        sheen.setColorAt(0.0, QtGui.QColor(255, 255, 255, 210 if dark else 150))
        sheen.setColorAt(1.0, QtGui.QColor(255, 255, 255, 0))
        painter.setBrush(QtGui.QBrush(sheen))
        painter.drawRect(sheen_rect)
        painter.restore()

        # Hairline rim, brighter on top, the same edge the panels carry.
        rim = QtGui.QLinearGradient(bounds.topLeft(), bounds.bottomLeft())
        rim.setColorAt(0.0, QtGui.QColor(255, 255, 255, 190 if dark else 210))
        rim.setColorAt(1.0, QtGui.QColor(255, 255, 255, 60 if dark else 96))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(QtGui.QBrush(rim), 0.9))
        painter.drawPath(glyphs)


class CellUniverseLocalApp(QtWidgets.QMainWindow):
    def __init__(self, workspace_number: int | None = None, *, startup_progress=None) -> None:
        super().__init__()
        progress = startup_progress if startup_progress is not None else lambda *_: None
        # Extra windows are the same application, not a stripped down editor.
        # They used to be a bare InitialStateBuilder with no navigation, so
        # reaching another dataset meant dragging a TIFF in by hand.
        self.workspace_number = None if workspace_number is None else int(workspace_number)
        self._workspace_id = (
            "main" if self.workspace_number is None else f"window_{self.workspace_number}"
        )
        self._process_exit_started = False
        self.setWindowTitle(
            "Cell Universe Studio"
            if self.workspace_number is None
            else f"Cell Universe Studio · Window {self.workspace_number}"
        )
        self.resize(1680, 1040)
        self.settings = QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        apply_visual_style(QtWidgets.QApplication.instance(), self.settings.value(VISUAL_STYLE_SETTING, "fancy"))
        self.settings.setValue(NEXT_WORKSPACE_NUMBER_KEY, 2)
        self.settings.sync()
        self._initializer_windows: set[InitializerWindow] = set()
        self._dataset_preparation_task = None
        self._dataset_preparation_request_serial = 0
        self._dataset_progress_dialog: OrbProgressDialog | None = None
        self._dataset_cancel_requested_serial = 0
        self._gallery_request_serial = 0
        self._pending_gallery_record = None
        self._pending_gallery_pane_count: int | None = None
        self._initializer_display_refresh_serial = 0
        self._top_native_glass_result = 0
        self._top_native_glass_install_pending = False
        self._effective_theme_name = ""
        self._page_glass = PageGlassController(self)
        progress(36, "Preparing navigation")
        self._build_appearance_bar()
        self.pages = QtWidgets.QStackedWidget()
        self.page_keys: dict[str, int] = {}
        self.page_factories = {
            "gallery": self._build_dataset_gallery_panel,
            "initializer": self._build_initializer_panel,
            "lineage_creator": self._build_lineage_creator_panel,
            "monitor": self._build_algorithm_monitor_panel,
            "video": VideoExportPanel,
        }
        self._add_page("home", HomePage(self.open_page, self.settings))
        progress(48, "Preparing the cell editor")
        # Build the main scientific workspace while the startup splash is still
        # covering the window. The Initializer itself stays hidden and Napari is
        # still created only after data is opened, but page navigation no longer
        # pays the full widget construction cost.
        self._add_page("initializer", self._build_initializer_panel())
        progress(85, "Applying your appearance")
        self.workspace_surface = SharedWorkspaceSurface(self.pages)
        self.setCentralWidget(self.workspace_surface)
        self._appearance_poll_timer = QtCore.QTimer(self)
        self._appearance_poll_timer.setInterval(750)
        self._appearance_poll_timer.timeout.connect(self._refresh_system_appearance)
        self._activity_monitor = ui_activity_monitor()
        self._activity_monitor.activityChanged.connect(self._synchronize_appearance_polling)
        self._apply_selected_theme(force=True)
        self.open_page("home")
        progress(94, "Workspace ready")

    def _add_page(self, key: str, widget: QtWidgets.QWidget) -> None:
        self.page_keys[key] = self.pages.addWidget(widget)

    def _build_initializer_panel(self) -> QtWidgets.QWidget:
        from ..editor.initial_state_tool import InitialStateBuilder

        builder = InitialStateBuilder(
            settings=self.settings,
            workspace_id=self._workspace_id,
        )
        builder.newViewerRequested.connect(self._open_new_initializer_window)
        builder.lineageCreatorRequested.connect(self._open_lineage_creator_from_initializer)
        return builder

    def _build_lineage_creator_panel(self):
        from ..tracking.lineage_creator import LineageCreatorPage
        return LineageCreatorPage(settings=self.settings, workspace_id=self._workspace_id,
                                  initializer=self._existing_initializer)

    def _open_lineage_creator_from_initializer(self):
        self.open_page("lineage_creator")

    @QtCore.pyqtSlot()
    def _open_new_initializer_window(self) -> None:
        if not launch_initializer_process(self.settings):
            QtWidgets.QMessageBox.warning(
                self,
                "Cannot open window",
                "The new 3D workspace could not be started.",
            )

    def _build_dataset_gallery_panel(self) -> QtWidgets.QWidget:
        from ..datasets.dataset_gallery import DatasetGalleryPage

        page = DatasetGalleryPage(settings=self.settings)
        page.datasetRequested.connect(self._open_gallery_dataset)
        page.synchronizedDatasetRequested.connect(self._open_synchronized_gallery_dataset)
        return page

    def _build_algorithm_monitor_panel(self) -> QtWidgets.QWidget:
        from ..diagnostics.algorithm_monitor import AlgorithmMonitor

        return AlgorithmMonitor()

    def _build_webgl_tracks_panel(self) -> QtWidgets.QWidget:
        # Archived, external-browser-only panel. No normal navigation factory.
        from ..replay.webgl_tracks import WebGLTracksPanel

        return WebGLTracksPanel()

    def open_page(self, key: str) -> QtWidgets.QWidget | None:
        if key in ARCHIVED_PAGE_KEYS:
            return None
        index = self.page_keys.get(key)
        if index is None and key in self.page_factories:
            self._add_page(key, self.page_factories[key]())
            index = self.page_keys.get(key)
        if index is None:
            return
        page = self.pages.widget(index)
        self._page_glass.prepare_page(page)
        if key in {"initializer", "lineage_creator"} and hasattr(page, "prepare_native_glass_before_show"):
            page.prepare_native_glass_before_show()
        self.pages.setCurrentIndex(index)
        QtCore.QTimer.singleShot(
            0,
            lambda current=page: self._synchronize_page_glass_after_show(current),
        )
        if key == "home" and hasattr(page, "refresh_storage"):
            page.refresh_storage(force=False)
        for button_key, button in getattr(self, "nav_buttons", {}).items():
            button.setChecked(button_key == key)
        return page

    def _synchronize_page_glass_after_show(self, page: QtWidgets.QWidget) -> None:
        if self.pages.currentWidget() is not page:
            return
        self._page_glass.synchronize_page(page)
        if hasattr(page, "synchronize_native_glass_after_show"):
            page.synchronize_native_glass_after_show()
        initializer_index = self.page_keys.get("initializer")
        if (
            initializer_index is not None
            and self.pages.widget(initializer_index) is page
        ):
            # Run after the stacked page and its native glass have really been
            # shown. A refresh sent before this point can be consumed while the
            # Vispy canvas still has no visible backing surface.
            self._queue_initializer_display_refresh(page, delays=(0, 96))
        elif self.page_keys.get("lineage_creator") is not None and page is self.pages.widget(self.page_keys["lineage_creator"]):
            self._queue_initializer_display_refresh(page, delays=(0, 96))

    def _queue_initializer_display_refresh(
        self,
        page: QtWidgets.QWidget,
        *,
        delays: tuple[int, ...] = (0, 96, 240),
    ) -> None:
        """Request redraws on later event turns while ``page`` stays visible."""

        self._initializer_display_refresh_serial += 1
        serial = self._initializer_display_refresh_serial
        for delay in delays:
            timer = QtCore.QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(
                lambda current=page, token=serial: self._deliver_initializer_display_refresh(
                    current,
                    token,
                )
            )
            timer.timeout.connect(timer.deleteLater)
            timer.start(max(0, int(delay)))

    @staticmethod
    def _trace_refresh(message: str) -> None:
        if os.environ.get("CELL_GENESIS_CANVAS_PROBE", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            print(f"[refresh-trace] {message}", file=sys.stderr, flush=True)

    def _deliver_initializer_display_refresh(
        self,
        page: QtWidgets.QWidget,
        serial: int,
    ) -> None:
        if serial != self._initializer_display_refresh_serial:
            self._trace_refresh(
                f"deliver dropped, stale serial {serial} vs "
                f"{self._initializer_display_refresh_serial}"
            )
            return
        if self.pages.currentWidget() is not page or not page.isVisible():
            self._trace_refresh(
                f"deliver dropped, current={self.pages.currentWidget() is page} "
                f"visible={page.isVisible()}"
            )
            return
        self._trace_refresh(f"deliver accepted, serial {serial}")
        refresh = getattr(page, "_schedule_display_refresh", None)
        if callable(refresh):
            refresh()
        page.update()

    def _existing_initializer(self):
        """Return the already-open Initializer without creating a new page."""
        index = self.page_keys.get("initializer")
        if index is None:
            return None
        widget = self.pages.widget(index)
        return widget if hasattr(widget, "prepare_for_application_close") else None

    def closeEvent(self, event) -> None:
        self._cancel_dataset_preparation()
        initializer = self._existing_initializer()
        if initializer is not None and not initializer.prepare_for_application_close():
            event.ignore()
            return
        lineage_index = self.page_keys.get("lineage_creator")
        if lineage_index is not None and not self.pages.widget(lineage_index).prepare_for_application_close():
            self.pages.setCurrentIndex(lineage_index)
            if initializer is not None:
                initializer._close_approved = False
            event.ignore()
            return
        for window in list(self._initializer_windows):
            if not window.builder.prepare_for_application_close():
                event.ignore()
                return
        if lineage_index is not None:
            self.pages.widget(lineage_index).editor.close()
        self._remove_top_navigation_glass()
        self._page_glass.remove_all()
        super().closeEvent(event)
        if self.workspace_number is not None and not self._process_exit_started:
            # Each extra window is its own process, so the last thing it does
            # is stop that process rather than leaving it idling headless.
            self._process_exit_started = True
            print(
                f"[workspace {self.workspace_number}] close approved; stopping the window",
                flush=True,
            )
            app = QtWidgets.QApplication.instance()
            if app is not None:
                QtCore.QTimer.singleShot(0, lambda: app.exit(0))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._synchronize_appearance_polling()
        self._schedule_top_navigation_glass()
        current_page = self.pages.currentWidget()
        if current_page is not None:
            QtCore.QTimer.singleShot(
                0, lambda page=current_page: self._page_glass.prepare_page(page)
            )

    def hideEvent(self, event) -> None:
        self._appearance_poll_timer.stop()
        self._remove_top_navigation_glass()
        super().hideEvent(event)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.WindowStateChange:
            self._synchronize_appearance_polling()

    def _schedule_top_navigation_glass(self) -> None:
        if self._top_native_glass_result or self._top_native_glass_install_pending:
            return
        self._top_native_glass_install_pending = True
        QtCore.QTimer.singleShot(0, self._install_top_navigation_glass)

    def _install_top_navigation_glass(self) -> None:
        self._top_native_glass_install_pending = False
        if not fancy_effects_enabled():
            return
        toolbar = getattr(self, "appearance_toolbar", None)
        if toolbar is None or not self.isVisible() or not toolbar.isVisible():
            return
        theme_is_dark = self._effective_theme_name != "light"
        if theme_is_dark:
            tint = (0.12, 0.10, 0.18, 0.14)
        else:
            tint = (0.94, 0.97, 1.00, 0.54)
        self._top_native_glass_result = apply_macos_vibrancy(
            toolbar,
            corner_radius=0.0,
            tint_red=tint[0],
            tint_green=tint[1],
            tint_blue=tint[2],
            tint_alpha=tint[3],
            dark_theme=theme_is_dark,
        )

    def _remove_top_navigation_glass(self) -> None:
        toolbar = getattr(self, "appearance_toolbar", None)
        if toolbar is not None and self._top_native_glass_result:
            remove_macos_vibrancy(toolbar)
        self._top_native_glass_result = 0
        self._top_native_glass_install_pending = False

    def _refresh_all_glass_materials(self) -> None:
        """Recreate native material after macOS changes light or dark appearance."""

        if not os.environ.get("CELL_GENESIS_APP_CONTENTS"):
            return
        self._remove_top_navigation_glass()
        self._page_glass.remove_all()
        workspace_surface = getattr(self, "workspace_surface", None)
        if workspace_surface is not None:
            workspace_surface.refresh_glass_material()
        current_page = self.pages.currentWidget()
        if current_page is not None:
            self._page_glass.prepare_page(current_page)
            refresh = getattr(current_page, "refresh_native_glass_materials", None)
            if callable(refresh):
                refresh()
        self._schedule_top_navigation_glass()

    @QtCore.pyqtSlot(object)
    def _open_gallery_dataset(self, record) -> None:
        self._queue_gallery_dataset_request(record, pane_count=None)

    @QtCore.pyqtSlot(object, int)
    def _open_synchronized_gallery_dataset(self, record, pane_count: int) -> None:
        if pane_count in (2, 4):
            self._queue_gallery_dataset_request(record, pane_count=pane_count)

    def _queue_gallery_dataset_request(self, record, *, pane_count: int | None) -> None:
        # A card click owns one complete, immutable open request.  In
        # particular, never let a delayed callback from the previously opened
        # card reuse its TIFF path or calibration after the user clicks a new
        # card.
        self._gallery_request_serial += 1
        request_serial = self._gallery_request_serial
        self._pending_gallery_record = record
        self._pending_gallery_pane_count = pane_count
        if self._dataset_preparation_task is not None:
            return
        self._start_gallery_dataset_request(record, request_serial)

    def _start_gallery_dataset_request(self, record, request_serial: int) -> None:
        if request_serial != self._gallery_request_serial:
            return
        from ..datasets.dataset_gallery import DatasetPreparationTask

        dialog = OrbProgressDialog(
            f"Opening {record.title.replace(chr(10), ' ')}…\nReading TIFF data from storage.",
            "",
            0,
            0,
            self,
        )
        dialog.setObjectName("DatasetPreparationDialog")
        dialog.setWindowTitle("Opening Dataset")
        dialog.setCancelButtonText("Cancel")
        # Keep the application responsive: users may return to Gallery, move
        # the window, or quit while a large external-drive dataset is reading.
        dialog.setWindowModality(QtCore.Qt.NonModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        self._dataset_progress_dialog = dialog

        task = DatasetPreparationTask(record)
        task.signals.progress.connect(
            lambda current, total, serial=request_serial: self._dataset_preparation_progress(
                current, total, request_serial=serial
            )
        )
        task.signals.finished.connect(self._dataset_preparation_finished)
        task.signals.failed.connect(self._dataset_preparation_failed)
        task.signals.cancelled.connect(self._dataset_preparation_cancelled)
        dialog.canceled.connect(self._cancel_dataset_preparation)
        self._dataset_preparation_task = task
        self._dataset_preparation_request_serial = request_serial
        dialog.show()
        dialog.raise_()
        QtWidgets.QApplication.processEvents(
            QtCore.QEventLoop.ExcludeUserInputEvents
        )
        QtCore.QThreadPool.globalInstance().start(task)

    @QtCore.pyqtSlot()
    def _cancel_dataset_preparation(self) -> None:
        task = self._dataset_preparation_task
        if task is None and self._pending_gallery_record is None:
            return
        if task is not None:
            self._dataset_cancel_requested_serial = self._dataset_preparation_request_serial
        self._gallery_request_serial += 1
        self._pending_gallery_record = None
        self._pending_gallery_pane_count = None
        if task is not None:
            task.cancel()
        self._close_dataset_progress_dialog()

    @QtCore.pyqtSlot(object)
    def _dataset_preparation_cancelled(self, _record) -> None:
        completed_serial = self._dataset_preparation_request_serial
        self._dataset_preparation_task = None
        self._close_dataset_progress_dialog()
        if completed_serial == self._dataset_cancel_requested_serial:
            self._dataset_cancel_requested_serial = 0
        pending = self._pending_gallery_record
        if pending is not None:
            self._start_gallery_dataset_request(pending, self._gallery_request_serial)

    @QtCore.pyqtSlot(int, int)
    def _dataset_preparation_progress(self, current: int, total: int, *, request_serial=None) -> None:
        if request_serial is not None and (
            request_serial != self._dataset_preparation_request_serial
            or request_serial != self._gallery_request_serial
        ):
            return
        dialog = self._dataset_progress_dialog
        if dialog is None:
            return
        if dialog.maximum() != total:
            dialog.setRange(0, total)
        dialog.setValue(current)
        dialog.setLabelText(f"Preparing dataset data: {current} of {total}")

    @QtCore.pyqtSlot(object)
    def _dataset_preparation_finished(self, prepared) -> None:
        completed_serial = self._dataset_preparation_request_serial
        self._dataset_preparation_task = None
        if completed_serial != self._gallery_request_serial:
            self._close_dataset_progress_dialog()
            pending = self._pending_gallery_record
            if pending is not None:
                self._start_gallery_dataset_request(
                    pending,
                    self._gallery_request_serial,
                )
            return
        record = prepared.record
        initializer = self.open_page("initializer")
        if initializer is None:
            self._pending_gallery_record = None
            self._pending_gallery_pane_count = None
            self._close_dataset_progress_dialog()
            return
        dialog = self._dataset_progress_dialog
        if dialog is not None:
            dialog.setRange(0, 0)
            dialog.setLabelText("Updating 3D viewer…")
            dialog.raise_()
        # Let the Initializer and its loading dialog paint before the short GUI
        # step that swaps Napari layers.
        QtCore.QTimer.singleShot(
            0,
            lambda serial=completed_serial, count=self._pending_gallery_pane_count: self._apply_prepared_gallery_dataset(
                initializer, prepared, request_serial=serial, pane_count=count
            ),
        )

    def _apply_prepared_gallery_dataset(
        self, initializer, prepared, *, request_serial: int | None = None,
        pane_count: int | None = None,
    ) -> None:
        serial = self._dataset_preparation_request_serial if request_serial is None else request_serial
        if serial != self._gallery_request_serial:
            # A queued callback must not close a newer request's dialog, restart
            # its worker, or load an older dataset using the newer serial.
            return
        record = prepared.record
        loaded = initializer.open_gallery_dataset(
            Path(record.tiff_path),
            geff_path=record.geff,
            ground_truth_points_tzyx=prepared.ground_truth_points_tzyx,
            ground_truth_node_ids=prepared.ground_truth_node_ids,
            ground_truth_source=prepared.ground_truth_source,
            prepared_paths=list(prepared.tiff_paths),
            prepared_first_volume=prepared.first_volume,
            autoplay=False,
            dataset_reference_hint=f"{record.dataset_id} {record.title}",
        )
        if serial != self._gallery_request_serial:
            return
        self._pending_gallery_record = None
        self._pending_gallery_pane_count = None
        self._close_dataset_progress_dialog()
        if loaded:
            # A same-sized Qt update does not always rebuild Vispy's FBO after
            # replacing a dataset. Queue a new refresh batch after the visible
            # page has had time to present the replacement layers. The serial
            # also invalidates any pre-load refresh left by page navigation.
            self._queue_initializer_display_refresh(initializer)
            initializer.raise_()
            initializer.update()
            if pane_count in (2, 4):
                initializer.open_synced_review(pane_count)

    @QtCore.pyqtSlot(object, str)
    def _dataset_preparation_failed(self, record, details: str) -> None:
        self._close_dataset_progress_dialog()
        completed_serial = self._dataset_preparation_request_serial
        self._dataset_preparation_task = None
        if completed_serial != self._gallery_request_serial:
            pending = self._pending_gallery_record
            if pending is not None:
                self._start_gallery_dataset_request(
                    pending,
                    self._gallery_request_serial,
                )
            return
        self._pending_gallery_record = None
        self._pending_gallery_pane_count = None
        QtWidgets.QMessageBox.critical(
            self,
            "Cannot open dataset",
            f"Cannot prepare {record.title.replace(chr(10), ' ')}.\n\n{details.splitlines()[-1]}",
        )

    def _close_dataset_progress_dialog(self) -> None:
        if self._dataset_progress_dialog is not None:
            dialog = self._dataset_progress_dialog
            self._dataset_progress_dialog = None
            # QProgressDialog.close() emits canceled too. Finishing an old
            # worker must not cancel the newer pending dataset request.
            dialog.blockSignals(True)
            dialog.close()
            dialog.deleteLater()

    def _build_appearance_bar(self) -> None:
        toolbar = QtWidgets.QToolBar("Appearance")
        toolbar.setObjectName("AppearanceBar")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        toolbar.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        toolbar.setAutoFillBackground(False)
        # 38 was six pixels under what the bar actually needs, so the tab row
        # sat right on the bottom border and read as clipped by the page below.
        toolbar.setFixedHeight(max(46, toolbar.sizeHint().height() + 4))
        self.appearance_toolbar = toolbar

        title = GlassTitleLabel("Cell Universe Studio")
        title.setObjectName("AppTitle")
        self._navigation_title = title

        self.nav_buttons: dict[str, QtWidgets.QPushButton] = {}
        nav_specs = [
            ("home", "Home"),
            ("gallery", "Gallery"),
            ("initializer", "Cell Initializer"),
            ("lineage_creator", "Lineage Creator"),
            ("monitor", "Algorithm Monitor"),
            ("video", "Video Export"),
        ]
        for key, label in nav_specs:
            button = GlassNavButton(label)
            button.setObjectName("NavButton")
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, page_key=key: self.open_page(page_key))
            self.nav_buttons[key] = button

        nav_buttons = QtWidgets.QWidget()
        nav_buttons.setObjectName("NavigationButtons")
        nav_layout = QtWidgets.QHBoxLayout(nav_buttons)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(8)
        for button in self.nav_buttons.values():
            nav_layout.addWidget(button)

        navigation_area = QtWidgets.QWidget()
        navigation_area.setObjectName("NavigationArea")
        navigation_layout = QtWidgets.QHBoxLayout(navigation_area)
        navigation_layout.setContentsMargins(0, 0, 0, 0)
        navigation_layout.setSpacing(16)
        navigation_layout.addWidget(title)
        navigation_layout.addWidget(nav_buttons)

        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)

        appearance_label = QtWidgets.QLabel("Appearance")
        appearance_label.setObjectName("MutedLabel")

        self.theme_combo = QtWidgets.QComboBox()
        self.theme_combo.setMinimumWidth(82)
        self.theme_combo.setMaximumWidth(90)
        self.theme_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.theme_combo.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.theme_combo.addItem("System", "system")
        self.theme_combo.addItem("Dark", "dark")
        self.theme_combo.addItem("Light", "light")
        saved_mode = str(self.settings.value("appearance/mode", "system") or "system").lower()
        saved_index = self.theme_combo.findData(saved_mode)
        self.theme_combo.setCurrentIndex(max(0, saved_index))
        self.theme_combo.currentIndexChanged.connect(self._theme_changed)

        self.visual_style_combo = QtWidgets.QComboBox()
        self.visual_style_combo.setObjectName("VisualStyleCombo")
        self.visual_style_combo.setAccessibleName("Visual style")
        self.visual_style_combo.setToolTip("Fancy: glow, glass and motion. Professional Minimal: plain controls, same functions.")
        self.visual_style_combo.addItem("Fancy", "fancy")
        self.visual_style_combo.addItem("Minimal", "minimal")
        self.visual_style_combo.setMinimumWidth(88)
        self.visual_style_combo.setMaximumWidth(100)
        self.visual_style_combo.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.visual_style_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.visual_style_combo.setCurrentIndex(self.visual_style_combo.findData(
            normalize_visual_style(self.settings.value(VISUAL_STYLE_SETTING, "fancy"))))
        self.visual_style_combo.currentIndexChanged.connect(self._visual_style_changed)
        visual_style_controller().styleChanged.connect(self._sync_visual_style)

        appearance_area = QtWidgets.QWidget()
        appearance_area.setObjectName("AppearanceControls")
        appearance_layout = QtWidgets.QHBoxLayout(appearance_area)
        appearance_layout.setContentsMargins(0, 0, 0, 0)
        appearance_layout.setSpacing(6)
        appearance_layout.addWidget(self.visual_style_combo)
        appearance_layout.addWidget(appearance_label)
        appearance_layout.addWidget(self.theme_combo)

        toolbar.addWidget(navigation_area)
        toolbar.addWidget(spacer)
        toolbar.addWidget(appearance_area)
        self.addToolBar(QtCore.Qt.TopToolBarArea, toolbar)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Preserve all six page buttons and theme controls on laptop screens.
        # Only the redundant app title disappears; features stay available.
        if hasattr(self, "_navigation_title"):
            self._navigation_title.setVisible(self.width() >= 1220)

    def _visual_style_changed(self, *_args) -> None:
        style = normalize_visual_style(self.visual_style_combo.currentData())
        self.settings.setValue(VISUAL_STYLE_SETTING, style)
        self.settings.sync()
        apply_visual_style(QtWidgets.QApplication.instance(), style)

    def _sync_visual_style(self, style) -> None:
        with QtCore.QSignalBlocker(self.visual_style_combo):
            self.visual_style_combo.setCurrentIndex(self.visual_style_combo.findData(style))
        if hasattr(self, "pages"):
            self._refresh_all_glass_materials()

    def _theme_changed(self) -> None:
        mode = str(self.theme_combo.currentData() or "system")
        self.settings.setValue("appearance/mode", mode)
        self.settings.sync()
        self._apply_selected_theme(force=True)
        self._synchronize_appearance_polling()

    def _synchronize_appearance_polling(self, *_args) -> None:
        timer = getattr(self, "_appearance_poll_timer", None)
        if timer is None:
            return
        should_poll = (
            self._activity_monitor.active
            and self.isVisible()
            and not self.isMinimized()
            and str(self.theme_combo.currentData() or "system") == "system"
        )
        if not should_poll:
            timer.stop()
        elif not timer.isActive():
            self._refresh_system_appearance()
            timer.start()

    def _refresh_system_appearance(self) -> None:
        if str(self.theme_combo.currentData() or "system") == "system":
            self._apply_selected_theme(force=False)

    def _apply_selected_theme(self, *, force: bool) -> None:
        app = QtWidgets.QApplication.instance()
        if app is None:
            return
        mode = str(self.theme_combo.currentData() or "system")
        theme_name = mode
        if mode == "system":
            theme_name = "dark" if system_uses_dark_appearance(self) else "light"
        if not force and theme_name == self._effective_theme_name:
            return
        self._effective_theme_name = theme_name
        app.setProperty("cellGenesisTheme", theme_name)
        apply_theme(app, theme_name)
        QtCore.QTimer.singleShot(0, self._refresh_all_glass_materials)


def run_app() -> int:
    from .bootstrap import run_app as run_branded_app

    return run_branded_app()


def main() -> int:
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
