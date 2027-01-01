from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

from PyQt5 import QtCore, QtGui, QtWidgets

from ..runtime.file_dialog_history import choose_directory, choose_open_file, choose_save_file
from ..runtime.runtime_diagnostics import record_event
from ..ui.navigation import FloatingNavigationBar, GlassNavButton, InitializerTabStrip
from ..ui.loading_indicators import LoadingIndicator, OrbProgressDialog
from ..ui.appearance_combo import AppearanceComboBox
from ..ui.native_glass import (
    apply_macos_vibrancy,
    remove_macos_vibrancy,
    set_native_glass_state,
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
HOME_LAYOUT_SETTING = "appearance/home_layout"
HOME_PALETTE_SETTING = "appearance/home_palette"
HOME_THEMES = {
    "aurora": "Aurora",
    "violet": "Deep purple & green",
    "original": "Original aqua",
    "cell_gif": "Cell data (GIF)",
}
# Keep the experimental implementation, but neither navigation nor old page
# callbacks may initialize Chromium in the scientific editor process.
ARCHIVED_PAGE_KEYS = frozenset({"webgl_tracks"})
from ..export.video_export_panel import VideoExportPanel


class _StorageScan(QtCore.QObject):
    finished = QtCore.pyqtSignal(object, str)

    def __init__(self, root: Path, revision: int):
        super().__init__()
        self.key = (root, revision)

    def run(self):
        try:
            records = scan_outputs(root=self.key[0])
        except Exception as error:
            self.finished.emit(None, str(error) or type(error).__name__)
        else:
            self.finished.emit(records, "")


class HomePage(QtWidgets.QWidget):
    backdropChanged = QtCore.pyqtSignal()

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
        self._storage_key: tuple[Path, int] | None = None
        self._storage_scan: _StorageScan | None = None
        self._storage_rescan = False
        self._storage_pending_result = None
        self._storage_needs_paint = True
        self._build_ui()

    def _build_ui(self) -> None:
        self._views = QtWidgets.QStackedLayout(self)
        self._views.setContentsMargins(0, 0, 0, 0)
        self.layered_card = None
        saved_theme = self.settings.value(HOME_PALETTE_SETTING, "aurora", type=str)
        self.home_palette = saved_theme if saved_theme in HOME_THEMES else "aurora"
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("HomeScrollArea")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        contents = QtWidgets.QWidget()
        contents.setObjectName("HomeContents")
        layout = QtWidgets.QVBoxLayout(contents)
        layout.setContentsMargins(42, 36, 42, 42)
        layout.setSpacing(24)

        self._classic_header = self._build_classic_header()
        layout.addWidget(self._classic_header)
        layout.addWidget(self._storage_panel())
        layout.addStretch(1)
        scroll.setWidget(contents)
        self._storage_scroll = scroll
        self._views.addWidget(scroll)
        self._views.currentChanged.connect(self._update_backdrop)
        self._apply_home_layout(self.settings.value(HOME_LAYOUT_SETTING, "layered"))

    def _update_backdrop(self):
        self.setProperty("animatedBackdropEnabled", self._views.currentWidget() is self._storage_scroll)
        self.backdropChanged.emit()

    @property
    def navigation_overlay_content(self):
        if self._views.currentWidget() is self.layered_card:
            return self.layered_card
        return None

    def _build_classic_header(self) -> QtWidgets.QWidget:
        header = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(header)
        layout.setContentsMargins(0, 0, 0, 0)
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
        return header

    def _show_layered_view(self):
        if self.layered_card is None:
            from ..ui.layered_home import LayeredHomeCard

            self.layered_card = LayeredHomeCard(self._open_page)
            self.layered_card.set_home_palette(self.home_palette)
            self._views.addWidget(self.layered_card)
        self._views.setCurrentWidget(self.layered_card)

    def _show_storage_view(self):
        self._storage_needs_paint = True
        self._views.setCurrentWidget(self._storage_scroll)
        self._storage_scroll.verticalScrollBar().setValue(0)
        self.update()

    def _apply_home_layout(self, choice):
        self.home_layout = "classic" if choice == "classic" else "layered"
        if self.home_layout == "classic":
            self._show_storage_view()
        else:
            self._show_layered_view()

    def set_home_layout(self, choice):
        self._apply_home_layout(choice)
        self.settings.setValue(HOME_LAYOUT_SETTING, self.home_layout)
        self.settings.sync()

    def install_layout_menu(self, settings_menu):
        menu = settings_menu.addMenu("Home layout")
        group = QtWidgets.QActionGroup(menu)
        for choice, label in (("layered", "Layered"), ("classic", "Classic")):
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setData(choice)
            group.addAction(action)
            action.setChecked(choice == self.home_layout)
        group.triggered.connect(lambda action: self.set_home_layout(action.data()))

    def set_home_palette(self, key):
        self.home_palette = key
        if self.layered_card is not None:
            self.layered_card.set_home_palette(key)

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
        self.storage_table.setUniformRowHeights(True)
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
        # All rows contain single-line text. Size the six automatic columns
        # from the visible rows instead of measuring up to 1,000 per column.
        header_view.setResizeContentsPrecision(0)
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

    def _storage_request(self) -> tuple[Path, int]:
        return output_root(self.settings), int(self.settings.value(STORAGE_REVISION_SETTING, 0) or 0)

    def showEvent(self, event):
        self._storage_needs_paint = True
        super().showEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._storage_needs_paint and self._storage_scroll.isVisible():
            self._storage_needs_paint = False
            QtCore.QTimer.singleShot(0, self._refresh_visible_storage)

    @QtCore.pyqtSlot()
    def _refresh_visible_storage(self):
        self.refresh_storage(force=False)

    def refresh_storage(self, *, force: bool = True) -> None:
        key = self._storage_request()
        if str(key[0]) != self.storage_path.text():
            self.storage_path.setText(str(key[0]))
            self.storage_path.setCursorPosition(0)
            self._storage_records.clear()
            self.storage_table.clear()
            self._storage_key = None
        if self._storage_scan is not None:
            self._storage_rescan |= force
            return
        if force:
            self._storage_key = None
            self._storage_pending_result = None
        if not self._storage_scroll.isVisible() or self._storage_needs_paint:
            return
        pending, self._storage_pending_result = self._storage_pending_result, None
        if pending is not None and pending[0] == key:
            self._display_storage_result(*pending)
            return
        if not force and self._storage_key == key:
            return
        self.storage_summary.setText("Checking saved output...")
        scan = self._storage_scan = _StorageScan(*key)
        scan.finished.connect(self._finish_storage_scan, QtCore.Qt.QueuedConnection)
        # An unmounted or sleeping external drive must not hold up closing Studio.
        threading.Thread(target=scan.run, name="studio-output-scan", daemon=True).start()

    @QtCore.pyqtSlot(object, str)
    def _finish_storage_scan(self, records, error: str) -> None:
        key = self._storage_scan.key
        self._storage_scan = None
        rescan, self._storage_rescan = self._storage_rescan, False
        if rescan or key != self._storage_request():
            self.refresh_storage(force=True)
            return
        if not self._storage_scroll.isVisible() or self._storage_needs_paint:
            self._storage_pending_result = key, records, error
            return
        self._display_storage_result(key, records, error)

    def _display_storage_result(self, key, records, error: str) -> None:
        if error:
            self._storage_key = None
            self.storage_summary.setText(f"Could not read saved output: {error}")
            return
        self._storage_key = key
        self._storage_records = {str(record.path): record for record in records}
        self.storage_table.setSortingEnabled(False)
        self.storage_table.clear()
        items = []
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
            items.append(item)
        self.storage_table.addTopLevelItems(items)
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
            from ..ui.loading_indicators import page_loading
            with page_loading(page, "Importing selected results…"):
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
        self.builder.monitor_dataset_router = owner.open_monitor_dataset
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


class GlassTitleLabel(QtWidgets.QLabel):
    """Sharp application title; the navigation surface supplies real material."""
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        font = QtGui.QFont(self.font())
        font.setPixelSize(17)
        font.setWeight(QtGui.QFont.DemiBold)
        self.setFont(font)


class MonitorTabs(QtWidgets.QTabWidget):
    titles_changed = QtCore.pyqtSignal()

    def __init__(self, create_page):
        super().__init__()
        # The workspace sees this tab container, not individual monitors.
        # Keep the wallpaper and glass, without invalidating the transparent
        # lineage tree and live 3D panels on every background animation tick.
        self.setProperty("backdropFrameInterval", 0)
        self._create_page = create_page
        self._serial = 0
        self.setDocumentMode(True)
        self.tabBar().hide()
        self.new_tab()

    def new_tab(self):
        page = self._create_page()
        self._serial += 1
        page.setProperty("monitorId", str(self._serial))
        title = f"Monitor {self._serial}"
        self.addTab(page, page.windowTitle().strip() or title)
        page.windowTitleChanged.connect(self._update_title)
        self.setCurrentWidget(page)

    def _update_title(self, dataset):
        page = self.sender()
        index = self.indexOf(page)
        if index >= 0:
            title = dataset.strip() or f"Monitor {page.property('monitorId')}"
            if title != self.tabText(index):
                self.setTabText(index, title)
                self.titles_changed.emit()

    def close_tab(self, index):
        page = self.widget(index)
        if any(getattr(window, "monitor_page", None) is page
               for window in getattr(self.window(), "_initializer_windows", ())):
            QtWidgets.QMessageBox.information(self, "Review is open", "Close this monitor's correction editor first.")
            return
        if page is None or not page.close():
            return
        self.removeTab(index)
        page.deleteLater()
        if not self.count():
            self.new_tab()

    def is_algorithm_busy(self):
        for index in range(self.count()):
            if self.widget(index).is_algorithm_busy():
                self.setCurrentIndex(index)
                return True
        return False

    def prepare_for_application_close(self):
        return all(self.widget(i).prepare_for_application_close() for i in range(self.count()))

    def closeEvent(self, event):
        if any(not self.widget(i).close() for i in range(self.count())):
            event.ignore()
            return
        super().closeEvent(event)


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
        self.setAcceptDrops(True)
        self.setWindowTitle(
            "Cell Universe Studio"
            if self.workspace_number is None
            else f"Cell Universe Studio · Window {self.workspace_number}"
        )
        self.resize(1680, 1040)
        self.settings = QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
        app = QtWidgets.QApplication.instance()
        style = normalize_visual_style(self.settings.value(VISUAL_STYLE_SETTING, "fancy"))
        if app.property("cellGenesisVisualStyle") != style:
            apply_visual_style(app, style)
        self.settings.setValue(NEXT_WORKSPACE_NUMBER_KEY, 2)
        self.settings.sync()
        self._active_initializer_id = self._workspace_id
        self._initializer_editors = {}
        self._initializer_windows: set[InitializerWindow] = set()
        self._dataset_preparation_task = None
        self._dataset_preparation_request_serial = 0
        self._dataset_progress_dialog: OrbProgressDialog | None = None
        self._dataset_cancel_requested_serial = 0
        self._gallery_request_serial = 0
        self._pending_gallery_record = None
        self._pending_gallery_pane_count: int | None = None
        self._initializer_display_refresh_serial = 0
        self._pending_page_timing = None
        self._top_native_glass_result = 0
        self._top_native_glass_install_pending = False
        self._effective_theme_name = ""
        self._page_glass = PageGlassController(self)
        progress(36, "Preparing navigation")
        self._build_appearance_bar()
        self.pages = QtWidgets.QStackedWidget()
        self._page_shown_timer = QtCore.QTimer(self)
        self._page_shown_timer.setSingleShot(True)
        self._page_shown_timer.timeout.connect(
            lambda: self._synchronize_page_glass_after_show(self.pages.currentWidget())
        )
        self.page_keys: dict[str, int] = {}
        self.page_factories = {
            "gallery": self._build_dataset_gallery_panel,
            "initializer": self._build_initializer_panel,
            "lineage_creator": self._build_lineage_creator_panel,
            "monitor": self._build_algorithm_monitor_panel,
            "diagnostics": self._build_algorithm_diagnostics_panel,
            "video": VideoExportPanel,
        }
        home = HomePage(self.open_page, self.settings)
        self._add_page("home", home)
        progress(48, "Preparing the cell editor")
        # Build the main scientific workspace while the startup splash is still
        # covering the window. The Initializer itself stays hidden and Napari is
        # still created only after data is opened, but page navigation no longer
        # pays the full widget construction cost.
        first_editor = self._build_initializer_panel()
        self._add_page("initializer", first_editor)
        self._initializer_editors[self._active_initializer_id] = first_editor
        progress(85, "Applying your appearance")
        self.workspace_surface = SharedWorkspaceSurface(self.pages, navigation=self.appearance_toolbar)
        self.setCentralWidget(self.workspace_surface)
        self._appearance_poll_timer = QtCore.QTimer(self)
        self._appearance_poll_timer.setInterval(750)
        self._appearance_poll_timer.timeout.connect(self._refresh_system_appearance)
        self._activity_monitor = ui_activity_monitor()
        self._activity_monitor.activityChanged.connect(self._synchronize_appearance_polling)
        self._apply_selected_theme(force=True)
        self.open_page("home")
        settings_menu = self.menuBar().addMenu("Settings")
        home.install_layout_menu(settings_menu)
        self._install_theme_menu()
        self._install_startup_design_menu(settings_menu)
        self._install_memory_monitor(self.menuBar().addMenu("Performance"))
        self._install_quit_action(settings_menu)
        self._algorithm_close_notice = None
        # macOS Cmd+Q also reaches the application, not only this window's X.
        QtWidgets.QApplication.instance().installEventFilter(self)
        progress(94, "Workspace ready")

    def _memory_pages(self):
        """Return existing models only; inspecting RAM must never open a page."""
        names = {
            "home": "Home", "gallery": "Gallery", "initializer": "Cell Initializer",
            "lineage_creator": "Lineage Creator", "monitor": "Algorithm Monitor",
            "diagnostics": "Diagnostics", "video": "Video Export",
        }
        pages = {
            names.get(key, key): self.pages.widget(index)
            for key, index in self.page_keys.items()
        }
        for number, (key, editor) in enumerate(self._initializer_editors.items(), 1):
            if key != self._active_initializer_id:
                pages[f"Cell Initializer tab {number}"] = editor
        for number, window in enumerate(self._initializer_windows, 1):
            pages[f"Extra workspace {number}"] = window.builder
        return pages

    def _install_memory_monitor(self, menu):
        from ..ui.memory_monitor import MemoryMonitor

        self.memory_monitor = MemoryMonitor(self, self.settings, self._memory_pages)
        self.memory_monitor_action = menu.addAction("Show memory monitor")
        self.memory_monitor_action.setCheckable(True)
        self.memory_monitor_action.setChecked(self.memory_monitor.is_enabled())
        self.memory_monitor_action.toggled.connect(self.memory_monitor.set_enabled)
        self.memory_monitor.enabledChanged.connect(self.memory_monitor_action.setChecked)
        details_action = menu.addAction("Memory details...")
        details_action.triggered.connect(self._show_memory_details)

    def _page_theme_setting(self, page):
        return HOME_PALETTE_SETTING if page == "home" else f"appearance/page_themes/{page}"

    def _install_theme_menu(self):
        menu = self.menuBar().addMenu("Theme")
        for title, whole in (("Entire application", True), ("Current page", False)):
            scope = menu.addMenu(title)
            group = QtWidgets.QActionGroup(scope)
            options = dict(HOME_THEMES)
            if not whole:
                options = {"inherit": "Use application theme", **options}
            for key, label in options.items():
                action = scope.addAction(label.replace("&", "&&"))
                action.setData(key)
                action.setCheckable(True)
                group.addAction(action)
            def refresh(group=group, whole=whole):
                self.settings.sync()
                setting = "appearance/application_theme" if whole else self._page_theme_setting(self._theme_page)
                selected = self.settings.value(setting, "aurora" if whole else "inherit")
                for action in group.actions():
                    action.setChecked(action.data() == selected)
            scope.aboutToShow.connect(refresh)
            group.triggered.connect(lambda action, whole=whole: self._choose_wallpaper(action.data(), whole))

    def _choose_wallpaper(self, key, whole):
        if whole:
            self.settings.setValue("appearance/application_theme", key)
            for page in self.nav_buttons:
                self.settings.remove(self._page_theme_setting(page))
        elif key == "inherit":
            self.settings.remove(self._page_theme_setting(self._theme_page))
        else:
            self.settings.setValue(self._page_theme_setting(self._theme_page), key)
        self.settings.sync()
        for window in QtWidgets.QApplication.topLevelWidgets():
            if isinstance(window, CellUniverseLocalApp) and hasattr(window, "_theme_page"):
                window._apply_page_wallpaper(window._theme_page)

    def _apply_page_wallpaper(self, page):
        self._theme_page = page
        self.settings.sync()
        global_key = self.settings.value("appearance/application_theme")
        key = self.settings.value(self._page_theme_setting(page), global_key)
        surface = self.workspace_surface
        surface.explicit_wallpaper = key in HOME_THEMES
        if not surface.explicit_wallpaper:
            key = "aurora"
        home = self.pages.widget(self.page_keys["home"])
        if page == "home":
            home.set_home_palette(key)
        surface.backdrop.set_wallpaper(key)
        surface._synchronize_backdrop_playback(self.pages.currentIndex())

    def _install_startup_design_menu(self, settings_menu):
        from ..startup.startup_entry import DESIGNS, DESIGN_SETTING, selected_design

        menu = settings_menu.addMenu("Startup animation")
        group = QtWidgets.QActionGroup(menu)
        for design, title in DESIGNS.items():
            action = menu.addAction(title)
            action.setCheckable(True)
            action.setData(design)
            group.addAction(action)

        def refresh_choice():
            self.settings.sync()
            design = selected_design(self.settings.value(DESIGN_SETTING, type=str))
            for action in group.actions():
                if action.data() == design:
                    action.setChecked(True)
                    break

        def save_choice(action):
            self.settings.setValue(DESIGN_SETTING, action.data())
            self.settings.sync()

        group.triggered.connect(save_choice)
        refresh_choice()
        menu.aboutToShow.connect(refresh_choice)

    def _install_quit_action(self, menu):
        # A real QuitRole action owns macOS's app-menu Quit and Cmd+Q. Route
        # both through closeEvent instead of connecting to QApplication.quit.
        self.quit_action = QtWidgets.QAction("Quit Cell Universe Studio", self)
        self.quit_action.setMenuRole(QtWidgets.QAction.QuitRole)
        self.quit_action.setShortcut(QtGui.QKeySequence.Quit)
        self.quit_action.setShortcutContext(QtCore.Qt.ApplicationShortcut)
        self.quit_action.triggered.connect(self.close)
        menu.addAction(self.quit_action)

    def _show_memory_details(self):
        self.memory_monitor.set_enabled(True)
        if not self.memory_monitor.details.isVisible():
            self.memory_monitor.toggle_details()

    def _add_page(self, key: str, widget: QtWidgets.QWidget) -> None:
        self.page_keys[key] = self.pages.addWidget(widget)

    def _build_initializer_panel(self, workspace_id=None) -> QtWidgets.QWidget:
        from ..editor.initial_state_tool import InitialStateBuilder

        builder = InitialStateBuilder(
            settings=self.settings,
            workspace_id=workspace_id or self._workspace_id,
        )
        builder.dataset_open_router = self._open_initializer_source
        builder.monitor_dataset_router = self.open_monitor_dataset
        builder.acquisitionFolderDropped.connect(self._run_initializer_folder)
        builder.datasetChanged.connect(self._refresh_initializer_tabs)
        builder.tabActivationRequested.connect(
            lambda key=builder._workspace_id: self._select_initializer_tab(key)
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

    def _build_algorithm_diagnostics_panel(self):
        from ..replay.hayes_replay import HayesReplayWindow
        from ..algorithms.hayes_integration import build_hayes_command
        return HayesReplayWindow(parent=self, embedded=True,
            context_provider=lambda: (self._existing_initializer()._hayes_demo_context()
                if self._existing_initializer() is not None else {}),
            command_builder=build_hayes_command)

    def open_algorithm_diagnostics(self, *, saved=False):
        page = self.open_page("diagnostics")
        if saved:
            page.choose_trace()
        else:
            page.show_run_dialog()
        return page

    def _build_algorithm_monitor_panel(self) -> QtWidgets.QWidget:
        tabs = MonitorTabs(self._new_algorithm_monitor)
        def refresh(*_):
            entries = [(tabs.widget(i).property("monitorId"), tabs.tabText(i), tabs.tabText(i))
                       for i in range(tabs.count())]
            current = tabs.currentWidget()
            self.monitor_strip.set_sessions(entries, current.property("monitorId") if current else "")
            self._fit_top_navigation(self.appearance_toolbar.width())
        def select(key, close=False):
            for i in range(tabs.count()):
                if tabs.widget(i).property("monitorId") == key:
                    if close:
                        tabs.close_tab(i)
                        refresh()
                    else:
                        started = time.perf_counter()
                        tabs.setCurrentIndex(i)
                        record_event("page_switch", stage="monitor_tab", page="monitor",
                                     instance=hex(id(tabs.widget(i))), tab=key,
                                     elapsed_ms=(time.perf_counter() - started) * 1000)
                        self.open_page("monitor")
                    break
        self.monitor_strip.selectRequested.connect(select)
        self.monitor_strip.closeRequested.connect(lambda key: select(key, close=True))
        def new_tab():
            self.open_page("monitor")
            tabs.new_tab()
        self.monitor_strip.newRequested.connect(new_tab)
        tabs.titles_changed.connect(refresh)
        tabs.currentChanged.connect(refresh)
        refresh()
        return tabs

    @QtCore.pyqtSlot(str)
    def _run_initializer_folder(self, source):
        from ..runtime.run_layout import run_path
        import json

        editor = self._existing_initializer()
        if not editor or not editor.volume_paths or Path(editor.volume_paths[0]).resolve().parent != Path(source):
            return
        session = getattr(editor, "_matched_acquisition_run", None)
        state = None
        if session:
            try:
                state = json.loads(run_path(session, "status.json").read_text()).get("state")
            except (OSError, ValueError):
                pass
        had_monitor = "monitor" in self.page_keys
        if not had_monitor:
            self._add_page("monitor", self._build_algorithm_monitor_panel())
        tabs = self.pages.widget(self.page_keys["monitor"])
        for index in range(tabs.count()):
            page = tabs.widget(index)
            panel = page.assisted_panel
            if (page.is_algorithm_busy() and panel.input_dir.text() == source
                    or getattr(page._continuation_task, "initializer_folder", None) == source):
                return
            if session and session == page.assisted_controller.session_dir and state in {"paused", "needs_review"}:
                self.open_page("monitor").setCurrentWidget(page)
                if state == "paused":
                    page._resume_checked("")
                return
        if had_monitor:
            tabs.new_tab()
        page = tabs.currentWidget()
        if session and state in {"running", "waiting", "ready", "paused", "needs_review", "pause_requested"}:
            page._open_saved_run(str(session))
            if state in {"ready", "paused"}:
                page._resume_checked("")
            return
        ratio = editor._relative_voxel_xyz
        if editor._voxel_scale_origin == "estimated":
            self.open_page("monitor")
        page._drop_continuation(source, initializer_ratio=ratio or ())

    @QtCore.pyqtSlot(str)
    def open_monitor_dataset(self, source):
        # A standalone review has no Monitor owner. Keep its annotations and
        # all previously configured runs while opening the new acquisition.
        had_monitor = "monitor" in self.page_keys
        tabs = self.open_page("monitor")
        if had_monitor:
            tabs.new_tab()
        self.setWindowState(self.windowState() & ~QtCore.Qt.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
        tabs.currentWidget().continuation_drop.dropped.emit(source)

    def _new_algorithm_monitor(self):
        from ..diagnostics.algorithm_monitor import AlgorithmMonitor

        page = AlgorithmMonitor()
        page.initializer_csv_requested.connect(self.open_initializer_csv)
        page.initializer_frame_requested.connect(self.open_initializer_frame)
        page.review_edit_requested.connect(lambda request: self._open_algorithm_review(request, page))
        page.assisted_controller.review_required.connect(lambda request: self._show_algorithm_review_alert(request, page))
        return page

    def _show_algorithm_review_alert(self, _request, page) -> None:
        self.open_page("monitor").setCurrentWidget(page)
        # A Dock attention request complements the native lock-screen alert.
        # It never attempts to unlock the Mac or bypass Focus settings.
        QtWidgets.QApplication.alert(self, 0)

    def _open_algorithm_review(self, request: dict, monitor) -> None:
        """Keep a pending algorithm correction apart from other unsaved edits."""
        from ..editor.algorithm_review import AlgorithmReviewWindow
        for window in self._initializer_windows:
            if isinstance(window, AlgorithmReviewWindow) and (
                window.request.get("request_id") == request.get("request_id")
                and window.request.get("session_dir") == request.get("session_dir")
            ):
                window.show()
                window.raise_()
                window.activateWindow()
                return
        try:
            from ..ui.loading_indicators import page_loading
            with page_loading(self, "Opening algorithm review…"):
                window = AlgorithmReviewWindow(self, request)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot open algorithm review", str(exc))
            return
        window.monitor_page = monitor
        window.correctionSaved.connect(
            lambda path, token=request.get("request_id"), session=request.get("session_dir"):
                monitor.set_review_csv(path, request_id=token, session_dir=session)
        )
        self._initializer_windows.add(window)
        window.show()
        window.raise_()
        window.activateWindow()

    def _build_webgl_tracks_panel(self) -> QtWidgets.QWidget:
        # Archived, external-browser-only panel. No normal navigation factory.
        from ..replay.webgl_tracks import WebGLTracksPanel

        return WebGLTracksPanel()

    def dragEnterEvent(self, event):
        from ..editor.csv_open import csv_inputs_from_mime
        if len(csv_inputs_from_mime(event.mimeData(), check_files=False)) == 1:
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event):
        from ..editor.csv_open import csv_inputs_from_mime
        paths = csv_inputs_from_mime(event.mimeData(), check_files=False)
        if len(paths) != 1:
            return super().dropEvent(event)
        event.acceptProposedAction()
        QtCore.QTimer.singleShot(0, lambda: self.open_initializer_csv(str(paths[0])))

    @QtCore.pyqtSlot(str)
    def open_initializer_csv(self, path):
        from ..ui.loading_indicators import page_loading
        from ..editor.csv_open import open_csv_with_error_dialog
        try:
            self.raise_()
            self.activateWindow()
            with page_loading(self, "Opening CSV in Cell Initializer…") as dialog:
                page = self._open_page("initializer")
                if page is None or not page._algorithm_source_allowed():
                    raise ValueError("The current editor cannot open a dataset while a review is active.")
                open_csv_with_error_dialog(page, Path(path), progress=dialog.setLabelText)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Could not open CSV", str(exc))

    @QtCore.pyqtSlot(str, int)
    def open_initializer_frame(self, directory, frame):
        from ..editor.initial_state_tool import discover_tiff_sequence, infer_tiff_frame_number
        from ..ui.loading_indicators import page_loading

        source = Path(directory).expanduser().resolve()
        try:
            with page_loading(self, f"Opening frame {frame} in Cell Initializer…") as dialog:
                paths = discover_tiff_sequence(source)
                matches = [p for p in paths if infer_tiff_frame_number(p) == frame]
                if len(matches) != 1:
                    raise ValueError(f"Expected one TIFF for frame {frame} in {source}. Found {len(matches)}.")
                self._open_page("initializer")
                editor = self._open_initializer_source(
                    source, lambda target: target.load_tiff_paths(
                        paths, source_path=source, reset_voxel_calibration=True,
                        background_io=True, load_progress=dialog.setLabelText,
                    ),
                )
                if editor is None:
                    self.open_page("monitor")
                    return
                if matches[0] not in editor.volume_paths:
                    raise ValueError(f"Frame {frame} is not available in the loaded TIFF sequence: {matches[0].name}")
                editor._stop_sequence_playback()
                editor.set_sequence_index(editor.volume_paths.index(matches[0]))
        except (OSError, RuntimeError, ValueError) as exc:
            self.open_page("monitor")
            QtWidgets.QMessageBox.warning(self, "Cannot open starting frame", str(exc))

    def open_page(self, key: str) -> QtWidgets.QWidget | None:
        if key in ARCHIVED_PAGE_KEYS:
            return None
        # Existing pages already own their controls and model. Showing a modal
        # progress window for this stack switch forces another full-window paint.
        if self.isVisible() and key in self.page_factories and key not in self.page_keys:
            from ..ui.loading_indicators import page_loading
            with page_loading(self, "Opening page…"):
                return self._open_page(key)
        return self._open_page(key)

    def _open_page(self, key):
        started = time.perf_counter()
        index = self.page_keys.get(key)
        created = index is None
        if index is None and key in self.page_factories:
            self._add_page(key, self.page_factories[key]())
            index = self.page_keys.get(key)
        if index is None:
            return
        page = self.pages.widget(index)
        switching = (not page.isVisible() or self.pages.currentWidget() is not page
                     or getattr(self, "_theme_page", None) != key)
        built = time.perf_counter()
        if switching:
            self._page_glass.prepare_page(page)
        prepared = time.perf_counter()
        if switching and key in {"initializer", "lineage_creator"} and hasattr(page, "prepare_native_glass_before_show"):
            page.prepare_native_glass_before_show()
        hosts = time.perf_counter()
        self.pages.setCurrentIndex(index)
        shown = time.perf_counter()
        if switching:
            self._apply_page_wallpaper(key)
        wallpaper = time.perf_counter()
        if key == "home" and hasattr(page, "refresh_storage"):
            page.refresh_storage(force=False)
        storage = time.perf_counter()
        for button_key, button in getattr(self, "nav_buttons", {}).items():
            button.setChecked(button_key == key)
        self._fit_top_navigation(self.appearance_toolbar.width())
        finished = time.perf_counter()
        instance = hex(id(page))
        record_event("page_switch", stage="visible", instance=instance, page=key,
                     created=created, switching=switching, elapsed_ms=(finished - started) * 1000,
                     build_ms=(built - started) * 1000, glass_ms=(prepared - built) * 1000,
                     native_hosts_ms=(hosts - prepared) * 1000, stack_ms=(shown - hosts) * 1000,
                     wallpaper_ms=(wallpaper - shown) * 1000, storage_ms=(storage - wallpaper) * 1000,
                     navigation_ms=(finished - storage) * 1000)
        if switching:
            self._pending_page_timing = (instance, key, started, finished)
            self._page_shown_timer.start(0)
        return page

    def _synchronize_page_glass_after_show(self, page: QtWidgets.QWidget) -> None:
        if self.pages.currentWidget() is not page:
            return
        timing, self._pending_page_timing = self._pending_page_timing, None
        resumed = time.perf_counter()
        self._page_glass.synchronize_page(page)
        synced = time.perf_counter()
        if hasattr(page, "synchronize_native_glass_after_show"):
            page.synchronize_native_glass_after_show()
        if timing is not None and timing[0] == hex(id(page)):
            instance, key, started, finished = timing
            now = time.perf_counter()
            record_event("page_switch", stage="event_loop", page=key, instance=instance,
                         elapsed_ms=(now - started) * 1000, waiting_ms=(resumed - finished) * 1000,
                         glass_ms=(synced - resumed) * 1000, native_hosts_ms=(now - synced) * 1000)
        initializer_index = self.page_keys.get("initializer")
        if (
            initializer_index is not None
            and self.pages.widget(initializer_index) is page
        ):
            # Run after the stacked page and its native glass have really been
            # shown. A refresh sent before this point can be consumed while the
            # Vispy canvas still has no visible backing surface.
            self._queue_initializer_display_refresh(page, delays=(0, 96), redraw_only=True)
        elif self.page_keys.get("lineage_creator") is not None and page is self.pages.widget(self.page_keys["lineage_creator"]):
            self._queue_initializer_display_refresh(page, delays=(0, 96), redraw_only=True)

    def _queue_initializer_display_refresh(
        self,
        page: QtWidgets.QWidget,
        *,
        delays: tuple[int, ...] = (0, 96, 240),
        redraw_only: bool = False,
    ) -> None:
        """Request redraws on later event turns while ``page`` stays visible."""

        self._initializer_display_refresh_serial += 1
        serial = self._initializer_display_refresh_serial
        for delay in delays:
            timer = QtCore.QTimer(page)
            timer.setSingleShot(True)
            timer.setProperty("refreshSerial", serial)
            timer.setProperty("redrawOnly", redraw_only)
            timer.timeout.connect(self._on_initializer_refresh_timeout)
            timer.timeout.connect(timer.deleteLater)
            timer.start(max(0, int(delay)))

    @QtCore.pyqtSlot()
    def _on_initializer_refresh_timeout(self):
        # Qt disconnects this slot with the window and destroys the timer
        # with its page, even if the tab is closed during the redraw delay.
        timer = self.sender()
        self._deliver_initializer_display_refresh(timer.parent(), timer.property("refreshSerial"),
                                                 redraw_only=timer.property("redrawOnly"))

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
        *,
        redraw_only: bool = False,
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
        if redraw_only:
            # InitialStateBuilder.showEvent already refreshes the image slice
            # at 0 and 80 ms. After glass placement only resume presentation,
            # without issuing two more batches of image layer refreshes.
            from ..runtime.canvas_refresh import request_canvas_redraw
            started = time.perf_counter()
            editor = getattr(page, "editor", page)
            try:
                viewer = editor._napari_qt_viewer_widget()
                canvas = getattr(viewer, "canvas", None)
                native = getattr(canvas, "native", None)
                ready = native is not None and native.isVisible()
            except (AttributeError, RuntimeError):
                ready = False  # A tab can replace its Qt viewer during a seek.
            if ready:
                accepted = request_canvas_redraw(canvas, native=native, resume=True)
                record_event("page_switch", stage="canvas", instance=hex(id(page)),
                             elapsed_ms=(time.perf_counter() - started) * 1000, accepted=accepted)
                if accepted:
                    return
        refresh = getattr(page, "_schedule_display_refresh", None)
        if callable(refresh):
            refresh()
        page.update()

    def _refresh_initializer_tabs(self):
        from ..editor.frame_information import initializer_tab_title

        entries = []
        has_dataset = False
        for key, editor in self._initializer_editors.items():
            images = getattr(editor, "volume_paths", ())
            source = getattr(editor, "volume_source_path", None)
            if images and source:
                has_dataset = True
                title = initializer_tab_title(editor, images[0], source)
                tooltip = str(getattr(editor, "_gallery_result_source", None) or source)
            elif getattr(editor, "cells", ()):
                has_dataset = True
                title, tooltip = "Recovered cells", "Cells recovered without their source TIFF files"
            else:
                title, tooltip = "New dataset", "Open a TIFF sequence or GT CSV"
            entries.append((key, title, tooltip))
        show_tabs = has_dataset or len(entries) > 1
        self.set_initializer_tabs(entries if show_tabs else [], self._active_initializer_id)

    def _select_initializer_tab(self, key):
        started = time.perf_counter()
        editor = self._initializer_editors.get(key)
        if editor is None:
            return None
        self._active_initializer_id = key
        self.page_keys["initializer"] = self.pages.indexOf(editor)
        # Dataset changes already publish fresh titles. On selection only
        # move the highlight, then fit the navigation once in open_page.
        entries = self.initializer_tabs.entries
        if any(entry[0] == key for entry in entries):
            self.initializer_tabs.set_sessions(entries, key)
        else:
            self._refresh_initializer_tabs()
        record_event("page_switch", stage="dataset_tab", page="initializer", tab=key,
                     instance=hex(id(editor)), elapsed_ms=(time.perf_counter() - started) * 1000)
        return self.open_page("initializer")

    def _new_initializer_tab(self):
        started = time.perf_counter()
        key = f"{self._workspace_id}_{uuid4().hex}"
        editor = self._build_initializer_panel(key)
        self.pages.addWidget(editor)
        self._initializer_editors[key] = editor
        record_event("page_switch", stage="create_tab", page="initializer", tab=key,
                     instance=hex(id(editor)), elapsed_ms=(time.perf_counter() - started) * 1000)
        return self._select_initializer_tab(key)

    def _close_initializer_tab(self, key):
        editor = self._initializer_editors.get(key)
        if editor is None or getattr(editor, "_tab_loading", False):
            return False
        current_page = self.pages.currentWidget()
        if not editor.close():
            return False
        viewer = getattr(editor, "napari_viewer", None)
        if viewer is not None:
            viewer.close()
            editor.napari_viewer = None
        remaining_pages = {name: self.pages.widget(index) for name, index in self.page_keys.items()
                           if name != "initializer"}
        keys = list(self._initializer_editors)
        position = keys.index(key)
        del self._initializer_editors[key]
        self.pages.removeWidget(editor)
        editor.deleteLater()
        for name, widget in remaining_pages.items():
            self.page_keys[name] = self.pages.indexOf(widget)
        if not self._initializer_editors:
            # A kept draft still belongs to the tab that the user just closed.
            self._active_initializer_id = f"{self._workspace_id}_{uuid4().hex}"
            replacement = self._build_initializer_panel(self._active_initializer_id)
            self._initializer_editors[self._active_initializer_id] = replacement
            self.pages.addWidget(replacement)
        elif key == self._active_initializer_id:
            remaining = list(self._initializer_editors)
            self._active_initializer_id = remaining[min(position, len(remaining) - 1)]
        active = self._initializer_editors[self._active_initializer_id]
        self.page_keys["initializer"] = self.pages.indexOf(active)
        if current_page is editor:
            self.open_page("initializer")
        self._refresh_initializer_tabs()
        return True

    def _open_initializer_source(self, source, load, *, annotation=False, paths=(), gallery_id=None):
        """Route the entire import (images AND annotations) into one editor."""
        source = Path(source).expanduser().absolute()
        selected_files = tuple(Path(p).expanduser().absolute() for p in paths)
        identity = ("gallery", source, gallery_id) if gallery_id else ("tiff", source, selected_files)
        for key, editor in self._initializer_editors.items():
            images = getattr(editor, "volume_paths", ())
            if not images:
                continue
            if annotation:
                matches = (getattr(editor, "_tab_source", None) == ("csv", source)
                           or source in getattr(editor, "_gallery_csv_sources", {}))
            else:
                tab_source = getattr(editor, "_tab_source", None)
                matches = (tab_source == identity if tab_source else
                           not gallery_id and source == editor.volume_source_path and not selected_files)
            if matches:
                return self._select_initializer_tab(key)
        previous = self._active_initializer_id
        active = self._initializer_editors[previous]
        create_tab = bool(getattr(active, "volume_paths", ()) or getattr(active, "cells", ())
                          or getattr(active, "_tab_loading", False))
        editor = self._new_initializer_tab() if create_tab else self._select_initializer_tab(previous)
        target_key = self._active_initializer_id
        editor._tab_loading = True
        loaded = False
        try:
            loaded = bool(load(editor))
            if loaded:
                editor._tab_source = ("csv", source) if annotation else identity
                return editor
        finally:
            editor._tab_loading = False
            if not loaded and create_tab:
                self._close_initializer_tab(target_key)
                if previous in self._initializer_editors:
                    self._select_initializer_tab(previous)
            self._refresh_initializer_tabs()
        return None

    def _existing_initializer(self):
        """Return the already-open Initializer without creating a new page."""
        index = self.page_keys.get("initializer")
        if index is None:
            return None
        widget = self.pages.widget(index)
        return widget if hasattr(widget, "prepare_for_application_close") else None

    def _algorithm_allows_close(self) -> bool:
        index = self.page_keys.get("monitor")
        if index is None:
            return True
        monitor = self.pages.widget(index)
        busy = getattr(monitor, "is_algorithm_busy", None)
        if not callable(busy) or not busy():
            return True
        self.open_page("monitor")
        notice = getattr(self, "_algorithm_close_notice", None)
        if notice is None:
            notice = QtWidgets.QMessageBox(self)
            notice.setWindowTitle("Algorithm is running")
            notice.setIcon(QtWidgets.QMessageBox.Information)
            notice.setText("Pause the algorithm before closing Studio.")
            notice.setInformativeText("Choose Pause in Algorithm Monitor. Close after the current frame is saved.")
            notice.setStandardButtons(QtWidgets.QMessageBox.Ok)
            notice.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            notice.finished.connect(lambda *_: setattr(self, "_algorithm_close_notice", None))
            self._algorithm_close_notice = notice
            notice.open()
        else:
            notice.raise_()
        return False

    def eventFilter(self, watched, event):
        if (watched is QtWidgets.QApplication.instance()
                # Qt 5's application Quit event (20) is not exposed by PyQt5.
                and event.type() == QtCore.QEvent.Type(20)
                and not self._algorithm_allows_close()):
            event.ignore()
            return True
        return super().eventFilter(watched, event)

    def closeEvent(self, event) -> None:
        if not self._algorithm_allows_close():
            event.ignore()
            return
        monitor_index = self.page_keys.get("monitor")
        if monitor_index is not None:
            monitor = self.pages.widget(monitor_index)
            prepare_close = getattr(monitor, "prepare_for_application_close", None)
            if callable(prepare_close) and not prepare_close():
                event.ignore()
                return
        self._cancel_dataset_preparation()
        video_index = self.page_keys.get("video")
        if video_index is not None and not self.pages.widget(video_index).prepare_for_application_close():
            event.ignore()
            return
        editors = [editor for editor in self._initializer_editors.values()
                   if hasattr(editor, "prepare_for_application_close")]
        lineage_index = self.page_keys.get("lineage_creator")
        if lineage_index is not None and not self.pages.widget(lineage_index).prepare_for_application_close():
            self.pages.setCurrentIndex(lineage_index)
            event.ignore()
            return
        approved = []
        for editor in [*editors, *(window.builder for window in self._initializer_windows)]:
            if not editor.prepare_for_application_close():
                for prior in approved:
                    prior._close_approved = False
                event.ignore()
                return
            approved.append(editor)
        for editor in editors:
            if not editor.close():
                for prior in approved:
                    prior._close_approved = False
                event.ignore()
                return
        if lineage_index is not None:
            self.pages.widget(lineage_index).close_editor()
        # Review windows own frame loaders and recovery hooks. Close their
        # editor explicitly before the application destroys child widgets.
        from ..editor.algorithm_review import AlgorithmReviewWindow
        for window in list(self._initializer_windows):
            if isinstance(window, AlgorithmReviewWindow) and not window.close():
                event.ignore()
                return
        diagnostics_index = self.page_keys.get("diagnostics")
        if diagnostics_index is not None:
            diagnostics = self.pages.widget(diagnostics_index)
            if hasattr(diagnostics, "shutdown"):
                diagnostics.shutdown()
                diagnostics.close()
        if monitor_index is not None:
            if not self.pages.widget(monitor_index).close():
                event.ignore()
                return
        self.memory_monitor.shutdown()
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
        self._page_shown_timer.start(0)

    def hideEvent(self, event) -> None:
        self._appearance_poll_timer.stop()
        self._remove_top_navigation_glass()
        super().hideEvent(event)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.ActivationChange and self.isActiveWindow() and hasattr(self, "_theme_page"):
            self._apply_page_wallpaper(self._theme_page)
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
            tint = (0.12, 0.10, 0.18, 0.10)
        else:
            tint = (0.94, 0.97, 1.00, 0.16)
        self._top_native_glass_result = apply_macos_vibrancy(
            toolbar,
            corner_radius=18.0,
            tint_red=tint[0],
            tint_green=tint[1],
            tint_blue=tint[2],
            tint_alpha=tint[3],
            dark_theme=theme_is_dark,
            clear_style=True,
            behind_window=False,
        )
        set_native_glass_state(toolbar, self._top_native_glass_result)

    def _remove_top_navigation_glass(self) -> None:
        toolbar = getattr(self, "appearance_toolbar", None)
        if toolbar is not None and self._top_native_glass_result:
            remove_macos_vibrancy(toolbar)
            set_native_glass_state(toolbar, 0)
        self._top_native_glass_result = 0
        self._top_native_glass_install_pending = False

    def _refresh_all_glass_materials(self) -> None:
        """Recreate native material after macOS changes light or dark appearance."""

        if not os.environ.get("CELL_GENESIS_APP_CONTENTS"):
            return
        self._remove_top_navigation_glass()
        self._page_glass.remove_all()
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
        def load(editor):
            return editor.open_gallery_dataset(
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

        initializer = self._open_initializer_source(record.tiff_path, load, gallery_id=record.dataset_id)
        if serial != self._gallery_request_serial:
            return
        self._pending_gallery_record = None
        self._pending_gallery_pane_count = None
        self._close_dataset_progress_dialog()
        if initializer is not None:
            initializer._tab_gallery_title = " ".join(record.title.split())
            self._refresh_initializer_tabs()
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
        toolbar = FloatingNavigationBar("Appearance", self)
        toolbar.setObjectName("AppearanceBar")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        toolbar.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        toolbar.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        toolbar.setAutoFillBackground(False)
        toolbar.setFixedHeight(46)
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
            ("diagnostics", "Diagnostics"),
            ("video", "Video Export"),
        ]
        self.monitor_strip = InitializerTabStrip(page_key="monitor")
        self.monitor_strip.tabs.setAccessibleName("Open algorithm monitors")
        self.monitor_strip.add_button.setAccessibleName("New algorithm monitor")
        self.monitor_strip.add_button.setToolTip("Open a new algorithm monitor")
        self.initializer_tabs = InitializerTabStrip()
        for strip in (self.initializer_tabs, self.monitor_strip):
            strip.revealWidthChanged.connect(self._size_navigation_area)
            strip.revealFinished.connect(self._refit_after_group_animation)
        self.initializer_tabs.selectRequested.connect(self._select_initializer_tab)
        self.initializer_tabs.newRequested.connect(self._new_initializer_tab)
        self.initializer_tabs.closeRequested.connect(self._close_initializer_tab)
        for key, label in nav_specs:
            button = GlassNavButton(label, page_key=key)
            button.setObjectName("NavButton")
            button.setCheckable(True)
            if key == "initializer":
                button.clicked.connect(self._click_initializer_group)
            elif key == "monitor":
                button.clicked.connect(self._click_monitor_group)
            else:
                button.clicked.connect(lambda checked=False, page_key=key: self.open_page(page_key))
            self.nav_buttons[key] = button

        nav_buttons = QtWidgets.QWidget()
        nav_buttons.setObjectName("NavigationButtons")
        nav_layout = QtWidgets.QHBoxLayout(nav_buttons)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(6)
        self._page_button_layout = nav_layout
        for key, button in self.nav_buttons.items():
            if key in {"initializer", "monitor"}:
                group_layout = QtWidgets.QHBoxLayout()
                group_layout.setContentsMargins(0, 0, 0, 0)
                group_layout.setSpacing(0)
                group_layout.addWidget(button)
                group_layout.addWidget(self.initializer_tabs if key == "initializer" else self.monitor_strip)
                nav_layout.addLayout(group_layout)
            else:
                nav_layout.addWidget(button)

        navigation_area = QtWidgets.QWidget()
        navigation_area.setObjectName("NavigationArea")
        self._navigation_area = navigation_area
        navigation_layout = QtWidgets.QHBoxLayout(navigation_area)
        navigation_layout.setContentsMargins(0, 0, 0, 0)
        navigation_layout.setSpacing(12)
        navigation_layout.addWidget(title)
        navigation_layout.addWidget(nav_buttons)

        appearance_label = QtWidgets.QLabel("Appearance")
        appearance_label.setObjectName("MutedLabel")
        self._appearance_label = appearance_label

        self.theme_combo = AppearanceComboBox()
        self.theme_combo.setAccessibleName("Appearance")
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

        self.visual_style_combo = AppearanceComboBox()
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
        self._appearance_controls = appearance_area
        appearance_layout = QtWidgets.QHBoxLayout(appearance_area)
        appearance_layout.setContentsMargins(0, 0, 0, 0)
        appearance_layout.setSpacing(6)
        appearance_layout.addWidget(self.visual_style_combo)
        appearance_layout.addWidget(appearance_label)
        appearance_layout.addWidget(self.theme_combo)

        bar_contents = QtWidgets.QWidget()
        bar_contents.setObjectName("NavigationBarContents")
        bar_layout = QtWidgets.QHBoxLayout(bar_contents)
        bar_layout.setContentsMargins(0, 0, 0, 0)
        bar_layout.setSpacing(0)
        bar_layout.addWidget(navigation_area)
        bar_layout.addStretch(1)
        bar_layout.addWidget(appearance_area)
        self._navigation_row = bar_layout
        toolbar.set_content_widget(bar_contents)
        toolbar.widthChanged.connect(self._fit_top_navigation)

    def set_initializer_tabs(self, entries, active_id):
        self.initializer_tabs.set_sessions(entries, active_id)
        self._update_initializer_group()

    def _click_monitor_group(self):
        active = self.page_keys.get("monitor") == self.pages.currentIndex()
        self.monitor_strip.set_expanded(not self.monitor_strip.expanded if active else True)
        self.open_page("monitor")

    def _click_initializer_group(self):
        strip = self.initializer_tabs
        if strip.entries:
            strip.set_expanded(not strip.expanded)
            self._update_initializer_group()
        self.open_page("initializer")

    def _update_initializer_group(self):
        strip = self.initializer_tabs
        button = self.nav_buttons["initializer"]
        tip = "Cell Initializer"
        if strip.entries:
            verb = "Collapse" if strip.expanded else "Expand"
            tip = f"{verb} dataset tabs ({len(strip.entries)})"
        button.set_group_chip(bool(strip.entries), strip.expanded)
        button.setToolTip(tip)
        button.setAccessibleDescription(tip)
        self._fit_top_navigation(self.appearance_toolbar.width())

    def _size_navigation_area(self):
        if hasattr(self, "_page_buttons_width"):
            visible_tabs = sum(strip.width() for strip in (self.initializer_tabs, self.monitor_strip)
                               if not strip.isHidden())
            self._navigation_area.setFixedWidth(self._page_buttons_width + visible_tabs)

    def _refit_after_group_animation(self):
        self._fit_top_navigation(self.appearance_toolbar.width())

    def _fit_top_navigation(self, width):
        buttons = list(self.nav_buttons.values())
        monitor = self.nav_buttons["monitor"]
        strips = (self.initializer_tabs, self.monitor_strip)
        self.initializer_tabs.set_page_active(self.nav_buttons["initializer"].isChecked())
        self.monitor_strip.set_page_active(monitor.isChecked())
        monitor.set_group_chip(bool(self.monitor_strip.entries), self.monitor_strip.expanded)
        gaps = (len(buttons) - 1) * self._page_button_layout.spacing()
        full = gaps + sum(button.width_for_label(button.text()) for button in buttons)
        icons = gaps + sum(button.width_for_label("") for button in buttons)
        title_width = self._navigation_title.sizeHint().width() + self._navigation_area.layout().spacing()
        desired_widths = [strip.preferred_width() for strip in strips]
        minimum_widths = [strip.minimum_width() for strip in strips]
        desired_tabs = sum(desired_widths)
        minimum_tabs = sum(minimum_widths)
        appearance_gap = self._appearance_controls.layout().spacing()
        selectors = sum(combo.sizeHint().expandedTo(combo.minimumSize()).width()
                        for combo in (self.visual_style_combo, self.theme_combo)) + appearance_gap
        caption_width = self._appearance_label.sizeHint().width() + appearance_gap
        # Nine pixels of toolbar inset on each side, plus a gap before Appearance.
        available = width - 18
        stacked = icons + minimum_tabs + 8 + selectors > available
        row_budget = available if stacked else available - selectors - 8
        # At normal widths, lend the space for the Appearance caption to dataset
        # tabs as well. Both selectors remain usable at every width.
        caption = stacked or full + desired_tabs + caption_width <= row_budget
        self._appearance_label.setVisible(caption)
        self._appearance_controls.setFixedWidth(selectors + (caption_width if caption else 0))
        budget = row_budget - (caption_width if caption and not stacked else 0)

        show_title = full + desired_tabs + title_width <= budget
        self._navigation_title.setVisible(show_title)
        compact_pages = full + desired_tabs > budget
        for button in buttons:
            button.set_compact(compact_pages, show_selected=False)

        used = gaps + sum(button.width() for button in buttons) + (title_width if show_title else 0)
        self._page_buttons_width = used
        # Keep each group's + and overflow button reachable. Share spare
        # room between groups in proportion to their remaining tab widths.
        free = max(0, budget - used - minimum_tabs)
        unmet = max(0, desired_tabs - minimum_tabs)
        for strip, preferred, minimum in zip(strips, desired_widths, minimum_widths):
            extra = preferred - minimum
            share = min(extra, free * extra // unmet) if unmet else 0
            strip.fit_width(minimum + share)
            free -= share
            unmet -= extra
        self._size_navigation_area()
        direction = QtWidgets.QBoxLayout.TopToBottom if stacked else QtWidgets.QBoxLayout.LeftToRight
        self._navigation_row.setDirection(direction)
        self.appearance_toolbar.setFixedHeight(80 if stacked else 46)

        # Large displays can lend more than the usual floating bar width to
        # long groups. Only the screen and actual tab widths bound this row.
        preferred = full + desired_tabs + selectors + caption_width + 26 if desired_tabs else 0
        toolbar = self.appearance_toolbar
        if toolbar.property("datasetNavigationWidth") != preferred:
            toolbar.setProperty("datasetNavigationWidth", preferred)
            if hasattr(self, "workspace_surface"):
                self.workspace_surface._layout_pages()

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
        # Bootstrap already styled the application before constructing the editor.
        # Reapplying QSS here synchronously repolishes every hidden editor control.
        if app.property("cellGenesisTheme") != theme_name:
            apply_theme(app, theme_name)
        if hasattr(self, "workspace_surface"):
            self.workspace_surface._synchronize_backdrop_playback(self.pages.currentIndex())
        QtCore.QTimer.singleShot(0, self._refresh_all_glass_materials)


def run_app() -> int:
    from .bootstrap import run_app as run_branded_app

    return run_branded_app()


def main() -> int:
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
