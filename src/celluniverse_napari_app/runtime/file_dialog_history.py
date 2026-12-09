from __future__ import annotations

from pathlib import Path

from qtpy import QtCore, QtWidgets


SETTINGS_PREFIX = "file_dialog/last_directory"


def _settings_key(category: str) -> str:
    safe_category = "".join(
        character if character.isalnum() or character in {"_", "-"} else "_"
        for character in category.strip().casefold()
    )
    return f"{SETTINGS_PREFIX}/{safe_category or 'general'}"


def _fallback_directory(fallback: str | Path | None) -> Path:
    if fallback is None or not str(fallback).strip():
        return Path.home()
    candidate = Path(fallback).expanduser().resolve(strict=False)
    if candidate.is_dir():
        return candidate
    if candidate.parent.is_dir():
        return candidate.parent
    return Path.home()


def remembered_directory(category: str, fallback: str | Path | None = None) -> Path:
    saved = str(QtCore.QSettings().value(_settings_key(category), "")).strip()
    if saved:
        candidate = Path(saved).expanduser().resolve(strict=False)
        if candidate.is_dir():
            return candidate
    return _fallback_directory(fallback)


def _dialog_location(
    category: str, fallback: str | Path | None, prefer_current: bool,
) -> tuple[Path, str | None]:
    """For a populated path field, open its directory and select its own filename."""
    if prefer_current and fallback and str(fallback).strip():
        # Preserve the displayed folder if its file is a symlink to a release
        # elsewhere. A missing output may still have an existing parent.
        current = Path(fallback).expanduser().absolute()
        if current.is_dir():
            return current, None
        for directory in current.parents:
            if directory.is_dir():
                return directory, current.name if directory == current.parent else None
    return remembered_directory(category, fallback), None


def remember_directory(category: str, directory: str | Path) -> None:
    candidate = Path(directory).expanduser().resolve(strict=False)
    if candidate.is_file():
        candidate = candidate.parent
    if not candidate.is_dir():
        return
    settings = QtCore.QSettings()
    settings.setValue(_settings_key(category), str(candidate))
    settings.sync()


def remember_path_parent(category: str, path: str | Path) -> None:
    candidate = Path(path).expanduser().resolve(strict=False)
    remember_directory(category, candidate if candidate.is_dir() else candidate.parent)


def _remember_dialog_location(
    dialog: QtWidgets.QFileDialog,
    category: str,
    selected_path: str | None,
) -> None:
    if selected_path:
        remember_path_parent(category, selected_path)
        return
    directory = dialog.directory().absolutePath()
    if directory:
        remember_directory(category, directory)


def choose_open_file(
    parent: QtWidgets.QWidget,
    title: str,
    category: str,
    fallback: str | Path | None = None,
    name_filter: str = "All files (*)",
    *,
    prefer_current: bool = False,
) -> str:
    directory, filename = _dialog_location(category, fallback, prefer_current)
    dialog = QtWidgets.QFileDialog(
        parent,
        title,
        str(directory),
        name_filter,
    )
    dialog.setFileMode(QtWidgets.QFileDialog.ExistingFile)
    dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptOpen)
    if filename is not None:
        dialog.selectFile(filename)
    accepted = dialog.exec_() == QtWidgets.QDialog.Accepted
    selected = dialog.selectedFiles()[0] if accepted and dialog.selectedFiles() else ""
    _remember_dialog_location(dialog, category, selected or None)
    return selected


def choose_open_files(
    parent: QtWidgets.QWidget,
    title: str,
    category: str,
    fallback: str | Path | None = None,
    name_filter: str = "All files (*)",
) -> list[str]:
    dialog = QtWidgets.QFileDialog(
        parent, title, str(remembered_directory(category, fallback)), name_filter
    )
    dialog.setFileMode(QtWidgets.QFileDialog.ExistingFiles)
    dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptOpen)
    accepted = dialog.exec_() == QtWidgets.QDialog.Accepted
    selected = dialog.selectedFiles() if accepted else []
    _remember_dialog_location(dialog, category, selected[0] if selected else None)
    return selected


def choose_directory(
    parent: QtWidgets.QWidget,
    title: str,
    category: str,
    fallback: str | Path | None = None,
    *,
    prefer_current: bool = False,
) -> str:
    directory, _ = _dialog_location(category, fallback, prefer_current)
    dialog = QtWidgets.QFileDialog(
        parent,
        title,
        str(directory),
    )
    dialog.setFileMode(QtWidgets.QFileDialog.Directory)
    dialog.setOption(QtWidgets.QFileDialog.ShowDirsOnly, True)
    dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptOpen)
    accepted = dialog.exec_() == QtWidgets.QDialog.Accepted
    selected = dialog.selectedFiles()[0] if accepted and dialog.selectedFiles() else ""
    _remember_dialog_location(dialog, category, selected or None)
    return selected


def choose_save_file(
    parent: QtWidgets.QWidget,
    title: str,
    category: str,
    fallback: str | Path | None = None,
    name_filter: str = "All files (*)",
    *,
    prefer_current: bool = False,
) -> str:
    fallback_path = Path(fallback).expanduser() if fallback and str(fallback).strip() else None
    directory, filename = _dialog_location(category, fallback_path, prefer_current)
    dialog = QtWidgets.QFileDialog(
        parent,
        title,
        str(directory),
        name_filter,
    )
    dialog.setFileMode(QtWidgets.QFileDialog.AnyFile)
    dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptSave)
    if not prefer_current and fallback_path is not None:
        filename = fallback_path.name
    if filename:
        dialog.selectFile(filename)
    accepted = dialog.exec_() == QtWidgets.QDialog.Accepted
    selected = dialog.selectedFiles()[0] if accepted and dialog.selectedFiles() else ""
    _remember_dialog_location(dialog, category, selected or None)
    return selected
