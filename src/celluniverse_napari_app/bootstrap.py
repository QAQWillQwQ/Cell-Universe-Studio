from __future__ import annotations

import os
import sys
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets


APP_NAME = "Cell Genesis Studio"
ICON_FILENAME = "CellGenesisStudio.png"
SPLASH_SIZE = 240


def application_icon_path() -> Path | None:
    """Return the packaged icon or the source icon during development."""
    candidates: list[Path] = []
    contents = os.environ.get("CELL_GENESIS_APP_CONTENTS")
    if contents:
        candidates.append(Path(contents) / "Resources" / ICON_FILENAME)
    candidates.append(Path(__file__).resolve().parent / "resources" / ICON_FILENAME)
    return next((path for path in candidates if path.is_file()), None)


def _configure_hardware_opengl() -> None:
    """Request native OpenGL before Qt creates the application object."""
    if QtWidgets.QApplication.instance() is not None:
        return
    os.environ.setdefault("QT_OPENGL", "desktop")
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_UseDesktopOpenGL, True)
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts, True)


def configure_application(app: QtWidgets.QApplication, icon_path: Path | None) -> None:
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName("CellUniverse")
    app.setOrganizationDomain("celluniverse.org")
    if icon_path is not None:
        app.setWindowIcon(QtGui.QIcon(str(icon_path)))


def create_startup_splash(icon_path: Path | None) -> QtWidgets.QSplashScreen | None:
    if icon_path is None:
        return None
    pixmap = QtGui.QPixmap(str(icon_path))
    if pixmap.isNull():
        return None
    pixmap = pixmap.scaled(
        SPLASH_SIZE,
        SPLASH_SIZE,
        QtCore.Qt.KeepAspectRatio,
        QtCore.Qt.SmoothTransformation,
    )
    splash = QtWidgets.QSplashScreen(
        pixmap,
        QtCore.Qt.WindowStaysOnTopHint | QtCore.Qt.FramelessWindowHint,
    )
    splash.setWindowIcon(QtGui.QIcon(str(icon_path)))
    return splash


def run_app() -> int:
    _configure_hardware_opengl()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    icon_path = application_icon_path()
    configure_application(app, icon_path)

    splash = create_startup_splash(icon_path)
    if splash is not None:
        splash.show()
        app.processEvents()

    # Keep the large Napari application imports after the splash is visible.
    from .local_app import CellUniverseLocalApp
    from .theme import apply_theme

    apply_theme(app, "dark")
    window = CellUniverseLocalApp()
    window.show()
    if splash is not None:
        splash.finish(window)
        splash.deleteLater()
    return int(app.exec_())


def main() -> int:
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
