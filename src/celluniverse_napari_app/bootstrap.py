from __future__ import annotations

import os
import sys
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets


APP_NAME = "Cell Genesis Studio"
ICON_FILENAME = "CellGenesisStudio.png"
WORKSPACE_ICON_FILENAMES = (
    "WorkspaceEnergyPod.png",
    "WorkspaceOrganicRing.png",
)
SPLASH_SIZE = 240
DOCK_ICON_SIZE = 512
DOCK_ICON_INSET = 18
DOCK_ICON_CORNER_RADIUS = 96


def application_icon_path() -> Path | None:
    """Return the packaged icon or the source icon during development."""
    candidates: list[Path] = []
    contents = os.environ.get("CELL_GENESIS_APP_CONTENTS")
    if contents:
        candidates.append(Path(contents) / "Resources" / ICON_FILENAME)
    candidates.append(Path(__file__).resolve().parent / "resources" / ICON_FILENAME)
    return next((path for path in candidates if path.is_file()), None)


def workspace_icon_path(workspace_number: int) -> Path | None:
    filename = WORKSPACE_ICON_FILENAMES[(max(2, workspace_number) - 2) % len(WORKSPACE_ICON_FILENAMES)]
    candidates: list[Path] = []
    contents = os.environ.get("CELL_GENESIS_APP_CONTENTS")
    if contents:
        candidates.append(Path(contents) / "Resources" / filename)
    candidates.append(Path(__file__).resolve().parent / "resources" / filename)
    return next((path for path in candidates if path.is_file()), None)


def rounded_dock_icon(path: Path | None, workspace_number: int | None = None) -> QtGui.QIcon:
    """Build the runtime Dock icon with transparent macOS style corners."""
    pixmap = QtGui.QPixmap(str(path)) if path is not None else QtGui.QPixmap()
    if pixmap.isNull():
        fallback = application_icon_path()
        pixmap = (
            QtGui.QPixmap(str(fallback))
            if fallback is not None
            else QtGui.QPixmap(DOCK_ICON_SIZE, DOCK_ICON_SIZE)
        )
    pixmap = pixmap.scaled(
        DOCK_ICON_SIZE - (DOCK_ICON_INSET * 2),
        DOCK_ICON_SIZE - (DOCK_ICON_INSET * 2),
        QtCore.Qt.KeepAspectRatioByExpanding,
        QtCore.Qt.SmoothTransformation,
    )
    canvas = QtGui.QPixmap(DOCK_ICON_SIZE, DOCK_ICON_SIZE)
    canvas.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(canvas)
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    icon_rect = QtCore.QRectF(
        DOCK_ICON_INSET,
        DOCK_ICON_INSET,
        DOCK_ICON_SIZE - (DOCK_ICON_INSET * 2),
        DOCK_ICON_SIZE - (DOCK_ICON_INSET * 2),
    )
    mask = QtGui.QPainterPath()
    mask.addRoundedRect(icon_rect, DOCK_ICON_CORNER_RADIUS, DOCK_ICON_CORNER_RADIUS)
    painter.setClipPath(mask)
    painter.drawPixmap(icon_rect.toRect(), pixmap)
    painter.setClipping(False)
    if workspace_number is None:
        painter.end()
        return QtGui.QIcon(canvas)
    diameter = 112
    margin = 28
    badge = QtCore.QRectF(
        DOCK_ICON_SIZE - diameter - margin,
        DOCK_ICON_SIZE - diameter - margin,
        diameter,
        diameter,
    )
    painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 225), 5))
    painter.setBrush(QtGui.QColor(25, 25, 31, 235))
    painter.drawEllipse(badge)
    font = QtGui.QFont()
    font.setBold(True)
    font.setPixelSize(58 if workspace_number < 10 else 44)
    painter.setFont(font)
    painter.setPen(QtGui.QColor(255, 255, 255))
    painter.drawText(badge, QtCore.Qt.AlignCenter, str(workspace_number))
    painter.end()
    return QtGui.QIcon(canvas)


def numbered_workspace_icon(workspace_number: int) -> QtGui.QIcon:
    return rounded_dock_icon(workspace_icon_path(workspace_number), workspace_number)


def _configure_hardware_opengl() -> None:
    """Request native OpenGL before Qt creates the application object."""
    if QtWidgets.QApplication.instance() is not None:
        return
    os.environ.setdefault("QT_OPENGL", "desktop")
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_UseDesktopOpenGL, True)
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts, True)


def configure_application(
    app: QtWidgets.QApplication,
    icon_path: Path | None,
    *,
    workspace_number: int | None = None,
) -> None:
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName("CellUniverse")
    app.setOrganizationDomain("celluniverse.org")
    if workspace_number is not None:
        app.setApplicationName(f"Cell Genesis Studio {workspace_number}")
        app.setApplicationDisplayName(f"Cell Genesis Studio {workspace_number}")
        app.setWindowIcon(numbered_workspace_icon(workspace_number))
    elif icon_path is not None:
        app.setWindowIcon(rounded_dock_icon(icon_path))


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
    # Preserve the startup icon and the 240 px splash contract. Only its lower
    # half carries a compact busy visual, with no invented startup percentage.
    from .loading_indicators import LoadingIndicator

    splash.loading_indicator = LoadingIndicator(splash, compact=True)
    splash.loading_indicator.setFixedSize(160, 108)
    splash.loading_indicator.move((pixmap.width() - 160) // 2, max(0, pixmap.height() - 112))
    splash.loading_indicator.setRange(0, 0)
    splash.loading_indicator.setAccessibleName("Opening Cell Genesis Studio")
    splash.loading_indicator.setBusy(True)
    return splash


def run_app() -> int:
    workspace_number: int | None = None
    if "--workspace-only" in sys.argv:
        index = sys.argv.index("--workspace-only")
        del sys.argv[index]
        if "--workspace-number" in sys.argv:
            number_index = sys.argv.index("--workspace-number")
            try:
                workspace_number = max(2, int(sys.argv[number_index + 1]))
            except (ValueError, IndexError):
                workspace_number = 2
            del sys.argv[number_index : number_index + 2]
        else:
            workspace_number = 2
    _configure_hardware_opengl()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    if workspace_number is not None:
        app.setQuitOnLastWindowClosed(True)
    icon_path = application_icon_path()
    configure_application(app, icon_path, workspace_number=workspace_number)

    from .runtime_diagnostics import install_runtime_diagnostics
    install_runtime_diagnostics(app)

    from .visual_style import VISUAL_STYLE_SETTING, apply_visual_style
    settings = QtCore.QSettings("CellGenesisStudio", "CellGenesisStudio")
    apply_visual_style(app, settings.value(VISUAL_STYLE_SETTING, "fancy"))

    splash = None if workspace_number is not None else create_startup_splash(icon_path)
    if splash is not None:
        splash.show()
        app.processEvents()

    # Keep the large Napari application imports after the splash is visible.
    # These imports still run on the GUI thread; the busy visual can pause
    # while Python imports or native initialization occupy that thread.
    from .local_app import CellUniverseLocalApp
    from .dialog_glass import install_dialog_glass
    from .theme import apply_theme
    from .workspace_process import register_workspace_process, release_workspace_process

    apply_theme(app, "dark")
    install_dialog_glass(app)
    # Same window class either way. An extra workspace differs only by its
    # number, which gives it its own draft state and Dock identity.
    window = CellUniverseLocalApp(workspace_number=workspace_number)
    if workspace_number is not None:
        register_workspace_process(workspace_number)
    window.show()
    if splash is not None:
        splash.finish(window)
        splash.deleteLater()
    # Studio owns this Qt event loop. Restore our hooks if a lazy GUI import
    # installed its own while the first viewer/window was being constructed.
    install_runtime_diagnostics(app)
    exit_code = int(app.exec_())
    if workspace_number is not None:
        print(
            f"[workspace {workspace_number}] Qt event loop ended with code {exit_code}",
            flush=True,
        )
        release_workspace_process(workspace_number)
        os._exit(exit_code)
    return exit_code


def main() -> int:
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
