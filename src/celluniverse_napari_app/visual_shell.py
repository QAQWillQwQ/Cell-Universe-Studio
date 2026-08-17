from __future__ import annotations

import os
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets

from .native_glass import (
    apply_macos_vibrancy,
    remove_macos_vibrancy,
    set_native_glass_state,
    synchronize_macos_vibrancy,
)


BACKGROUND_DIR = Path(__file__).resolve().parent / "resources" / "cell_background"
BACKGROUND_VIDEO = BACKGROUND_DIR / "all_cells.mp4"
BACKGROUND_GIF = BACKGROUND_DIR / "all_cells.gif"


class AnimatedCellBackdrop(QtWidgets.QWidget):
    """One shared, hardware decoded background with a GIF fallback."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AnimatedCellBackdrop")
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self._player = None
        self._video = None
        self._movie: QtGui.QMovie | None = None
        self._fallback = QtWidgets.QLabel(self)
        self._fallback.setAlignment(QtCore.Qt.AlignCenter)
        self._fallback.setScaledContents(True)
        self._start_media()

    def _start_media(self) -> None:
        # QtMultimedia can crash inside its platform backend when tests use the
        # headless offscreen plugin. Real desktop builds never use this path.
        if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            return
        if BACKGROUND_VIDEO.is_file():
            try:
                from PyQt5 import QtMultimedia, QtMultimediaWidgets

                self._video = QtMultimediaWidgets.QVideoWidget(self)
                self._video.setAspectRatioMode(QtCore.Qt.KeepAspectRatioByExpanding)
                self._player = QtMultimedia.QMediaPlayer(
                    self, QtMultimedia.QMediaPlayer.VideoSurface
                )
                self._player.setVideoOutput(self._video)
                self._player.setMedia(
                    QtMultimedia.QMediaContent(
                        QtCore.QUrl.fromLocalFile(str(BACKGROUND_VIDEO))
                    )
                )
                self._player.mediaStatusChanged.connect(self._media_status_changed)
                self._player.error.connect(self._activate_gif_fallback)
                self._player.play()
                self._fallback.hide()
                return
            except Exception:
                self._player = None
                self._video = None
        self._activate_gif_fallback()

    def _activate_gif_fallback(self, *_args) -> None:
        if self._movie is not None or not BACKGROUND_GIF.is_file():
            return
        if self._player is not None:
            player = self._player
            self._player = None
            player.stop()
        if self._video is not None:
            self._video.hide()
        self._fallback.show()
        if BACKGROUND_GIF.is_file():
            self._movie = QtGui.QMovie(str(BACKGROUND_GIF), b"gif", self)
            self._movie.setCacheMode(QtGui.QMovie.CacheNone)
            if self.size().isValid():
                self._movie.setScaledSize(self.size())
            self._fallback.setMovie(self._movie)
            self._movie.start()

    def _media_status_changed(self, status) -> None:
        if self._player is None:
            return
        try:
            from PyQt5 import QtMultimedia

            if status == QtMultimedia.QMediaPlayer.EndOfMedia:
                self._player.setPosition(0)
                self._player.play()
            elif status == QtMultimedia.QMediaPlayer.InvalidMedia:
                self._activate_gif_fallback()
        except Exception:
            return

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fallback.setGeometry(self.rect())
        if self._movie is not None and self.size().isValid():
            self._movie.setScaledSize(self.size())
        if self._video is not None:
            self._video.setGeometry(self.rect())

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        if self._player is not None:
            self._player.play()
        elif self._movie is not None:
            self._movie.start()

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        if self._player is not None:
            self._player.pause()
        elif self._movie is not None:
            self._movie.setPaused(True)
        super().hideEvent(event)


class SharedWorkspaceSurface(QtWidgets.QWidget):
    """Background animation, one broad blur, then existing page stack."""

    def __init__(self, pages: QtWidgets.QStackedWidget, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("SharedWorkspaceSurface")
        self.backdrop = AnimatedCellBackdrop(self)
        self.glass = QtWidgets.QFrame(self)
        self.glass.setObjectName("SharedBackdropGlass")
        self.glass.setAttribute(QtCore.Qt.WA_NativeWindow, True)
        if os.environ.get("CELL_GENESIS_APP_CONTENTS"):
            self.glass.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.glass.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.pages = pages
        self.pages.setParent(self)
        self.pages.setObjectName("MainPageStack")
        self.pages.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.pages.setAutoFillBackground(False)
        self._glass_result = 0

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        rect = self.rect()
        self.backdrop.setGeometry(rect)
        self.glass.setGeometry(rect)
        self.pages.setGeometry(rect)
        self.backdrop.lower()
        self.glass.raise_()
        self.pages.raise_()
        if self._glass_result in (1, 2) and not synchronize_macos_vibrancy(self.glass):
            self._glass_result = 0
            set_native_glass_state(self.glass, 0)
            QtCore.QTimer.singleShot(0, self._install_glass)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self._install_glass)

    def _install_glass(self) -> None:
        if (
            self._glass_result in (1, 2)
            or not self.isVisible()
            or not os.environ.get("CELL_GENESIS_APP_CONTENTS")
        ):
            return
        self._glass_result = apply_macos_vibrancy(
            self.glass,
            corner_radius=0.0,
            tint_red=0.10,
            tint_green=0.12,
            tint_blue=0.22,
            tint_alpha=0.24,
        )
        set_native_glass_state(self.glass, self._glass_result)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._glass_result:
            remove_macos_vibrancy(self.glass)
            self._glass_result = 0
        super().closeEvent(event)


class PageGlassController(QtCore.QObject):
    """Apply native material to a few large functional surfaces per page."""

    SURFACE_NAMES = {
        "HomeCard",
        "StorageManagerCard",
        "CreateDatasetCard",
        "AlgorithmControlsSurface",
        "AlgorithmWorkspaceSurface",
        "WebGLControlsSurface",
        "WebGLWorkspaceSurface",
        "VideoExportFormSurface",
        "VideoExportOutputSurface",
    }

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._results: dict[QtWidgets.QWidget, int] = {}

    def prepare_page(self, page: QtWidgets.QWidget) -> None:
        for widget in page.findChildren(QtWidgets.QWidget):
            if widget.objectName() not in self.SURFACE_NAMES:
                continue
            if widget not in self._results:
                widget.setProperty("pageGlassSurface", True)
                if os.environ.get("CELL_GENESIS_APP_CONTENTS"):
                    widget.setAttribute(QtCore.Qt.WA_NativeWindow, True)
                    widget.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
                widget.setAutoFillBackground(False)
                self._results[widget] = 0
            if self._results[widget] not in (1, 2):
                result = 0
                if os.environ.get("CELL_GENESIS_APP_CONTENTS"):
                    result = apply_macos_vibrancy(
                        widget,
                        corner_radius=14.0,
                        tint_red=0.13,
                        tint_green=0.13,
                        tint_blue=0.24,
                        tint_alpha=0.12,
                    )
                self._results[widget] = result
                set_native_glass_state(widget, result)

    def remove_all(self) -> None:
        for widget, result in tuple(self._results.items()):
            if result in (1, 2):
                remove_macos_vibrancy(widget)
            set_native_glass_state(widget, 0)
        self._results.clear()

    def synchronize_page(self, page: QtWidgets.QWidget) -> None:
        for widget, result in tuple(self._results.items()):
            if result in (1, 2) and (widget is page or page.isAncestorOf(widget)):
                if synchronize_macos_vibrancy(widget):
                    continue
                # Qt can replace a native NSView while keeping the same Python
                # widget. A cached success then points at a dead Cocoa host.
                self._results[widget] = 0
                set_native_glass_state(widget, 0)
        self.prepare_page(page)
