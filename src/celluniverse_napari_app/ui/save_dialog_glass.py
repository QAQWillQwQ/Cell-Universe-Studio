"""System material for Save, with an ordinary readable fallback."""
from PyQt5 import QtCore, QtGui

from .theme import current_theme, theme_notifier
from .visual_style import fancy_effects_enabled, visual_style_controller


class SaveDialogGlass(QtCore.QObject):
    def __init__(self, dialog):
        super().__init__(dialog)
        self.dialog = dialog
        self.backdrop = QtGui.QImage()
        self.cached = QtGui.QImage()
        self.key = None
        theme_notifier().changed.connect(self.refresh)
        visual_style_controller().styleChanged.connect(self.refresh)

    def refresh(self, *_args):
        self.key = None
        theme = current_theme()
        self.dialog.setProperty("saveGlassEffect", fancy_effects_enabled())
        self.dialog.setStyleSheet(f"""
            QScrollArea#CsvSaveScroll, QScrollArea#CsvSaveScroll > QWidget,
            QWidget#CsvSaveBody {{ background: transparent; border: 0; }}
            QDialog#CsvSaveConfirmation QLabel {{ background: transparent; color: {theme.text}; }}
        """)
        self.dialog.update()

    def capture(self):
        # Scientific viewer snapshots are never used as fake system material.
        self.backdrop = QtGui.QImage()
        self.key = None

    def paint(self, painter):
        if bool(self.dialog.property("nativeGlassActive")):
            return
        painter.fillRect(self.dialog.rect(), QtGui.QColor(current_theme().panel))
