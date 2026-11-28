"""System material for Save, with cached frosted glass as a Qt fallback."""
from PyQt5 import QtCore, QtGui

from .liquid_glass import paint_liquid_glass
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
            QFrame#CsvReviewRange {{ background: {theme.panel}; border: 1px solid {theme.border}; border-radius: 10px; }}
            QDialog#CsvSaveConfirmation QLabel {{ background: transparent; color: {theme.text}; }}
        """)
        self.dialog.update()

    def capture(self):
        # Capture once per opening. Hovering buttons must never capture or
        # redraw the source 3D viewer continuously.
        parent = self.dialog.parentWidget()
        if (bool(self.dialog.property("nativeGlassActive")) or not fancy_effects_enabled()
                or parent is None or not parent.isVisible()):
            return
        position = parent.mapFromGlobal(self.dialog.mapToGlobal(QtCore.QPoint()))
        area = QtCore.QRect(position, self.dialog.size()).intersected(parent.rect())
        if area.isEmpty():
            return
        image = parent.grab(area).toImage()
        if not image.isNull():
            self.backdrop = image.scaled(64, 64, QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)
            self.backdrop.setDevicePixelRatio(1)
            self.key = None

    def paint(self, painter):
        # AppKit already supplies a live backdrop. Painting our opaque cached
        # screenshot here would hide that material, including desktop motion.
        if bool(self.dialog.property("nativeGlassActive")):
            return
        theme = current_theme()
        size = self.dialog.size()
        fancy = fancy_effects_enabled()
        key = (size.width(), size.height(), theme.name, fancy)
        if key != self.key:
            image = QtGui.QImage(size, QtGui.QImage.Format_ARGB32_Premultiplied)
            image.fill(QtGui.QColor(theme.window))
            target = QtCore.QRectF(0, 0, size.width(), size.height())
            surface = QtGui.QPainter(image)
            if fancy:
                if not self.backdrop.isNull():
                    surface.setOpacity(.32 if theme.name == "dark" else .24)
                    surface.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
                    surface.drawImage(target, self.backdrop)
                    surface.setOpacity(1)
                surface.end()
                # Refraction and highlights are rendered into this cached
                # logical-resolution image; text stays native at Retina DPI.
                background = image.copy()
                surface = QtGui.QPainter(image)
                tint = QtGui.QColor(theme.panel)
                tint.setAlpha(160 if theme.name == "dark" else 185)
                surface.setOpacity(.5 if theme.name == "dark" else .65)
                paint_liquid_glass(surface, target.adjusted(1, 1, -1, -1), 18,
                                  dark=theme.name == "dark", backdrop=background, tint=tint)
            surface.end()
            self.cached, self.key = image, key
        painter.drawImage(self.dialog.rect(), self.cached)
