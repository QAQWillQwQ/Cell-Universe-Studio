"""Finite popup paint checks shared by local and standalone package acceptance."""
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets

from ..ui.dialog_glass import install_dialog_glass
from ..ui.loading_indicators import OrbProgressDialog
from ..ui.theme import apply_theme, current_theme
from ..ui.visual_style import apply_visual_style, fancy_effects_enabled


def contrast_ratio(first, second):
    def luminance(value):
        color = QtGui.QColor(value)
        components = [channel / 12.92 if channel <= .04045 else ((channel + .055) / 1.055) ** 2.4
                      for channel in (color.redF(), color.greenF(), color.blueF())]
        return sum(weight * channel for weight, channel in zip((.2126, .7152, .0722), components))
    a, b = sorted((luminance(first), luminance(second)))
    return (b + .05) / (a + .05)


def popup_paint_acceptance(output=None):
    """Paint real Qt popups, checking fallback bases and actual label glyph pixels.

    Offscreen results do not certify Cocoa title bars, native file panels or GPU
    rendering. File panels remain platform owned and are deliberately excluded.
    """
    app = QtWidgets.QApplication.instance()
    install_dialog_glass(app)
    previous_theme = current_theme().name
    previous_style = "fancy" if fancy_effects_enabled() else "minimal"
    dialog = QtWidgets.QDialog()
    layout = QtWidgets.QVBoxLayout(dialog)
    label = QtWidgets.QLabel("Dataset: pos1 - Frame 32 - Confirm CSV destination")
    layout.addWidget(label)
    path = QtWidgets.QLineEdit("/chosen dataset/unchanged.csv")
    layout.addWidget(path)
    scroll = QtWidgets.QScrollArea()
    scroll.setWidgetResizable(True)
    body = QtWidgets.QWidget()
    body_layout = QtWidgets.QVBoxLayout(body)
    body_label = QtWidgets.QLabel("Save to one or more selected folders")
    body_layout.addWidget(body_label)
    scroll.setWidget(body)
    layout.addWidget(scroll)
    dialog.resize(530, 230)
    message = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Information, "Saved", "CSV saved successfully")
    message.setDetailedText("Output path: /chosen dataset/unchanged.csv")
    details = message.findChild(QtWidgets.QTextEdit)
    details.setVisible(True)
    entry = QtWidgets.QInputDialog()
    entry.setLabelText("Choose dataset folder")
    entry.setTextValue("unchanged dataset")
    loader = OrbProgressDialog("Reading real dataset data", "Cancel", 0, 100)
    loader.setAutoClose(False)
    loader.setAutoReset(False)
    loader.setValue(37)
    menu = QtWidgets.QMenu()
    menu.addAction("Dark")
    menu.addAction("Light")
    widgets = (dialog, message, entry, loader, menu)
    rows = []
    try:
        # The same objects stay open: switching must not reset edits or progress.
        for theme in ("dark", "light"):
            apply_theme(app, theme)
            for style in ("fancy", "minimal"):
                apply_visual_style(app, style)
                for widget in widgets:
                    widget.show()
                app.processEvents()
                minimum = 100.
                native_materials = 0
                for widget in widgets:
                    native = bool(widget.property("nativeGlassActive"))
                    native_materials += int(native)
                    if widget.testAttribute(QtCore.Qt.WA_TranslucentBackground) != native:
                        raise RuntimeError("Popup unexpectedly has a transparent root")
                    image = widget.grab().toImage()
                    # QWidget.grab captures Qt paint, not AppKit's live sibling.
                    # Native material receives a separate Cocoa visual check.
                    base = QtGui.QColor(current_theme().panel) if native else image.pixelColor(3, 3)
                    if not native and (base.alpha() != 255 or base.name() != current_theme().panel):
                        raise RuntimeError(f"{type(widget).__name__} {theme} painted {base.name()}, expected {current_theme().panel}")
                    for group in (QtGui.QPalette.Active, QtGui.QPalette.Inactive):
                        ratio = contrast_ratio(widget.palette().color(group, QtGui.QPalette.WindowText), base)
                        minimum = min(minimum, ratio)
                    if output:
                        destination = Path(output) / f"popup_{theme}_{style}_{type(widget).__name__}.png"
                        if not image.save(str(destination)):
                            raise RuntimeError("Could not save popup paint evidence")
                glyph_count = 0
                for text in (label, body_label, message.findChild(QtWidgets.QLabel, "qt_msgbox_label"),
                             entry.findChild(QtWidgets.QLabel), loader.findChild(QtWidgets.QLabel)):
                    rendered = text.grab().toImage()
                    foreground = text.palette().color(QtGui.QPalette.WindowText)
                    minimum = min(minimum, contrast_ratio(foreground, current_theme().panel))
                    # A real glyph must be painted, not just a correct palette.
                    count = sum(1 for y in range(rendered.height()) for x in range(rendered.width())
                                if contrast_ratio(rendered.pixelColor(x, y), current_theme().panel) >= 7)
                    if count < 10:
                        raise RuntimeError("Popup text was not painted with readable contrast")
                    glyph_count += count
                if minimum < 7:
                    raise RuntimeError(f"Popup text contrast is only {minimum:.2f}:1")
                if (path.text() != "/chosen dataset/unchanged.csv" or entry.textValue() != "unchanged dataset"
                        or loader.value() != 37 or loader.wasCanceled()):
                    raise RuntimeError("Changing theme altered popup input or progress")
                rows.append({"theme": theme, "style": style, "popups": len(widgets),
                             "minimum_text_contrast": round(minimum, 2), "readable_glyph_pixels": glyph_count,
                             "state_preserved": True, "opaque_roots": native_materials == 0,
                             "native_materials": native_materials})
        return {"status": "passed", "platform": app.platformName(), "cases": rows,
                "native_file_panels_verified": False, "cocoa_window_verified": app.platformName() == "cocoa"}
    finally:
        for widget in widgets:
            widget.close()
            widget.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        apply_theme(app, previous_theme)
        apply_visual_style(app, previous_style)
