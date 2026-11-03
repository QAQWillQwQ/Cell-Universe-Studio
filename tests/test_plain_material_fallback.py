"""Missing AppKit material must never produce a Qt imitation of glass."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.ui.liquid_glass import (
    GlassDragDeformation, paint_liquid_glass, refract_backdrop,
)


def test_plain_fallback_never_samples_or_bends_supplied_backdrop():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    outputs = []
    for color in ("#f00000", "#00f000"):
        backdrop = QtGui.QImage(80, 40, QtGui.QImage.Format_ARGB32)
        backdrop.fill(QtGui.QColor(color))
        result = QtGui.QImage(80, 40, QtGui.QImage.Format_ARGB32)
        result.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(result)
        paint_liquid_glass(painter, QtCore.QRectF(2, 2, 76, 36), 18,
                           dark=True, backdrop=backdrop, tint=QtGui.QColor(color))
        painter.end()
        outputs.append(result)
    assert outputs[0] == outputs[1]
    assert outputs[0].pixelColor(40, 8) == outputs[0].pixelColor(40, 32)


def test_compatibility_refraction_returns_no_synthetic_image():
    assert refract_backdrop(QtGui.QImage(), QtCore.QRectF(0, 0, 40, 20)) is None


def test_existing_native_material_is_not_covered_by_plain_panel_fallback():
    from unittest.mock import Mock

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    parent = QtWidgets.QWidget()
    child = QtWidgets.QWidget(parent)
    painter = Mock()
    painter.device.return_value = child
    try:
        parent.setProperty("nativeGlassActive", True)
        paint_liquid_glass(painter, QtCore.QRectF(0, 0, 40, 20), 8, dark=True)
        painter.drawRoundedRect.assert_not_called()
        parent.setProperty("nativeGlassActive", False)
        paint_liquid_glass(painter, QtCore.QRectF(0, 0, 40, 20), 8, dark=True)
        painter.drawRoundedRect.assert_called_once()
    finally:
        parent.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_drag_state_never_deforms_control_or_starts_simulation_timer():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = QtWidgets.QWidget()
    deformation = GlassDragDeformation(widget)
    body = QtCore.QRectF(3, 4, 36, 20)
    deformation.begin(0)
    deformation.track(50)
    deformation.release()
    assert deformation.amount == 0
    assert deformation.apply(body) == body
    assert not deformation._timer.isActive()
    widget.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_native_toggle_thumb_follows_drag_position_without_qt_material():
    from unittest.mock import Mock, patch
    from celluniverse_napari_app.ui.holographic_toggle import HolographicToggle

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    toggle = HolographicToggle()
    track, thumb = Mock(), Mock()
    track.update.return_value = thumb.update.return_value = True
    try:
        with patch("celluniverse_napari_app.ui.native_glass.NativeGlassRegion", side_effect=[track, thumb]), \
                patch.object(toggle, "_paint_minimal") as fallback:
            toggle._knob_position = .2
            toggle.paintEvent(None)
            first = QtCore.QRectF(thumb.update.call_args.args[0])
            toggle._knob_position = .8
            toggle.paintEvent(None)
            second = thumb.update.call_args.args[0]
            assert second.left() > first.left()
            assert first.size() == second.size()
            fallback.assert_not_called()
    finally:
        toggle.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
