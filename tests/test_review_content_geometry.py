"""Visible native content must fit the space reserved by Qt layouts."""
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from qtpy import QtCore, QtGui, QtTest, QtWidgets

from celluniverse_napari_app.editor.synced_review import _ReviewSplitter
from celluniverse_napari_app.ui import native_glass
from celluniverse_napari_app.ui.sync_review_chrome import ReviewGlassButton
from test_sync_glass_ui import bounds_in, open_review, production_appearance, review_case


def fake_regions():
    return SimpleNamespace(CGSCreateGlassRegion=Mock(side_effect=iter(range(1000, 10000))),
                           CGSUpdateGlassRegion=Mock(return_value=2),
                           CGSRemoveGlassRegion=Mock())


def native_rect(region):
    return QtCore.QRectF(*region._last_payload[:4])


def test_button_reserves_measured_appkit_content_width():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # The actual AppKit cell and glyph fit are exercised by the native smoke.
    # Here verify the Python layout reserves that exact logical-point width,
    # including the caller's outer paint inset and longer translated titles.
    widths = {"Link": 83.25, "Display on lineage tree": 211.5}
    measure = Mock(side_effect=lambda title, symbol, size: widths[title.decode()])
    bridge = SimpleNamespace(CGSMeasureGlassButtonWidth=measure)
    button = ReviewGlassButton("Link", "link")
    try:
        with patch.object(native_glass, "_has_cocoa_window", return_value=True), \
             patch.object(native_glass, "glass_effects_enabled", return_value=True), \
             patch.object(native_glass, "_load_bridge", return_value=bridge):
            first_width = button.sizeHint().width()
            assert first_width == math.ceil(widths["Link"]) + 2
            button.setText("Display on lineage tree")
            assert button.minimumSizeHint().width() == math.ceil(widths[button.text()]) + 2
            assert button.sizeHint().width() > first_width + 100
            assert measure.call_args.args == (b"Display on lineage tree", b"link", 13.)
            measure.return_value = float("nan")
            measure.side_effect = None
            assert native_glass.measure_native_button_width(button, "Link", "link") is None
    finally:
        button.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_real_review_layout_reserves_status_and_native_timeline_space(review_case):
    case = review_case
    window = open_review(case, 2)
    bridge = fake_regions()
    with patch.object(native_glass, "_has_cocoa_window", return_value=True), \
         patch.object(native_glass, "glass_effects_enabled", return_value=True), \
         patch.object(native_glass, "_load_bridge", return_value=bridge):
        for width in (2600, 1300, 760):
            window.resize(width, 800)
            window.status.setText("No selection")
            case.app.processEvents()
            for visible in (False, True):
                window.status.setVisible(visible)
                case.app.processEvents()
                window.timeline.repaint()
                if visible:
                    window.status.repaint()
                    status = bounds_in(window.status, window.navigation_widget)
                    timeline = bounds_in(window.timeline, window.navigation_widget)
                    # A fixed QWidget can overrun a zero-width layout slot.
                    # Check the item as well as the visible widget geometry.
                    layout = window.navigation_widget.layout()
                    slot = layout.itemAt(layout.indexOf(window.status)).geometry()
                    assert slot.width() == window.status.width()
                    assert status.width() <= 125
                    assert timeline.left() - status.right() <= 10
                    assert slot == status
                    assert status.right() < timeline.left()
                    assert not native_rect(window.status._material).intersects(
                        native_rect(window.timeline._material.track))
                    assert not native_rect(window.status._material).intersects(
                        native_rect(window.timeline._material.handle))
                origin = window.timeline.mapTo(window, QtCore.QPoint())
                actual = native_rect(window.timeline._material.track)
                assert actual == window.timeline._material.track._rect.translated(origin)
            outline = window.outline_group.layout()
            for widget in (window.outline_title, window.outline_value):
                assert outline.itemAt(outline.indexOf(widget)).geometry().width() == widget.width()
            for pane in window.panes:
                pane.selection_badge.setText("2 selected")
                pane.selection_badge.show()
                case.app.processEvents()
                layout = pane.header_widget.layout()
                badge = bounds_in(pane.selection_badge, pane.header_widget)
                assert layout.itemAt(layout.indexOf(pane.selection_badge)).geometry() == badge
                assert badge.right() < bounds_in(pane.expand, pane.header_widget).left()
            assert window.rect().contains(window.toolbar_widget.geometry())
            assert bounds_in(window.link_button, window.actions_group).top() == bounds_in(
                window.annotation_mode, window.actions_group).top()


@pytest.mark.parametrize("orientation", (QtCore.Qt.Horizontal, QtCore.Qt.Vertical))
def test_glass_splitter_keeps_resize_input_and_native_visibility(orientation):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    bridge = fake_regions()
    splitter = _ReviewSplitter(orientation)
    splitter.setHandleWidth(12)
    splitter.setChildrenCollapsible(False)
    splitter.resize(500, 400)
    for _ in range(2):
        child = QtWidgets.QWidget()
        child.setMinimumSize(40, 40)
        splitter.addWidget(child)
    try:
        with production_appearance(app), \
             patch.object(native_glass, "_has_cocoa_window", return_value=True), \
             patch.object(native_glass, "glass_effects_enabled", return_value=True), \
             patch.object(native_glass, "_load_bridge", return_value=bridge):
            splitter.show()
            app.processEvents()
            handle = splitter.handle(1)
            assert handle._material.role == "sync_splitter"
            handle.repaint()
            assert handle._material._rect == QtCore.QRectF(handle.rect()).adjusted(2, 2, -2, -2)
            assert not handle.testAttribute(QtCore.Qt.WA_NativeWindow)
            before = splitter.sizes()
            start = handle.rect().center()
            delta = QtCore.QPoint(50, 0) if orientation == QtCore.Qt.Horizontal else QtCore.QPoint(0, 50)
            QtTest.QTest.mousePress(handle, QtCore.Qt.LeftButton, pos=start)
            app.processEvents()
            assert json.loads(handle._material._last_payload[4])["pressed"] is True
            target = start + delta
            event = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(target),
                                     QtCore.QPointF(handle.mapToGlobal(target)), QtCore.Qt.NoButton,
                                     QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
            QtWidgets.QApplication.sendEvent(handle, event)
            QtTest.QTest.mouseRelease(handle, QtCore.Qt.LeftButton, pos=start)
            app.processEvents()
            assert splitter.sizes()[0] > before[0]
            handle.repaint()
            assert json.loads(handle._material._last_payload[4])["pressed"] is False
            splitter.hide()
            app.processEvents()
            assert json.loads(handle._material._last_payload[4])["visible"] is False
            splitter.show()
            app.processEvents()
            assert json.loads(handle._material._last_payload[4])["visible"] is True
    finally:
        splitter.close()
        splitter.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_frame_captions_paint_glyphs_and_send_native_foreground_text(review_case):
    case = review_case
    owner = case.owner
    owner._lineage_dataset_name = "Pos3"
    owner.show()
    owner._reload_list(refresh=False)
    window = open_review(case, 2)
    labels = [owner.frame_info_label, *(pane.label for pane in window.panes)]
    bridge = fake_regions()
    for label in labels:
        # Paint the isolated label onto transparency, just as Qt paints it
        # over its parent. A stored string alone cannot satisfy this check.
        image = QtGui.QImage(label.size(), QtGui.QImage.Format_ARGB32)
        image.fill(QtCore.Qt.transparent)
        label.render(image, flags=QtWidgets.QWidget.DrawChildren)
        pixels = [image.pixelColor(x, y).alpha() for y in range(image.height()) for x in range(image.width())]
        assert sum(alpha > 128 for alpha in pixels) > 20
        assert sum(alpha == 0 for alpha in pixels) > 20

    with patch.object(native_glass, "_has_cocoa_window", return_value=True), \
         patch.object(native_glass, "glass_effects_enabled", return_value=True), \
         patch.object(native_glass, "_load_bridge", return_value=bridge):
        for label in labels:
            label.grab()
            parent = label.parentWidget()
            parent.grab()
            assert parent._material.role == "sync_toolbar"
            payload = json.loads(label._material._last_payload[-1])
            assert payload["role"] == "sync_label" and payload["wrap"]
            assert payload["visible"] and min(payload["clip"][2:]) > 0
            assert payload["text"] == label.text() and "Pos3" in payload["text"]
        owner.cells.clear()
        owner._reload_list(refresh=False)
        owner.frame_info_label.grab()
        updated = json.loads(owner.frame_info_label._material._last_payload[-1])
        assert updated["text"] == "Pos3 · Frame 1 · 0 cells"
