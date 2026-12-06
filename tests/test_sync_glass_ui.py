"""Compact review chrome keeps canvas space and existing editing actions.

The real napari models run without GL here. Native AppKit material appearance
is verified separately on macOS; these checks cover Qt geometry and input.
"""
from contextlib import contextmanager
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from qtpy import QtCore, QtGui, QtTest, QtWidgets

import test_synced_workspace_parity as fixtures
from celluniverse_napari_app.ui import native_glass
from celluniverse_napari_app.ui.sync_review_chrome import ReviewGlassButton, ReviewGlassPanel
from celluniverse_napari_app.ui.theme import apply_theme
from celluniverse_napari_app.ui.visual_style import apply_visual_style


@contextmanager
def production_appearance(app, theme="dark", style="fancy"):
    previous = (app.property("cellGenesisTheme"), app.property("cellGenesisVisualStyle"),
                app.palette(), app.styleSheet())
    apply_theme(app, theme)
    apply_visual_style(app, style)
    try:
        yield
    finally:
        app.setProperty("cellGenesisTheme", previous[0])
        app.setProperty("cellGenesisVisualStyle", previous[1])
        app.setPalette(previous[2])
        app.setStyleSheet(previous[3])


def bounds_in(widget, ancestor):
    return QtCore.QRect(widget.mapTo(ancestor, QtCore.QPoint()), widget.size())


def assert_material_inside(widget, ancestor):
    widget.repaint()
    local = widget._material._rect
    assert QtCore.QRectF(widget.rect()).contains(local), (widget.objectName(), local, widget.rect())
    projected = local.translated(QtCore.QPointF(widget.mapTo(ancestor, QtCore.QPoint())))
    assert QtCore.QRectF(ancestor.rect()).contains(projected), (projected, ancestor.rect())


@pytest.fixture
def review_case():
    fixtures.SyncedWorkspaceParityTests.setUpClass()
    case = fixtures.SyncedWorkspaceParityTests()
    # The production stylesheet adds QPushButton padding and minimum height.
    # Unstyled widgets missed the real expand-button clipping regression.
    with production_appearance(case.app):
        case.setUp()
        try:
            yield case
        finally:
            case.tearDown()
            # Apply/restore theme only after deferred editor destruction;
            # queued material refreshes must not outlive the previous case.
            case.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
            case.app.processEvents()


def open_review(case, count):
    case.window = fixtures.SynchronizedReviewWindow(case.owner, count)
    case.owner._synced_review_window = case.window
    case.window.show()
    case.window.activateWindow()
    case.app.processEvents()
    return case.window


@pytest.mark.parametrize("count", (2, 4))
def test_review_chrome_overlays_full_canvas_and_stays_compact(review_case, count):
    case = review_case
    window = open_review(case, count)
    assert window.toolbar_widget.objectName() == "syncReviewToolbar"
    assert window.navigation_widget.objectName() == "syncReviewNavigation"
    assert window.toolbar_widget.parentWidget() is window
    assert window.navigation_widget.parentWidget() is window
    assert not hasattr(window.toolbar_widget, "_material")
    assert len(window.toolbar_groups) == 3
    assert all(group._material.role == "sync_toolbar" for group in window.toolbar_groups)
    assert window.link_button._material.role == "sync_button"
    for size in ((2600, 1440), (1300, 800), (760, 600)):
        window.resize(*size)
        case.app.processEvents()
        window.repaint()
        case.app.processEvents()
        grid = window.grid.geometry()
        toolbar = window.toolbar_widget.geometry()
        navigation = window.navigation_widget.geometry()
        # Toolbars share the canvas area instead of reserving black header
        # and footer rows. This is needed for within-window native blur.
        assert grid.top() <= toolbar.top()
        assert grid.bottom() >= navigation.bottom()
        assert grid.intersects(toolbar)
        assert grid.intersects(navigation)
        assert window.rect().contains(toolbar)
        assert window.rect().contains(navigation)
        assert toolbar.height() <= 120
        assert navigation.height() <= 90
        assert toolbar.bottom() < navigation.top()
        groups = [group.geometry() for group in window.toolbar_groups]
        for index, group in enumerate(window.toolbar_groups):
            assert window.toolbar_widget.rect().contains(group.geometry())
            assert group.width() <= group.layout().sizeHint().width() + 1
            assert not group.testAttribute(QtCore.Qt.WA_NativeWindow)
            assert_material_inside(group, window.toolbar_widget)
            assert all(not groups[index].intersects(other) for other in groups[index + 1:])
        if size[0] >= 1300:
            assert len({rect.top() for rect in groups}) == 1
            assert toolbar.width() < window.width() - 80
            assert bounds_in(window.annotation_mode, window).top() == bounds_in(window.link_button, window).top()
        # Labels move only with their complete action group at narrow widths.
        assert bounds_in(window.annotation_mode, window.actions_group).top() == bounds_in(window.link_button, window.actions_group).top()
        outline = [bounds_in(control, window.outline_group) for control in
                   (window.outline_title, window.shell_width_slider, window.outline_value)]
        assert outline[0].right() < outline[1].left()
        assert outline[1].right() < outline[2].left()
        assert max(rect.center().y() for rect in outline) - min(rect.center().y() for rect in outline) <= 1
        assert window.outline_title.text() == "Outline"
        assert "thickness" in window.outline_title.toolTip()
        # Rail, knob and numeric value keep separate paint regions even at
        # either end of the slider, rather than attaching text to its thumb.
        for value in (5, 200):
            window.shell_width_slider.setValue(value, emit=True)
            window.shell_width_slider.repaint()
            assert window.outline_value.text() == f"{value / 100:.2f}"
            for region in (window.shell_width_slider._track, window.shell_width_slider._handle):
                assert QtCore.QRectF(window.shell_width_slider.rect()).contains(region._rect)
        for button in window.toolbar_widget.findChildren(QtWidgets.QPushButton):
            if button.isVisible():
                origin = button.mapTo(window.toolbar_widget, QtCore.QPoint())
                assert window.toolbar_widget.rect().contains(QtCore.QRect(origin, button.size()))
        for panel in (window.toolbar_widget, window.navigation_widget):
            for label in panel.findChildren(QtWidgets.QLabel):
                if label.isVisible():
                    assert not label.wordWrap()
                    assert len(label.text()) <= 100, label.text()
        for index, pane in enumerate(window.panes):
            assert pane.header_widget.parentWidget() is pane
            chip = pane.header_widget.geometry()
            canvas_area = bounds_in(pane.editor.viewer_host, pane)
            assert pane.rect().contains(chip)
            assert chip.width() < 300
            if index % 2:
                assert canvas_area.right() - chip.right() == 10
            else:
                assert chip.left() - canvas_area.left() == 10
            editor = pane.editor
            mode = bounds_in(editor.dimension_mode_button, pane)
            voxel = bounds_in(editor.voxel_display_toggle_button, pane)
            side = bounds_in(editor.control_panel_toggle_button, pane)
            assert mode.top() == side.top() and voxel.top() > side.bottom()
            assert (voxel.right() == side.right() and mode.right() < side.left() if index % 2
                    else voxel.left() == side.left() and mode.left() > side.right())
            if index % 2:
                left = window.panes[index - 1]
                assert pane.header_widget.y() == left.header_widget.y()
                right_icons = [bounds_in(w, pane) for w in editor.viewer_host._corner_widgets if w.isVisible()]
                left_icons = [bounds_in(w, left) for w in left.editor.viewer_host._corner_widgets if w.isVisible()]
                assert [box.top() for box in right_icons] == [box.top() for box in left_icons]
                assert right_icons[0].top() == mode.top()
                assert right_icons[0].left() - canvas_area.left() == 10
                assert bounds_in(left.editor.viewer_host, left).right() - max(r.right() for r in left_icons) == 10
                assert all(not box.intersects(control) for box in right_icons for control in (mode, voxel, side, chip))
            assert all(not bounds_in(pane.header_widget, window).intersects(bounds_in(group, window))
                       for group in window.toolbar_groups)
            canvas = bounds_in(pane.viewer_widget, pane)
            assert pane.header_widget.geometry().intersects(canvas)
            assert canvas.top() < pane.header_widget.geometry().bottom()
            assert pane.header_widget.rect().contains(bounds_in(pane.expand, pane.header_widget))
            assert pane.expand.size() == QtCore.QSize(36, 36)
            assert_material_inside(pane.expand, pane.header_widget)

    window.resize(2600, 1440)
    case.app.processEvents()
    pane = window.panes[1]
    before = pane.header_widget.width()
    pane.label.setText("Frame 1000 · 1234 cells")
    pane.selection_badge.setText("2 selected")
    pane.selection_badge.show()
    case.app.processEvents()
    assert pane.header_widget.width() > before
    assert bounds_in(pane.label, pane.header_widget).right() < bounds_in(pane.selection_badge, pane.header_widget).left()
    for expanded in (True, False):
        window.toggle_pane(pane)
        case.app.processEvents()
        assert (window._expanded is pane) == expanded
        assert bounds_in(pane.editor.viewer_host, pane).right() - pane.header_widget.geometry().right() == 10
        assert pane.header_widget.rect().contains(bounds_in(pane.expand, pane.header_widget))
        assert all(not bounds_in(pane.header_widget, window).intersects(bounds_in(group, window))
                   for group in window.toolbar_groups)

    # Sidebar expansion changes the canvas origin inside the pane. The chip
    # belongs to that canvas, never over Frame input or the sidebar's buttons.
    for pane in window.panes[:2]:
        for visible in (True, False):
            pane.editor.set_control_panel_visible(visible)
            case.app.processEvents()
            case.app.processEvents()  # queued shared chrome layout
            header = bounds_in(pane.header_widget, pane)
            canvas = bounds_in(pane.editor.viewer_host, pane)
            assert canvas.contains(header)
            if visible:
                assert not header.intersects(bounds_in(pane.editor.control_panel, pane))
                sidebar = bounds_in(pane.editor.control_panel, window)
                assert sidebar.top() > window.toolbar_widget.geometry().bottom()
                assert sidebar.bottom() < window.navigation_widget.geometry().top()
                toggle = bounds_in(pane.editor.control_panel_toggle_button, window)
                assert sidebar.contains(toggle)
            left = max(canvas.left(), bounds_in(pane.editor.control_panel, pane).right() + 1) if visible else canvas.left()
            if pane.outer_right:
                right = bounds_in(pane.editor.control_panel, pane).left() - 1 if visible else canvas.right()
                assert right - header.right() == 10
            else:
                assert header.left() - left == 10
            assert all(not bounds_in(pane.header_widget, window).intersects(bounds_in(group, window))
                       for group in window.toolbar_groups)
    for pane in window.panes[:2]:
        pane.editor.set_control_panel_visible(True)
    case.app.processEvents()
    case.app.processEvents()
    for pane in window.panes[:2]:
        sidebar = bounds_in(pane.editor.control_panel, window)
        assert all(not sidebar.intersects(bounds_in(group, window)) for group in window.toolbar_groups)
        assert not sidebar.intersects(window.navigation_widget.geometry())
        assert not sidebar.intersects(bounds_in(pane.header_widget, window))


@pytest.mark.parametrize("theme,style", (("dark", "fancy"), ("light", "minimal")))
def test_expand_material_matches_control_after_theme_and_resize(theme, style):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    bridge = SimpleNamespace(CGSCreateGlassRegion=Mock(return_value=1234),
                             CGSUpdateGlassRegion=Mock(return_value=2),
                             CGSRemoveGlassRegion=Mock())
    with production_appearance(app, theme, style):
        window = QtWidgets.QWidget()
        window.resize(400, 100)
        header = ReviewGlassPanel(window)
        header.setGeometry(10, 10, 380, 44)
        layout = QtWidgets.QHBoxLayout(header)
        layout.setContentsMargins(10, 2, 4, 2)
        layout.addStretch()
        button = ReviewGlassButton("", "arrow.up.left.and.arrow.down.right", header)
        layout.addWidget(button)
        # Force only this button's bridge on so native clip bounds are checked
        # independently of AppKit availability and visual-style fallbacks.
        try:
            window.show()
            for width in (36, 48):
                button.setFixedSize(width, 36)
                app.processEvents()
                with patch.object(native_glass, "_has_cocoa_window", return_value=True), \
                     patch.object(native_glass, "glass_effects_enabled", return_value=True), \
                     patch.object(native_glass, "_load_bridge", return_value=bridge):
                    button.repaint()
                    assert button.size() == QtCore.QSize(width, 36)
                    assert_material_inside(button, header)
                    expected = QtCore.QRectF(button.rect()).adjusted(1, 1, -1, -1)
                    assert button._material._rect == expected
                    rect_x, rect_y, rect_w, rect_h, raw = button._material._last_payload
                    origin = button.mapTo(window, QtCore.QPoint())
                    assert (rect_x, rect_y, rect_w, rect_h) == (origin.x()+1, origin.y()+1, width-2, 34)
                    assert json.loads(raw)["clip"] == [0., 0., width-2, 34.]
                    assert not button.testAttribute(QtCore.Qt.WA_NativeWindow)
        finally:
            button._material.close()
            window.close()
            window.deleteLater()
            app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_glass_toolbar_keeps_division_picks_and_frame_arrows(review_case):
    case = review_case
    frames = case._prepare_linkable_geometry()
    window = open_review(case, 2)
    window.annotation_mode.setChecked(False)
    buttons = {button.text(): button
               for button in window.toolbar_widget.findChildren(QtWidgets.QPushButton)}
    assert {"Link", "Clear", "Undo", "Earlier", "Detach", "Save", "Editor"} <= buttons.keys()
    for frame, index in ((1, 0), (1, 1), (0, 0)):
        window.select_cell(frame, index)
    expected = [(0, 0), (1, 0), (1, 1)]
    assert window.selected_objects() == expected
    assert window.link_button.isEnabled()
    assert len(window.status.text()) <= 100
    buttons["Undo"].click()
    assert set(window.selected_objects()) == {(1, 0), (1, 1)}
    window.select_cell(0, 0)
    buttons["Clear"].click()
    assert window.selected_objects() == []
    for frame, index in expected:
        window.select_cell(frame, index)
    window.link_button.click()
    assert window.selected_objects() == []
    assert {cell.source_parent_id for cell in frames[1]} == {frames[0][0].source_node_id}
    assert len(window.status.text()) <= 100

    # Reparenting controls into floating panels must not send arrows to the
    # slider or an individual pane's frame selector.
    native_child = QtGui.QWindow(window.windowHandle())
    try:
        pane = window.panes[-1]
        case.app.installEventFilter(pane.editor)
        targets = (buttons["Clear"], window.shell_width_slider,
                   window.frame_input, pane.viewer_widget, native_child)
        with patch.object(pane.editor, "step_sequence_forward") as individual_step:
            for target in targets:
                if isinstance(target, QtWidgets.QWidget):
                    target.setFocus()
                for forward, backward in ((QtCore.Qt.Key_Right, QtCore.Qt.Key_Left),
                                          (QtCore.Qt.Key_Down, QtCore.Qt.Key_Up)):
                    before = window.timeline.value()
                    QtTest.QTest.keyClick(target, forward)
                    assert window.timeline.value() == before + 1
                    QtTest.QTest.keyClick(target, backward)
                    assert window.timeline.value() == before
            individual_step.assert_not_called()
    finally:
        native_child.destroy()


def test_initializer_and_sync_report_the_visible_frame(review_case):
    case = review_case
    owner = case.owner
    owner._lineage_dataset_name = "Pos3"
    owner._reload_list(refresh=False)
    assert owner.frame_info_label.text() == "Pos3 · Frame 1 · 1 cell"
    assert not owner.frame_info_panel.isHidden()
    window = open_review(case, 2)
    for index, pane in enumerate(window.panes):
        assert pane.label.text() == f"Pos3 · Frame {index + 1} · 1 cell"
    owner.cells.clear()
    owner._reload_list(refresh=False)
    assert owner.frame_info_label.text() == "Pos3 · Frame 1 · 0 cells"


def test_initializer_corner_control_rows(review_case):
    case = review_case
    editor = case.owner
    editor.set_navigation_inset(56)
    editor.show()
    editor._reload_list(refresh=False)
    mode = editor.dimension_mode_button
    voxel = editor.voxel_display_toggle_button
    sidebar = editor.control_panel_toggle_button
    editor.toggle_voxel_display_panel(False)
    for width in (1400, 800):
        editor.resize(width, 720)
        case.app.processEvents()
        side_rect = bounds_in(sidebar, editor)
        mode_rect = bounds_in(mode, editor)
        info_rect = bounds_in(editor.frame_info_panel, editor)
        voxel_rect = bounds_in(voxel, editor)
        assert side_rect.right() < mode_rect.left() < mode_rect.right() < info_rect.left()
        assert abs(side_rect.center().y() - mode_rect.center().y()) <= 1
        assert mode_rect.top() == info_rect.top()
        icons = [bounds_in(w, editor) for w in editor.viewer_host._corner_widgets if w.isVisible()]
        assert icons and all(icon.top() == mode_rect.top() for icon in icons)
        assert all(icon.size() == mode_rect.size() and not icon.intersects(info_rect) for icon in icons)
        assert voxel_rect.left() == side_rect.left()
        assert voxel_rect.top() > info_rect.bottom()
        assert voxel.arrowType() == QtCore.Qt.DownArrow
    editor.toggle_voxel_display_panel(True)
    assert voxel.arrowType() == QtCore.Qt.UpArrow
    assert editor.voxel_display_panel.y() > voxel.geometry().bottom()
    editor.set_control_panel_visible(True)
    case.app.processEvents()
    assert bounds_in(voxel, editor).left() > editor.control_panel.geometry().right()
    assert bounds_in(mode, editor).left() > editor.control_panel.geometry().right()
