"""Viewer containers, collapsible sections and small view action buttons.

Layout and presentation live here; callers connect actions to their workspace.
"""
from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets

from .native_glass import NativeGlassRegion
from .visual_style import fancy_effects_enabled


class ViewerGlassToolButton(QtWidgets.QToolButton):
    """Shared canvas control: AppKit draws material, Qt retains every action."""

    def __init__(self, parent=None, *, symbol="", accent="#c5e8ff"):
        super().__init__(parent)
        self._glass_symbol = symbol
        self._glass_accent = accent
        self._material = NativeGlassRegion(self, role="viewer_button")
        self.setProperty("nativeGlassTooltips", True)
        self.setAttribute(QtCore.Qt.WA_Hover)
        self.setAutoFillBackground(False)
        # Opaque application-wide QToolButton backgrounds must not sit below
        # a native region, where AppKit would otherwise refract a black square.
        self.setStyleSheet("QToolButton { background: transparent; border: 0; padding: 0; min-width: 0; min-height: 0; }")
        self.pressed.connect(self.update)
        self.released.connect(self.update)
        self.toggled.connect(self.update)

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def _native(self, symbol=None, *, active=None):
        if symbol is None:
            symbol = self._glass_symbol or {
                QtCore.Qt.LeftArrow: "chevron.left", QtCore.Qt.RightArrow: "chevron.right",
                QtCore.Qt.UpArrow: "chevron.up", QtCore.Qt.DownArrow: "chevron.down",
            }.get(self.arrowType(), "plus" if self.text() == "+" else "")
        return self._material.update(
            QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1), symbol=symbol,
            color=QtGui.QColor(self.property("toolAccent") or self._glass_accent),
            active=self.isChecked() if active is None else active,
            hovered=self.underMouse() or self.hasFocus(), pressed=self.isDown(),
        )

    def _paint_plain_plate(self, painter):
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(self.palette().color(QtGui.QPalette.Mid))
        role = QtGui.QPalette.Highlight if self.isChecked() or self.isDown() else QtGui.QPalette.Button
        # The transparent local stylesheet changes this widget's Button brush;
        # the application palette retains the intended opaque plain fallback.
        painter.setBrush(QtWidgets.QApplication.palette().color(role))
        painter.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1), 7, 7)

    def paintEvent(self, event):
        if self._native():
            return
        painter = QtGui.QPainter(self)
        self._paint_plain_plate(painter)
        group = QtGui.QPalette.Active if self.isEnabled() else QtGui.QPalette.Disabled
        painter.setPen(self.palette().color(group, QtGui.QPalette.ButtonText))
        if not self.icon().isNull():
            size = self.iconSize().boundedTo(self.size() - QtCore.QSize(8, 8))
            bounds = QtCore.QRect(QtCore.QPoint(), size)
            bounds.moveCenter(self.rect().center())
            self.icon().paint(painter, bounds, QtCore.Qt.AlignCenter,
                              QtGui.QIcon.Normal if self.isEnabled() else QtGui.QIcon.Disabled)
        elif self.arrowType() != QtCore.Qt.NoArrow:
            painter.setPen(QtGui.QPen(painter.pen().color(), 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
            painter.translate(QtCore.QPointF(self.rect().center()))
            painter.rotate({QtCore.Qt.RightArrow: 0, QtCore.Qt.DownArrow: 90,
                            QtCore.Qt.LeftArrow: 180, QtCore.Qt.UpArrow: 270}[self.arrowType()])
            painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(-2, -4), QtCore.QPointF(2, 0), QtCore.QPointF(-2, 4)]))
        else:
            painter.setFont(self.font())
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, self.text())


class GuardedHorizontalRow(QtWidgets.QWidget):
    """A compact row that always reserves paint clearance around its controls.

    Styled buttons can paint a border a little beyond the text metrics used by
    a parent form layout.  A plain QWidget row therefore becomes fragile when
    the platform style or application font changes.  This row makes the safe
    space part of its own size hint, so the following form row cannot move into
    the controls' painted area.
    """

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        vertical_clearance: int = 10,
        spacing: int = 8,
    ) -> None:
        super().__init__(parent)
        self._vertical_clearance = max(0, int(vertical_clearance))
        self.content_layout = QtWidgets.QHBoxLayout(self)
        self.content_layout.setContentsMargins(
            0,
            self._vertical_clearance,
            0,
            self._vertical_clearance,
        )
        self.content_layout.setSpacing(max(0, int(spacing)))
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )

    @property
    def vertical_clearance(self) -> int:
        return self._vertical_clearance

    def _guarded_size_hint(self, base_hint: QtCore.QSize) -> QtCore.QSize:
        layout_hint = self.content_layout.sizeHint().expandedTo(
            self.content_layout.minimumSize()
        )
        child_height = 0
        for index in range(self.content_layout.count()):
            widget = self.content_layout.itemAt(index).widget()
            if widget is None:
                continue
            child_height = max(
                child_height,
                widget.minimumHeight(),
                widget.minimumSizeHint().height(),
                widget.sizeHint().height(),
            )
        required_height = child_height + (2 * self._vertical_clearance)
        return QtCore.QSize(
            max(base_hint.width(), layout_hint.width()),
            max(base_hint.height(), layout_hint.height(), required_height),
        )

    def sizeHint(self) -> QtCore.QSize:
        return self._guarded_size_hint(super().sizeHint())

    def minimumSizeHint(self) -> QtCore.QSize:
        return self._guarded_size_hint(super().minimumSizeHint())

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (
            QtCore.QEvent.FontChange,
            QtCore.QEvent.StyleChange,
            QtCore.QEvent.ApplicationFontChange,
        ):
            self.content_layout.invalidate()
            self.updateGeometry()


class CollapsibleSection(QtWidgets.QFrame):
    """A compact control section whose body can be hidden without rebuilding it."""

    expandedChanged = QtCore.pyqtSignal(bool)

    def __init__(self, title: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._expanded = True
        self.setObjectName("CollapsibleSection")

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.header = QtWidgets.QFrame(self)
        self.header.setObjectName("SectionHeader")
        header_layout = QtWidgets.QHBoxLayout(self.header)
        header_layout.setContentsMargins(12, 7, 7, 7)
        header_layout.setSpacing(8)

        self.title_label = QtWidgets.QLabel(title, self.header)
        self.title_label.setObjectName("SectionTitle")
        header_layout.addWidget(self.title_label, 1)

        self.toggle_button = ViewerGlassToolButton(self.header)
        self.toggle_button.setObjectName("SectionToggleButton")
        self.toggle_button.setFixedSize(24, 24)
        self.toggle_button.setAutoRaise(True)
        self.toggle_button.clicked.connect(self.toggle)
        header_layout.addWidget(self.toggle_button)
        outer.addWidget(self.header)

        self.body = QtWidgets.QWidget(self)
        self.body.setObjectName("SectionBody")
        outer.addWidget(self.body)
        self._refresh_toggle_button()

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self.body.setVisible(expanded)
        self.updateGeometry()
        self._refresh_toggle_button()
        self.expandedChanged.emit(expanded)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def _refresh_toggle_button(self) -> None:
        self.setProperty("expanded", self._expanded)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()
        if self._expanded:
            self.toggle_button.setArrowType(QtCore.Qt.DownArrow)
            action = "Collapse"
        else:
            self.toggle_button.setArrowType(QtCore.Qt.RightArrow)
            action = "Expand"
        title = self.title_label.text()
        self.toggle_button.setToolTip(f"{action} {title}")
        self.toggle_button.setAccessibleName(f"{action} {title}")


class PanelHeightResizeHandle(QtWidgets.QWidget):
    """Small bottom-edge handle used to resize an in-canvas control panel."""

    heightRequested = QtCore.pyqtSignal(int)
    resizeFinished = QtCore.pyqtSignal(int)

    def __init__(
        self,
        target: QtWidgets.QWidget,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._target = target
        self._drag_start_y: int | None = None
        self._drag_start_height = 0
        self.setObjectName("PanelHeightResizeHandle")
        self.setFixedHeight(10)
        self.setCursor(QtCore.Qt.SizeVerCursor)
        self.setToolTip("Drag to resize this panel")
        self.setAccessibleName("Resize voxel and display panel")
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )

    def _requested_height(self, event: QtGui.QMouseEvent) -> int:
        if self._drag_start_y is None:
            return self._target.height()
        return self._drag_start_height + event.globalPos().y() - self._drag_start_y

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self._drag_start_y = event.globalPos().y()
        self._drag_start_height = self._target.height()
        self.grabMouse()
        self.update()
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_start_y is None or not (event.buttons() & QtCore.Qt.LeftButton):
            super().mouseMoveEvent(event)
            return
        self.heightRequested.emit(self._requested_height(event))
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton or self._drag_start_y is None:
            super().mouseReleaseEvent(event)
            return
        requested_height = self._requested_height(event)
        self.heightRequested.emit(requested_height)
        self._drag_start_y = None
        self.releaseMouse()
        self.update()
        self.resizeFinished.emit(requested_height)
        event.accept()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        color = (QtGui.QColor(235, 241, 249, 155 if self._drag_start_y is not None else 90)
                 if fancy_effects_enabled() else self.palette().color(QtGui.QPalette.WindowText))
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(color)
        width = min(74.0, max(34.0, float(self.width()) * 0.18))
        rect = QtCore.QRectF(
            (float(self.width()) - width) * 0.5,
            (float(self.height()) - 3.0) * 0.5,
            width,
            3.0,
        )
        painter.drawRoundedRect(rect, 1.5, 1.5)


class OverlaySidebarHost(QtWidgets.QWidget):
    """Keep the scene full size while tools float over its left edge.

    The sidebar has its own vertical scrolling. It never takes width away
    from the underlying image or promotes the OpenGL canvas to a native view.
    Callers can use sidebarWidthChanged to keep foreground actions clear.
    """

    expandedChanged = QtCore.pyqtSignal(bool)
    sidebarWidthChanged = QtCore.pyqtSignal(int)

    def __init__(self, content, sidebar, parent=None, *, sidebar_width=360):
        super().__init__(parent)
        self.content = content
        self.sidebar = sidebar
        self._expanded = True
        self._sidebar_width = max(240, int(sidebar_width))
        self._last_visible_width = -1
        content.setParent(self)
        sidebar.setParent(self)
        sidebar.setProperty("overlaySidebar", True)
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.toggle_button = ViewerGlassToolButton(self)
        self.toggle_button.setObjectName("OverlaySidebarToggle")
        self.toggle_button.setFixedSize(28, 28)
        self.toggle_button.clicked.connect(lambda: self.set_expanded(not self._expanded))
        self._place_children()

    @property
    def visible_sidebar_width(self):
        return self.sidebar.width() if self._expanded else 0

    def is_expanded(self):
        return self._expanded

    def set_sidebar_width(self, width):
        self._sidebar_width = max(240, int(width))
        self._place_children()

    def set_expanded(self, expanded):
        expanded = bool(expanded)
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self._place_children()
        self.expandedChanged.emit(expanded)

    def _place_children(self):
        self.content.setGeometry(self.rect())
        self.content.lower()
        width = min(self.width(), self._sidebar_width)
        self.sidebar.setGeometry(0, 0, max(0, width), self.height())
        self.sidebar.setVisible(self._expanded)
        self.sidebar.raise_()
        x = max(6, width - 34) if self._expanded else 6
        self.toggle_button.move(x, 6)
        self.toggle_button.setArrowType(QtCore.Qt.LeftArrow if self._expanded else QtCore.Qt.RightArrow)
        label = "Hide tools" if self._expanded else "Show tools"
        self.toggle_button.setToolTip(label)
        self.toggle_button.setAccessibleName(label)
        self.toggle_button.raise_()
        current = self.visible_sidebar_width
        if current != self._last_visible_width:
            self._last_visible_width = current
            self.sidebarWidthChanged.emit(current)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_children()

    def showEvent(self, event):
        super().showEvent(event)
        self._place_children()


class ViewerHostFrame(QtWidgets.QFrame):
    """Keep compact corner actions above the embedded napari widget."""

    resized = QtCore.pyqtSignal()
    timelineTopChanged = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("nativeGlassTooltips", True)
        self._corner_widgets: list[QtWidgets.QWidget] = []
        self._center_overlay_widget: QtWidgets.QWidget | None = None
        self._top_right_panel_widget: QtWidgets.QWidget | None = None
        self._top_left_button_widget: QtWidgets.QWidget | None = None
        self._top_left_mode_widget: QtWidgets.QWidget | None = None
        self._top_left_panel_widget: QtWidgets.QWidget | None = None
        self.timeline_top = None
        self._bottom_overlay_widget: QtWidgets.QWidget | None = None
        self._bottom_overlay_toggle: QtWidgets.QWidget | None = None
        self._above_timeline_widget: QtWidgets.QWidget | None = None
        self._top_left_x_offset = 0
        self._voxel_column_x: int | None = None
        self._top_overlay_inset = 0
        self.outer_right = False
        self._corner_bottom = 0

    def set_top_overlay_inset(self, height: int) -> None:
        """Make room for review chrome without reducing the 3D canvas."""
        height = max(0, int(height))
        if height == self._top_overlay_inset:
            return
        self._top_overlay_inset = height
        self.position_corner_widget()
        self.position_center_overlay_widget()
        self.position_top_right_panel_widget()
        self.position_top_left_widgets()

    def set_corner_widget(self, widget: QtWidgets.QWidget) -> None:
        self.set_corner_widgets(widget)

    def set_corner_widgets(self, *widgets: QtWidgets.QWidget) -> None:
        self._corner_widgets = list(widgets)
        for widget in self._corner_widgets:
            widget.setParent(self)
            widget.installEventFilter(self)
        self.position_corner_widget()

    def position_corner_widget(self) -> None:
        if not self._corner_widgets:
            return
        margin = 10
        spacing = 6
        visible = [widget for widget in self._corner_widgets if not widget.isHidden()]
        y = margin + self._top_overlay_inset
        obstacles = (self._top_left_button_widget, self._top_left_mode_widget,
                     getattr(self, "frame_info_panel", None))
        # Reserve only controls intersecting this row. A wrapped label may
        # occupy several rows, while the voxel toggle occupies the second.
        remaining = list(visible)
        self._corner_bottom = y
        while remaining:
            height = max(widget.height() for widget in remaining)
            reserved = margin
            next_y = y
            for widget in obstacles:
                if widget is None or widget.isHidden():
                    continue
                rect = widget.geometry()
                if rect.top() < y + height and rect.bottom() >= y:
                    edge = self.width() - rect.left() if self.outer_right else rect.right() + 1
                    reserved = max(reserved, edge + spacing)
                    next_y = max(next_y, rect.bottom() + 1 + spacing)
            space = self.width() - margin - reserved
            row = []
            width = 0
            while remaining:
                item = remaining[0]
                needed = item.width() + (spacing if row else 0)
                if width + needed > space:
                    break
                row.append(remaining.pop(0))
                width += needed
            if not row:
                if next_y > y:
                    y = next_y
                    continue
                row.append(remaining.pop(0))
                width = row[0].width()
            x = margin if self.outer_right else max(margin, self.width() - margin - width)
            for item in row:
                item.move(x, y)
                item.raise_()
                x += item.width() + spacing
            self._corner_bottom = y + max(item.height() for item in row)
            y = self._corner_bottom + spacing

    def set_center_overlay_widget(self, widget: QtWidgets.QWidget) -> None:
        self._center_overlay_widget = widget
        widget.setParent(self)
        self.position_center_overlay_widget()

    def position_center_overlay_widget(self) -> None:
        widget = self._center_overlay_widget
        if widget is None:
            return
        widget.adjustSize()
        widget.move(max(10, (self.width() - widget.width()) // 2), 16 + self._top_overlay_inset)
        widget.raise_()

    def set_top_right_panel_widget(self, widget: QtWidgets.QWidget) -> None:
        self._top_right_panel_widget = widget
        widget.setParent(self)
        self.position_top_right_panel_widget()

    def position_top_right_panel_widget(self) -> None:
        widget = self._top_right_panel_widget
        if widget is None:
            return
        widget.adjustSize()
        margin = 10
        widget.move(margin if self.outer_right else max(margin, self.width() - widget.width() - margin),
                    max(50 + self._top_overlay_inset, self._corner_bottom + 8))
        widget.raise_()

    def set_top_left_widgets(
        self,
        button: QtWidgets.QWidget,
        panel: QtWidgets.QWidget,
        mode_button: QtWidgets.QWidget | None = None,
    ) -> None:
        self._top_left_button_widget = button
        self._top_left_mode_widget = mode_button
        self._top_left_panel_widget = panel
        button.setParent(self)
        if mode_button is not None:
            mode_button.setParent(self)
        panel.setParent(self)
        self.position_top_left_widgets()

    def set_top_left_x_offset(self, offset: int, *, voxel_column_x: int | None = None) -> None:
        """Move canvas controls aside when another overlay occupies the corner."""

        offset = max(0, int(offset))
        if (offset, voxel_column_x) == (self._top_left_x_offset, self._voxel_column_x):
            return
        self._top_left_x_offset = offset
        self._voxel_column_x = voxel_column_x
        self.position_top_left_widgets()

    def position_top_left_widgets(self) -> None:
        button = self._top_left_button_widget
        panel = self._top_left_panel_widget
        if button is None or panel is None:
            return
        margin = 10
        x = margin + self._top_left_x_offset
        y = margin + self._top_overlay_inset
        info = getattr(self, "frame_info_panel", None)
        mode_button = self._top_left_mode_widget
        if self._voxel_column_x is not None and mode_button is not None:
            mode_x = self.width() - x - mode_button.width() if self.outer_right else x
            mode_button.move(mode_x, y)
            info_x = x + mode_button.width() + 6
            row_height = mode_button.height()
            if info is not None and not info.isHidden():
                label = info.layout().itemAt(0).widget()
                available = max(1, self.width() - info_x - margin)
                width = min(label.fontMetrics().horizontalAdvance(label.text()) + 28, available)
                height = max(30, info.layout().heightForWidth(width))
                info.setGeometry(info_x, y, width, height)
                info.raise_()
                row_height = max(row_height, height)
            y += row_height + 6
            x = self._voxel_column_x
        elif mode_button is not None:
            mode_button.move(x + button.width() + 6, y)
        if mode_button is not None:
            mode_button.raise_()
        button.move(self.width() - x - button.width() if self.outer_right else x, y)
        if not panel.property("userResizablePanel"):
            panel.adjustSize()
        button.raise_()
        panel.raise_()
        self.position_corner_widget()
        panel_x = max(0, self.width() - x - panel.width()) if self.outer_right else x
        panel.move(panel_x, max(y + button.height() + 10, self._corner_bottom + 8))
        self.position_top_right_panel_widget()

    def set_bottom_overlay_widgets(
        self,
        panel: QtWidgets.QWidget,
        toggle: QtWidgets.QWidget,
    ) -> None:
        self._bottom_overlay_widget = panel
        self._bottom_overlay_toggle = toggle
        panel.setParent(self)
        toggle.setParent(self)
        self.position_bottom_overlay_widgets()

    def position_bottom_overlay_widgets(self) -> None:
        panel = self._bottom_overlay_widget
        toggle = self._bottom_overlay_toggle
        if panel is None or toggle is None:
            return
        margin = 10
        # Reserve a real lane for the collapse button so it cannot cover the
        # final frame value at the right edge of either slider.
        panel_width = max(260, self.width() - margin * 2 - 40)
        panel.setFixedWidth(panel_width)
        panel.adjustSize()
        panel.move(margin, max(margin, self.height() - panel.height() - margin))
        toggle.move(
            max(margin, self.width() - toggle.width() - margin - 6),
            max(margin, self.height() - toggle.height() - margin - 6),
        )
        panel.raise_()
        toggle.raise_()
        self.position_above_timeline_widget()
        timeline_top = None if panel.isHidden() else panel.y()
        if self.timeline_top != timeline_top:
            self.timeline_top = timeline_top
            self.timelineTopChanged.emit()

    def set_above_timeline_widget(self, widget: QtWidgets.QWidget) -> None:
        """Float an action above the timeline without taking any rail width."""
        self._above_timeline_widget = widget
        widget.setParent(self)
        widget.installEventFilter(self)
        self.position_above_timeline_widget()

    def position_above_timeline_widget(self) -> None:
        widget = self._above_timeline_widget
        if widget is None:
            return
        margin = 10
        widget.adjustSize()
        panel = self._bottom_overlay_widget
        bottom = panel.y() - 7 if panel is not None and not panel.isHidden() else self.height() - margin
        widget.move(margin if self.outer_right else max(margin, self.width() - widget.width() - margin),
                    max(margin, bottom - widget.height()))
        widget.raise_()

    def eventFilter(self, watched, event):
        if watched in self._corner_widgets and event.type() in (
            QtCore.QEvent.Show, QtCore.QEvent.Hide, QtCore.QEvent.Resize,
        ):
            self.position_corner_widget()
            self.position_top_right_panel_widget()
        if watched is self._above_timeline_widget and event.type() in (
            QtCore.QEvent.Show, QtCore.QEvent.LayoutRequest,
        ):
            self.position_above_timeline_widget()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self.position_corner_widget()
        self.position_center_overlay_widget()
        self.position_top_right_panel_widget()
        self.position_top_left_widgets()
        self.position_bottom_overlay_widgets()
        self.resized.emit()


class DimensionModeToolButton(ViewerGlassToolButton):
    """Studio 2D and 3D switch with a small stacked-slice icon."""

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        if self._native("square.3.layers.3d" if self.isChecked() else "rectangle"):
            return
        painter = QtGui.QPainter(self)
        self._paint_plain_plate(painter)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        color = self.palette().color(QtGui.QPalette.ButtonText)
        color.setAlpha(225 if self.isChecked() else 165)
        painter.setPen(QtGui.QPen(color, 1.5, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.setBrush(QtCore.Qt.NoBrush)
        center = QtCore.QPointF(self.width() / 2.0, self.height() / 2.0)
        if self.isChecked():
            for offset in (-4.0, 0.0, 4.0):
                painter.drawRoundedRect(
                    QtCore.QRectF(center.x() - 7.0, center.y() - 4.0 + offset, 14.0, 8.0),
                    2.0,
                    2.0,
                )
        else:
            painter.drawRoundedRect(
                QtCore.QRectF(center.x() - 7.5, center.y() - 6.0, 15.0, 12.0),
                2.0,
                2.0,
            )
            painter.drawLine(
                QtCore.QPointF(center.x() - 4.0, center.y()),
                QtCore.QPointF(center.x() + 4.0, center.y()),
            )

class FullscreenToolButton(ViewerGlassToolButton):
    """Draw a high contrast full screen icon that follows the active palette."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._exit_mode = False

    def set_exit_mode(self, enabled: bool) -> None:
        self._exit_mode = bool(enabled)
        self.update()

    def is_exit_mode(self) -> bool:
        return self._exit_mode

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        if self._native("arrow.down.right.and.arrow.up.left" if self._exit_mode else "arrow.up.left.and.arrow.down.right"):
            return
        painter = QtGui.QPainter(self)
        self._paint_plain_plate(painter)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        color = (QtGui.QColor(self.property("toolAccent") or "#34D399")
                 if fancy_effects_enabled() else self.palette().color(QtGui.QPalette.ButtonText))
        if not self.isEnabled():
            color.setAlpha(110)
        pen = QtGui.QPen(color, 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
        painter.setPen(pen)

        cx = self.width() * 0.5
        cy = self.height() * 0.5
        if self._exit_mode:
            corners = (
                ((cx - 7, cy - 2), (cx - 2, cy - 2), (cx - 2, cy - 7)),
                ((cx + 7, cy - 2), (cx + 2, cy - 2), (cx + 2, cy - 7)),
                ((cx - 7, cy + 2), (cx - 2, cy + 2), (cx - 2, cy + 7)),
                ((cx + 7, cy + 2), (cx + 2, cy + 2), (cx + 2, cy + 7)),
            )
        else:
            corners = (
                ((cx - 2, cy - 7), (cx - 7, cy - 7), (cx - 7, cy - 2)),
                ((cx + 2, cy - 7), (cx + 7, cy - 7), (cx + 7, cy - 2)),
                ((cx - 2, cy + 7), (cx - 7, cy + 7), (cx - 7, cy + 2)),
                ((cx + 2, cy + 7), (cx + 7, cy + 7), (cx + 7, cy + 2)),
            )
        for start, corner, end in corners:
            path = QtGui.QPainterPath(QtCore.QPointF(*start))
            path.lineTo(QtCore.QPointF(*corner))
            path.lineTo(QtCore.QPointF(*end))
            painter.drawPath(path)


class CameraViewToolButton(ViewerGlassToolButton):
    """Draw a 3D ellipsoid with an orbit arrow for camera rotation mode."""

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        if self._native("globe"):
            return
        painter = QtGui.QPainter(self)
        self._paint_plain_plate(painter)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        enabled = self.isEnabled()
        active = self.isChecked()
        accent = (QtGui.QColor("#33C7FF") if fancy_effects_enabled()
                  else self.palette().color(QtGui.QPalette.ButtonText))
        if not enabled:
            accent.setAlpha(90)
        elif active:
            accent.setAlpha(255)
        else:
            accent.setAlpha(205)
        painter.setPen(
            QtGui.QPen(
                accent,
                1.8 if active else 1.55,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
                QtCore.Qt.RoundJoin,
            )
        )
        painter.setBrush(QtCore.Qt.NoBrush)

        cx = self.width() * 0.5
        cy = self.height() * 0.5
        # Globe: a vertical meridian and horizontal equator make this read as
        # a 3D object instead of a visibility or inspection control.
        painter.drawEllipse(QtCore.QRectF(cx - 5.1, cy - 6.2, 10.2, 12.4))
        painter.drawEllipse(QtCore.QRectF(cx - 5.0, cy - 2.5, 10.0, 5.0))
        painter.drawEllipse(QtCore.QRectF(cx - 2.1, cy - 6.0, 4.2, 12.0))

        # Orbit arc and arrowhead communicate rotating the 3D camera/object.
        orbit = QtCore.QRectF(cx - 9.0, cy - 8.5, 18.0, 17.0)
        painter.drawArc(orbit, 30 * 16, 250 * 16)
        arrow = QtGui.QPainterPath(QtCore.QPointF(cx + 7.0, cy - 5.0))
        arrow.lineTo(QtCore.QPointF(cx + 9.0, cy - 8.2))
        arrow.lineTo(QtCore.QPointF(cx + 4.9, cy - 7.7))
        painter.drawPath(arrow)


class NapariToolsButton(ViewerGlassToolButton):
    """Draw a compact wrench for the optional native napari panels."""

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        if self._native("wrench.and.screwdriver"):
            return
        painter = QtGui.QPainter(self)
        self._paint_plain_plate(painter)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        color = (QtGui.QColor(self.property("toolAccent") or "#FBBF24")
                 if fancy_effects_enabled() else self.palette().color(QtGui.QPalette.ButtonText))
        color.setAlpha(220 if self.isChecked() else 155)
        if not self.isEnabled():
            color.setAlpha(90)
        painter.setPen(
            QtGui.QPen(
                color,
                2.0,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
                QtCore.Qt.RoundJoin,
            )
        )
        painter.setBrush(QtCore.Qt.NoBrush)

        center = QtCore.QPointF(self.width() * 0.5, self.height() * 0.5)
        painter.save()
        painter.translate(center)
        painter.rotate(-42.0)
        painter.drawLine(QtCore.QPointF(0.0, -1.5), QtCore.QPointF(0.0, 8.0))
        painter.drawEllipse(QtCore.QPointF(0.0, 10.0), 2.2, 2.2)
        jaw = QtGui.QPainterPath(QtCore.QPointF(-4.5, -9.0))
        jaw.cubicTo(-5.2, -4.0, -2.5, -1.0, 0.0, -1.0)
        jaw.cubicTo(2.5, -1.0, 5.2, -4.0, 4.5, -9.0)
        jaw.lineTo(QtCore.QPointF(1.7, -6.3))
        jaw.lineTo(QtCore.QPointF(-1.7, -6.3))
        jaw.closeSubpath()
        painter.drawPath(jaw)
        painter.restore()


class DiagnosticModeToolButton(ViewerGlassToolButton):
    """Overlay toggle for diagnostic mode, drawn as a magnifier with a dot."""

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        if self._native("magnifyingglass"):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        self._paint_plain_plate(painter)
        # Keep this tool's orange identity visible while the active fill makes
        # its state easy to spot at a glance.
        on = self.isChecked() and self.isEnabled()
        if on:
            # Same body as the glass plate underneath, so the green fills it
            # rather than sitting on it as a circle with the plate's corners
            # showing around the outside.
            plate = QtCore.QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
            corner = min(11.0, plate.height() / 2.0)
            painter.setPen(QtCore.Qt.NoPen)
            accent = (QtGui.QColor(self.property("toolAccent") or "#F97316")
                      if fancy_effects_enabled() else self.palette().color(QtGui.QPalette.Highlight))
            accent.setAlpha(248)
            painter.setBrush(accent)
            painter.drawRoundedRect(plate, corner, corner)
            painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 205), 1.2))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRoundedRect(plate, corner, corner)

        color = (QtGui.QColor(self.property("toolAccent") or "#F97316")
                 if fancy_effects_enabled() else self.palette().color(QtGui.QPalette.ButtonText))
        if not self.isEnabled():
            color.setAlpha(90)
        elif on:
            # Dark glass over the green, so the lens reads as cut out of it.
            color = (QtGui.QColor(12, 30, 20, 255) if fancy_effects_enabled()
                     else self.palette().color(QtGui.QPalette.HighlightedText))
        else:
            color.setAlpha(190)
        center = QtCore.QPointF(self.width() / 2.0 - 1.5, self.height() / 2.0 - 1.5)
        painter.setPen(
            QtGui.QPen(color, 2.1 if on else 1.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
        )
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawEllipse(center, 5.6, 5.6)
        painter.drawLine(
            QtCore.QPointF(center.x() + 4.2, center.y() + 4.2),
            QtCore.QPointF(center.x() + 8.4, center.y() + 8.4),
        )
        # The dot inside the lens is the cell being looked at.
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(center, 1.9, 1.9)


class OverlayVisibilityButton(ViewerGlassToolButton):
    """Draw a compact icon for comparing the image with its cell overlays."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._observation_mode = ""

    def set_observation_mode(self, mode: str) -> None:
        self._observation_mode = str(mode)
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        if self._native("eye.slash", active=bool(self._observation_mode)):
            return
        painter = QtGui.QPainter(self)
        self._paint_plain_plate(painter)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        color = (QtGui.QColor(self.property("toolAccent") or "#A78BFA")
                 if fancy_effects_enabled() else self.palette().color(QtGui.QPalette.ButtonText))
        color.setAlpha(235 if self._observation_mode else 175)
        if not self.isEnabled():
            color.setAlpha(90)
        painter.setPen(QtGui.QPen(color, 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.setBrush(QtCore.Qt.NoBrush)
        center = QtCore.QPointF(self.width() * 0.5, self.height() * 0.5)
        painter.drawEllipse(center, 7.5, 5.0)
        painter.drawEllipse(center, 3.0, 2.2)
        painter.drawLine(QtCore.QPointF(center.x() - 8.5, center.y() + 8.0),
                         QtCore.QPointF(center.x() + 8.5, center.y() - 8.0))


class NewViewerToolButton(ViewerGlassToolButton):
    """Single-click choices for synchronized or independent 3D workspaces."""

    doubleClicked = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setText("+")
        self.setToolTip("Single click: synchronized views. Double click: independent window.")
        self.setAccessibleName("3D view layout")
        self._ignore_double_release = False
        self._single_click_timer = QtCore.QTimer(self)
        self._single_click_timer.setSingleShot(True)
        self._single_click_timer.timeout.connect(lambda: self.clicked.emit())
        self.clicked.connect(self._show_layout_menu)

    def _show_layout_menu(self) -> None:
        if self.menu() is not None:
            self.menu().popup(self.mapToGlobal(QtCore.QPoint(0, self.height())))

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self.setDown(True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self.setDown(False)
            if self._ignore_double_release:
                self._ignore_double_release = False
            elif self.rect().contains(event.pos()):
                self._single_click_timer.start(QtWidgets.QApplication.doubleClickInterval())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self._single_click_timer.stop()
            self.setDown(False)
            self._ignore_double_release = True
            self.doubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

