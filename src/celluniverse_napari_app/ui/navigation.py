"""Page navigation: AppKit material and symbols, ordinary Qt input."""
from PyQt5 import QtCore, QtGui, QtWidgets

from .native_glass import NativeGlassRegion, measure_native_button_width
from .visual_style import fancy_effects_enabled


PAGE_APPEARANCE = {
    'home': ('house.fill', '#ffbd60'),
    'gallery': ('square.grid.2x2.fill', '#5aa7ff'),
    'initializer': ('circle.hexagongrid.fill', '#38d6be'),
    'lineage_creator': ('arrow.triangle.branch', '#b08aff'),
    'monitor': ('waveform.path.ecg', '#ff9864'),
    'diagnostics': ('magnifyingglass.circle.fill', '#42c9ea'),
    'video': ('film.fill', '#ff6579'),
}

INITIALIZER_ACCENT = QtGui.QColor(PAGE_APPEARANCE["initializer"][1])


def _group_icon(page_key):
    symbol, color = PAGE_APPEARANCE[page_key]
    accent = QtGui.QColor(color)
    from .native_glass import native_symbol_icon
    icon = native_symbol_icon(symbol, accent)
    if icon is not None and not icon.isNull():
        return icon
    pixmap = QtGui.QPixmap(32, 32)
    pixmap.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.scale(32 / 18, 32 / 18)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setPen(QtGui.QPen(accent, 1.7, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
    painter.setBrush(QtCore.Qt.NoBrush)
    paint_page_icon(painter, page_key)
    painter.end()
    return QtGui.QIcon(pixmap)


class FloatingNavigationBar(QtWidgets.QToolBar):
    widthChanged = QtCore.pyqtSignal(int)

    def set_content_widget(self, widget):
        # A QWidgetAction can be moved into QToolBar's overflow popup before
        # the row has a chance to replace text labels with icons on resize.
        self._content = widget
        widget.setParent(self)
        widget.setGeometry(self.rect().adjusted(9, 4, -9, -4))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        outline = QtGui.QPainterPath()
        outline.addRoundedRect(QtCore.QRectF(self.rect()), 18, 18)
        self.setMask(QtGui.QRegion(outline.toFillPolygon().toPolygon()))
        if event.size().width() != event.oldSize().width():
            self.widthChanged.emit(event.size().width())
        if hasattr(self, "_content"):
            self._content.setGeometry(self.rect().adjusted(9, 4, -9, -4))
            self._content.layout().activate()


class DatasetTabBar(QtWidgets.QTabBar):
    def __init__(self, page_key, parent=None):
        super().__init__(parent)
        self.accent = QtGui.QColor(PAGE_APPEARANCE[page_key][1])
        self.active_fill = QtGui.QColor("#43332d" if page_key == "monitor" else "#263c3b")
        self.page_active = True
        self.setMouseTracking(True)
        self.setFixedHeight(30)
        self.setIconSize(QtCore.QSize(16, 16))
        font = self.font()
        font.setPixelSize(12)
        self.setFont(font)

    def tabSizeHint(self, index):
        name = self.tabText(index).replace("&&", "&")
        return QtCore.QSize(self.fontMetrics().horizontalAdvance(name) + 66, 30)

    def minimumTabSizeHint(self, index):
        # Scroll whole dataset titles when the strip fills up.
        return self.tabSizeHint(index)

    def _active_outline(self, rect):
        left, right = rect.left(), rect.right() + 1
        foot, top = self.height() - 1, 1
        path = QtGui.QPainterPath(QtCore.QPointF(left, foot))
        path.quadTo(left + 7, foot, left + 7, foot - 7)
        path.lineTo(left + 7, top + 8)
        path.quadTo(left + 7, top, left + 15, top)
        path.lineTo(right - 15, top)
        path.quadTo(right - 7, top, right - 7, top + 8)
        path.lineTo(right - 7, foot - 7)
        path.quadTo(right - 7, foot, right, foot)
        return path

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setClipRegion(event.region())
        text_color = self.palette().color(QtGui.QPalette.WindowText)
        # Stylesheets can leave Window dark in the light theme. WindowText
        # is the color actually used to draw the name over the selected fill.
        dark = text_color.lightness() >= 128
        active = self.currentIndex() if self.page_active else -1
        hovered = self.tabAt(self.mapFromGlobal(QtGui.QCursor.pos())) if self.underMouse() else -1
        foot = self.height() - 1
        for index in range(self.count()):
            rect = self.tabRect(index)
            if not rect.intersects(event.rect()):
                continue
            left, right = rect.left(), rect.right() + 1
            if index == active:
                path = self._active_outline(rect)
                painter.fillPath(path, self.active_fill if dark else QtGui.QColor("#ffffff"))
                painter.setPen(QtGui.QPen(self.accent, 2, QtCore.Qt.SolidLine, QtCore.Qt.FlatCap))
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.drawPath(path)
            else:
                if index == hovered:
                    painter.setPen(QtCore.Qt.NoPen)
                    hover = QtGui.QColor(self.accent)
                    hover.setAlpha(38)
                    painter.setBrush(hover)
                    painter.drawRoundedRect(QtCore.QRectF(rect).adjusted(3, 2, -3, -4), 6, 6)
                if index > 0 and index - 1 != active:
                    painter.setPen(QtGui.QPen(QtGui.QColor(130, 148, 145, 90), 1))
                    painter.drawLine(left, 8, left, 21)
                painter.fillRect(QtCore.QRect(left, foot - 1, rect.width(), 2), self.accent)
            icon_rect = QtCore.QRect(left + 13, (self.height()-16)//2, 16, 16)
            self.tabIcon(index).paint(painter, icon_rect)
            close = self.tabButton(index, QtWidgets.QTabBar.RightSide)
            text_start = icon_rect.right() + 6
            text_end = close.x() - 3 if close is not None else right - 9
            label_rect = QtCore.QRect(text_start, 0, max(0, text_end - text_start), self.height()-2)
            label = self.tabText(index).replace("&&", "&")
            painter.setPen(text_color)
            if self.fontMetrics().horizontalAdvance(label) <= label_rect.width():
                painter.drawText(label_rect, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, label)
            if (self.hasFocus() and self.window().testAttribute(QtCore.Qt.WA_KeyboardFocusChange)
                    and index == self.currentIndex()):
                painter.setPen(QtGui.QPen(text_color, 1, QtCore.Qt.DotLine))
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.drawRoundedRect(QtCore.QRectF(rect).adjusted(10, 3, -10, -4), 4, 4)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()


class InitializerTabStrip(QtWidgets.QWidget):
    """Dataset tabs adjacent to the Initializer button in the page bar."""
    selectRequested = QtCore.pyqtSignal(str)
    closeRequested = QtCore.pyqtSignal(str)
    newRequested = QtCore.pyqtSignal()

    revealWidthChanged = QtCore.pyqtSignal()
    revealFinished = QtCore.pyqtSignal()

    def __init__(self, parent=None, *, page_key="initializer"):
        super().__init__(parent)
        self.entries = []
        self.expanded = True
        self.tab_kind = "monitor" if page_key == "monitor" else "dataset"
        self.accent = QtGui.QColor(PAGE_APPEARANCE[page_key][1])
        self._reveal = QtCore.QVariantAnimation(self)
        self._reveal.setDuration(180)
        self._reveal.setEasingCurve(QtCore.QEasingCurve.InOutCubic)
        self._reveal.valueChanged.connect(self._set_reveal_fraction)
        self._reveal.finished.connect(self.revealFinished)
        self._fraction = 1.0
        self._available_width = 0
        self.setObjectName("InitializerTabStrip")
        self.setFixedHeight(30)
        self.setStyleSheet("""
            QWidget#InitializerTabStrip, QTabBar#InitializerDatasetTabs { background: transparent; }
            QTabBar#InitializerDatasetTabs::tab {
                background: transparent; border: 0; margin: 0; padding: 0 9px;
            }
            QToolButton#DatasetTabAction {
                color: palette(window-text); background: transparent;
                border: 0; border-radius: 7px; padding: 0;
            }
            QToolButton#DatasetTabAction:hover, QToolButton#DatasetTabAction:focus {
                background: rgba(%d,%d,%d,44);
            }
            QToolButton#DatasetTabAction::menu-indicator { image: none; }
        """ % (self.accent.red(), self.accent.green(), self.accent.blue()))
        # Clip one stable row while revealing it. Relaying out the tabs at
        # each intermediate width would temporarily switch to the overflow menu.
        self._row = QtWidgets.QWidget(self)
        layout = QtWidgets.QHBoxLayout(self._row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.tabs = DatasetTabBar(page_key)
        self.tabs.setObjectName("InitializerDatasetTabs")
        self.tabs.setAccessibleName("Open Cell Initializer datasets")
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        self.tabs.setElideMode(QtCore.Qt.ElideNone)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.dataset_icon = _group_icon(page_key)
        self.tabs.currentChanged.connect(self._select_tab)
        # Clicking the already selected dataset can return from another page.
        self.tabs.tabBarClicked.connect(self._click_tab)
        layout.addWidget(self.tabs, 1)

        self.add_button = QtWidgets.QToolButton()
        self.add_button.setObjectName("DatasetTabAction")
        self.add_button.setText("+")
        self.add_button.setAccessibleName("New dataset tab")
        self.add_button.setToolTip("Open a new dataset tab")
        self.add_button.setFixedSize(24, 26)
        self.add_button.clicked.connect(self.newRequested)

        self.overflow = QtWidgets.QToolButton()
        self.overflow.setObjectName("DatasetTabAction")
        self.overflow.setAccessibleName(f"Open {self.tab_kind} tabs")
        self.overflow.setToolTip(f"Switch, open or close a {self.tab_kind} tab")
        self.overflow.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.overflow.setMenu(QtWidgets.QMenu(self.overflow))
        self.overflow.menu().setToolTipsVisible(True)
        self.overflow.menu().aboutToShow.connect(self._populate_menu)
        layout.addWidget(self.overflow, 1)
        layout.addWidget(self.add_button)
        self.hide()

    def set_sessions(self, entries, active_id):
        entries = list(entries)
        with QtCore.QSignalBlocker(self.tabs):
            if entries != self.entries:
                previous_keys = [entry[0] for entry in self.entries]
                keys = [entry[0] for entry in entries]
                rebuild = keys != previous_keys
                if rebuild:
                    if set(keys).difference(previous_keys):
                        self.set_expanded(True, animate=False)
                    while self.tabs.count():
                        self.tabs.removeTab(self.tabs.count() - 1)
                for index, (key, name, tooltip) in enumerate(entries):
                    if rebuild:
                        self.tabs.addTab(self.dataset_icon, "")
                        self.tabs.setTabData(index, key)
                        close = QtWidgets.QToolButton(self.tabs)
                        close.setObjectName("DatasetTabAction")
                        close.setText("×")
                        close.setFixedSize(18, 20)
                        close.clicked.connect(lambda _, k=key: self.closeRequested.emit(k))
                        self.tabs.setTabButton(index, QtWidgets.QTabBar.RightSide, close)
                    elif self.entries[index] == entries[index]:
                        continue
                    else:
                        close = self.tabs.tabButton(index, QtWidgets.QTabBar.RightSide)
                    self.tabs.setTabText(index, name.replace("&", "&&"))
                    self.tabs.setTabToolTip(index, tooltip or name)
                    close.setAccessibleName(f"Close {name}")
                    close.setToolTip(f"Close {name}")
                self.entries = entries
            for index, (key, _, _) in enumerate(entries):
                if key == active_id:
                    self.tabs.setCurrentIndex(index)
                    break

    def _select_tab(self, index):
        if index >= 0:
            self.selectRequested.emit(self.tabs.tabData(index))

    def _click_tab(self, index):
        if index == self.tabs.currentIndex():
            self._select_tab(index)

    def _close_tab(self, index):
        if index >= 0:
            self.closeRequested.emit(self.tabs.tabData(index))

    def _populate_menu(self):
        menu = self.overflow.menu()
        menu.clear()
        for i, (key, name, tooltip) in enumerate(self.entries):
            action = menu.addAction(self.dataset_icon, name.replace("&", "&&"))
            action.setToolTip(tooltip or name)
            action.setCheckable(True)
            action.setChecked(i == self.tabs.currentIndex())
            action.triggered.connect(lambda _, k=key: self.selectRequested.emit(k))
        menu.addSeparator()
        menu.addAction(f"New {self.tab_kind} tab", self.newRequested.emit)
        menu.addAction(f"Close current {self.tab_kind} tab", lambda: self._close_tab(self.tabs.currentIndex()))

    def set_expanded(self, expanded, *, animate=True):
        target = float(expanded)
        if self.expanded == expanded and (self._reveal.state() == QtCore.QAbstractAnimation.Running
                                          or self._fraction == target):
            return
        self.expanded = expanded
        self._reveal.stop()
        if animate and self.window().isVisible() and fancy_effects_enabled():
            self._reveal.setStartValue(self._fraction)
            self._reveal.setEndValue(target)
            self._reveal.setDuration(max(1, round(180 * abs(target - self._fraction))))
            self._reveal.start()
        else:
            self._set_reveal_fraction(target)

    def _set_reveal_fraction(self, value):
        self._fraction = float(value)
        self._clip_row()

    def _clip_row(self):
        width = round(self._fraction * self._available_width)
        if width != self.width() or self.isHidden() != (width == 0):
            self.setFixedWidth(width)
            self.setVisible(width > 0)
            self.revealWidthChanged.emit()

    def preferred_width(self):
        if not self.entries or (not self.expanded and self._fraction == 0):
            return 0
        return self.tabs.sizeHint().width() + self.add_button.width() + self._row.layout().spacing()

    def minimum_width(self):
        return 54 if self.preferred_width() else 0

    def set_page_active(self, active):
        if self.tabs.page_active != bool(active):
            self.tabs.page_active = bool(active)
            self.tabs.update()

    def fit_width(self, width):
        self._available_width = width
        self._clip_row()
        if width <= 0:
            return
        self._row.setGeometry(0, 0, width, self.height())
        current = self.tabs.currentIndex()
        available = width - self.add_button.width() - self._row.layout().spacing()
        scroll_width = 2 * self.tabs.style().pixelMetric(QtWidgets.QStyle.PM_TabBarScrollButtonWidth,
                                                        None, self.tabs)
        compact = (current >= 0 and self.tabs.sizeHint().width() > available
                   and self.tabs.minimumTabSizeHint(current).width() + scroll_width > available)
        self.tabs.setVisible(not compact)
        self.add_button.show()
        self.overflow.setVisible(compact)
        if compact and self.tabs.currentIndex() >= 0:
            name = self.entries[self.tabs.currentIndex()][1]
            room = width - self.add_button.width() - self._row.layout().spacing() - 16
            fits = self.overflow.fontMetrics().horizontalAdvance(name) <= room
            self.overflow.setIcon(self.dataset_icon)
            self.overflow.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly if fits else QtCore.Qt.ToolButtonIconOnly)
            self.overflow.setText(name)
            self.overflow.setToolTip(f"{name} — switch {self.tab_kind}")

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.overflow.isVisible():
            painter = QtGui.QPainter(self)
            painter.fillRect(0, self.height()-2, self.overflow.geometry().right()+1, 2, self.accent)


class GlassNavButton(QtWidgets.QPushButton):
    def __init__(self, text, parent=None, *, page_key='home'):
        super().__init__(text, parent)
        self.page_key = page_key
        self.symbol, color = PAGE_APPEARANCE[page_key]
        self.accent = QtGui.QColor(color)
        self._group_icon = _group_icon(page_key) if page_key == "initializer" else None
        self._compact = False
        self._show_selected_label = True
        self._group_chip = False
        self._group_expanded = False
        self._material = NativeGlassRegion(self, role='navigation')
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAttribute(QtCore.Qt.WA_Hover, True)
        self.setAccessibleName(text)
        self.setToolTip(text)
        self.toggled.connect(self._selection_changed)
        self.pressed.connect(self.update)
        self.released.connect(self.update)
        self.setFixedWidth(self.sizeHint().width())

    def _selection_changed(self, *_):
        self.setFixedWidth(self.sizeHint().width())
        self.updateGeometry()
        self.update()

    def set_compact(self, compact, *, show_selected=True):
        if (self._compact, self._show_selected_label) != (compact, show_selected):
            self._compact = bool(compact)
            self._show_selected_label = bool(show_selected)
            self.setFixedWidth(self.sizeHint().width())
            self.updateGeometry()
            self.update()

    def set_group_chip(self, populated, expanded):
        state = bool(populated), bool(expanded and populated)
        if state == (self._group_chip, self._group_expanded):
            return
        self._group_chip, self._group_expanded = state
        if self._group_chip:
            self._material.hide()
        self.setFixedWidth(self.sizeHint().width())
        self.updateGeometry()
        self.update()

    def _label_font(self):
        font = QtGui.QFont(self.font())
        font.setPixelSize(12 if self._group_chip else 13)
        font.setWeight(QtGui.QFont.Medium if self._group_chip else
                       QtGui.QFont.DemiBold if self.isChecked() else QtGui.QFont.Normal)
        return font

    def _visible_label(self):
        return self.text() if not self._compact or (self.isChecked() and self._show_selected_label) else ''

    def width_for_label(self, label):
        metrics = QtGui.QFontMetrics(self._label_font())
        if self._group_chip:
            # Two outer margins, six pixels of padding on either side of
            # the icon and caption, and a five-pixel gap only for the caption.
            return 32 + (5 + metrics.horizontalAdvance(label) if label else 0)
        if not label:
            return 34
        native_width = measure_native_button_width(self, label, self.symbol)
        return max(42 + metrics.horizontalAdvance(label), int(native_width or 0) + 2)

    def sizeHint(self):
        return QtCore.QSize(self.width_for_label(self._visible_label()), 30)

    def minimumSizeHint(self):
        return self.sizeHint()

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def _paint_icon(self, painter, icon_rect):
        if self._group_icon is not None:
            self._group_icon.paint(painter, icon_rect)
        else:
            painter.save()
            painter.translate(icon_rect.topLeft())
            painter.scale(16/18, 16/18)
            painter.setPen(QtGui.QPen(self.accent, 1.7, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
            painter.setBrush(QtCore.Qt.NoBrush)
            paint_page_icon(painter, self.page_key)
            painter.restore()

    def paintEvent(self, event):
        del event
        bounds = QtCore.QRectF(self.rect()).adjusted(1, 2, -1, -2)
        label = self._visible_label()
        if self._group_chip:
            with QtGui.QPainter(self) as p:
                p.setRenderHint(QtGui.QPainter.Antialiasing)
                if self._group_expanded:
                    p.fillRect(2, self.height()-2, self.width()-2, 2, self.accent)
                chip = QtCore.QRectF(2, (self.height()-22)/2, self.width()-4, 22)
                dark = self.palette().color(QtGui.QPalette.WindowText).lightness() >= 128
                if self.page_key == "monitor":
                    fill = QtGui.QColor("#553427" if dark else "#ffe6d9")
                    text = QtGui.QColor("#ffebdf" if dark else "#552811")
                else:
                    fill = QtGui.QColor("#1f4543" if dark else "#d7f1eb")
                    text = QtGui.QColor("#e3fff8" if dark else "#123f39")
                p.setPen(QtCore.Qt.NoPen)
                p.setBrush(fill.darker(108) if self.isDown() else fill.lighter(106) if self.underMouse() else fill)
                p.drawRoundedRect(chip, 6, 6)
                icon_rect = QtCore.QRect(8, (self.height()-16)//2, 16, 16)
                self._paint_icon(p, icon_rect)
                if label:
                    p.setPen(text)
                    p.setFont(self._label_font())
                    p.drawText(chip.adjusted(27, 0, -6, 0), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, label)
                if self.hasFocus() and self.window().testAttribute(QtCore.Qt.WA_KeyboardFocusChange):
                    p.setBrush(QtCore.Qt.NoBrush)
                    p.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.WindowText), 1, QtCore.Qt.DotLine))
                    p.drawRoundedRect(chip.adjusted(-1, -1, 1, 1), 6, 6)
            return
        if self._material.update(bounds, text=label, symbol=self.symbol,
                                 color=self.accent, active=self.isChecked(),
                                 hovered=self.underMouse() or self.hasFocus(), pressed=self.isDown()):
            return
        # Unsupported/offscreen/Minimal: flat controls, never simulated glass.
        with QtGui.QPainter(self) as painter:
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            if self.isChecked() or self.underMouse():
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(self.palette().color(QtGui.QPalette.AlternateBase))
                painter.drawRoundedRect(bounds, 8, 8)
            icon_rect = QtCore.QRect(9 if label else (self.width()-16)//2, (self.height()-16)//2, 16, 16)
            self._paint_icon(painter, icon_rect)
            if label:
                painter.setFont(self._label_font())
                painter.setPen(self.palette().color(QtGui.QPalette.WindowText))
                painter.drawText(QtCore.QRectF(31, 0, self.width()-40, self.height()), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, label)


def paint_page_icon(p, key):
    """Draw the navigation symbol in its 18 by 18 coordinate system."""
    if key == 'home':
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x,y) for x,y in [(1,8),(9,1),(17,8)]]))
        p.drawRect(QtCore.QRectF(4,8,10,9)); p.drawRect(QtCore.QRectF(8,12,3,5))
    elif key == 'gallery':
        for x in (1,11):
            for y in (1,11): p.drawRoundedRect(QtCore.QRectF(x,y,6,6),1,1)
    elif key == 'initializer':
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(INITIALIZER_ACCENT)
        for x, y in ((6, 4), (12, 4), (3, 9), (9, 9), (15, 9), (6, 14), (12, 14)):
            p.drawEllipse(QtCore.QPointF(x, y), 2.65, 2.65)
    elif key == 'lineage_creator':
        p.drawLine(9,2,9,8); p.drawLine(3,8,15,8)
        p.drawLine(3,8,3,15); p.drawLine(15,8,15,15)
        for x,y in [(9,2),(3,15),(15,15)]: p.drawEllipse(QtCore.QPointF(x,y),2,2)
    elif key == 'diagnostics':
        p.drawEllipse(QtCore.QPointF(7,7),6,6); p.drawLine(12,12,18,18)
    elif key == 'monitor':
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x,y) for x,y in [(0,10),(4,10),(6,3),(9,16),(12,6),(14,10),(18,10)]]))
    else:
        p.drawRoundedRect(QtCore.QRectF(1,2,16,14),2,2)
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(7,6),QtCore.QPointF(12,9),QtCore.QPointF(7,12)]))
