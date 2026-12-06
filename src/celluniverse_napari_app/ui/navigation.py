"""Page navigation: AppKit material and symbols, ordinary Qt input."""
from PyQt5 import QtCore, QtGui, QtWidgets

from .native_glass import NativeGlassRegion


PAGE_APPEARANCE = {
    'home': ('house.fill', '#ffbd60'),
    'gallery': ('square.grid.2x2.fill', '#5aa7ff'),
    'initializer': ('circle.hexagongrid.fill', '#38d6be'),
    'lineage_creator': ('arrow.triangle.branch', '#b08aff'),
    'monitor': ('waveform.path.ecg', '#ff9864'),
    'diagnostics': ('magnifyingglass.circle.fill', '#42c9ea'),
    'video': ('film.fill', '#ff6579'),
}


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
    def minimumTabSizeHint(self, index):
        # Scroll complete dataset names instead of reducing every tab to 'P…'.
        return self.tabSizeHint(index)


class InitializerTabStrip(QtWidgets.QWidget):
    """Dataset tabs adjacent to the Initializer button in the page bar."""
    selectRequested = QtCore.pyqtSignal(str)
    closeRequested = QtCore.pyqtSignal(str)
    newRequested = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.entries = []
        self.expanded = True
        self.setObjectName("InitializerTabStrip")
        self.setFixedHeight(30)
        self.setStyleSheet("""
            QWidget#InitializerTabStrip, QTabBar#InitializerDatasetTabs { background: transparent; }
            QTabBar#InitializerDatasetTabs::tab {
                background: transparent; color: palette(window-text); border: 0;
                border-bottom: 2px solid rgba(56,214,190,125); border-radius: 0;
                padding: 3px 6px; min-width: 28px; max-width: 150px; margin: 0 1px;
            }
            QTabBar#InitializerDatasetTabs::tab:selected {
                background: rgba(56,214,190,48); border-bottom: 2px solid #38bba7;
            }
            QTabBar#InitializerDatasetTabs::tab:hover { background: rgba(56,214,190,35); }
            QToolButton#DatasetTabAction {
                color: palette(window-text); background: transparent;
                border: 0; border-radius: 5px; padding: 1px 3px;
            }
            QToolButton#DatasetTabAction:hover, QToolButton#DatasetTabAction:focus {
                background: rgba(56,214,190,48);
            }
            QToolButton#DatasetTabAction::menu-indicator { image: none; }
        """)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.tabs = DatasetTabBar()
        self.tabs.setObjectName("InitializerDatasetTabs")
        self.tabs.setAccessibleName("Open Cell Initializer datasets")
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        self.tabs.setElideMode(QtCore.Qt.ElideRight)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setFocusPolicy(QtCore.Qt.StrongFocus)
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
        layout.addWidget(self.add_button)

        self.overflow = QtWidgets.QToolButton()
        self.overflow.setObjectName("DatasetTabAction")
        self.overflow.setAccessibleName("Open Cell Initializer datasets")
        self.overflow.setToolTip("Switch, open or close a dataset tab")
        self.overflow.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.overflow.setMenu(QtWidgets.QMenu(self.overflow))
        self.overflow.menu().setToolTipsVisible(True)
        self.overflow.menu().aboutToShow.connect(self._populate_menu)
        layout.addWidget(self.overflow, 1)
        self.hide()

    def set_sessions(self, entries, active_id):
        entries = list(entries)
        with QtCore.QSignalBlocker(self.tabs):
            if entries != self.entries:
                previous = {key for key, _, _ in self.entries}
                if any(key not in previous for key, _, _ in entries):
                    self.expanded = True
                self.entries = entries
                while self.tabs.count():
                    self.tabs.removeTab(self.tabs.count() - 1)
                for key, name, tooltip in entries:
                    index = self.tabs.addTab(name.replace("&", "&&"))
                    self.tabs.setTabData(index, key)
                    self.tabs.setTabToolTip(index, tooltip or name)
                    close = QtWidgets.QToolButton(self.tabs)
                    close.setObjectName("DatasetTabAction")
                    close.setText("×")
                    close.setAccessibleName(f"Close {name}")
                    close.setToolTip(f"Close {name}")
                    close.setFixedSize(18, 20)
                    close.clicked.connect(lambda _, k=key: self.closeRequested.emit(k))
                    self.tabs.setTabButton(index, QtWidgets.QTabBar.RightSide, close)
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
            action = menu.addAction(name.replace("&", "&&"))
            action.setToolTip(tooltip or name)
            action.setCheckable(True)
            action.setChecked(i == self.tabs.currentIndex())
            action.triggered.connect(lambda _, k=key: self.selectRequested.emit(k))
        menu.addSeparator()
        menu.addAction("New dataset tab", self.newRequested.emit)
        menu.addAction("Close current dataset tab", lambda: self._close_tab(self.tabs.currentIndex()))

    def preferred_width(self):
        if not self.entries or not self.expanded:
            return 0
        return min(600, self.tabs.sizeHint().width() + self.add_button.width() + 2)

    def fit_width(self, width):
        self.setVisible(bool(width))
        if width <= 0:
            return
        self.setFixedWidth(width)
        compact = width < 122
        self.tabs.setVisible(not compact)
        self.add_button.setVisible(not compact)
        self.overflow.setVisible(compact)
        if compact and self.tabs.currentIndex() >= 0:
            name = self.entries[self.tabs.currentIndex()][1]
            text = self.overflow.fontMetrics().elidedText(name, QtCore.Qt.ElideRight, max(0, width - 26))
            self.overflow.setText(f"{text if width >= 75 else len(self.entries)} ▾")


class GlassNavButton(QtWidgets.QPushButton):
    def __init__(self, text, parent=None, *, page_key='home'):
        super().__init__(text, parent)
        self.page_key = page_key
        self.symbol, color = PAGE_APPEARANCE[page_key]
        self.accent = QtGui.QColor(color)
        self._compact = False
        self._show_selected_label = True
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

    def _label_font(self):
        font = QtGui.QFont(self.font())
        font.setPixelSize(13)
        font.setWeight(QtGui.QFont.DemiBold if self.isChecked() else QtGui.QFont.Normal)
        return font

    def _visible_label(self):
        return self.text() if not self._compact or (self.isChecked() and self._show_selected_label) else ''

    def width_for_label(self, label):
        # AppKit uses point sized SF text, not Qt's pixel sized font metrics.
        # Reserve a conservative native text budget, including NSTextField's
        # cell insets, instead of clipping the native label to Qt's estimate.
        width = QtGui.QFontMetrics(self._label_font()).horizontalAdvance(label)
        return int(width * 1.35) + (64 if label else 38)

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

    def paintEvent(self, event):
        del event
        bounds = QtCore.QRectF(self.rect()).adjusted(1, 2, -1, -2)
        label = self._visible_label()
        if self._material.update(bounds, text=label, symbol=self.symbol,
                                 color=self.accent, active=self.isChecked(),
                                 hovered=self.underMouse() or self.hasFocus(), pressed=self.isDown()):
            return
        # Unsupported/offscreen/Minimal: flat controls, never simulated glass.
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        if self.isChecked() or self.underMouse():
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(self.palette().color(QtGui.QPalette.AlternateBase))
            painter.drawRoundedRect(bounds, 8, 8)
        painter.save()
        painter.translate(10 if label else (self.width()-18)/2, (self.height()-18)/2)
        painter.setPen(QtGui.QPen(self.accent, 1.7, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
        painter.setBrush(QtCore.Qt.NoBrush)
        paint_page_icon(painter, self.page_key)
        painter.restore()
        if label:
            painter.setFont(self._label_font())
            painter.setPen(self.palette().color(QtGui.QPalette.WindowText))
            painter.drawText(QtCore.QRectF(35, 0, self.width()-43, self.height()), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, label)


def paint_page_icon(p, key):
    """Draw the navigation symbol in its 18 by 18 coordinate system."""
    if key == 'home':
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x,y) for x,y in [(1,8),(9,1),(17,8)]]))
        p.drawRect(QtCore.QRectF(4,8,10,9)); p.drawRect(QtCore.QRectF(8,12,3,5))
    elif key == 'gallery':
        for x in (1,11):
            for y in (1,11): p.drawRoundedRect(QtCore.QRectF(x,y,6,6),1,1)
    elif key == 'initializer':
        for x,y,r in [(6,6,5),(13,12,4)]: p.drawEllipse(QtCore.QPointF(x,y),r,r)
        p.drawPoint(QtCore.QPointF(6,6)); p.drawPoint(QtCore.QPointF(13,12))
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
