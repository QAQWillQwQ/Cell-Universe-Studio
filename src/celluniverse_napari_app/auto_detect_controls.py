"""A single purple action with a separate, keyboard accessible menu target."""
from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets


def make_open_algorithm_demo_button(callback):
    button = QtWidgets.QPushButton("Open saved algorithm demo")
    button.setObjectName("OpenAlgorithmDemoButton")
    button.setMinimumHeight(38)
    button.setCursor(QtCore.Qt.PointingHandCursor)
    button.setToolTip("Replay a saved algorithm run without running detection again")
    # Draw at double resolution so the film and play icon stays sharp on Retina.
    pixmap = QtGui.QPixmap(48, 48)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setPen(QtGui.QPen(QtGui.QColor('#e5fcff'), 1.5))
    painter.drawRoundedRect(QtCore.QRectF(2, 4, 20, 16), 3, 3)
    painter.setBrush(QtGui.QColor('#e5fcff'))
    painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(10, 8), QtCore.QPointF(16, 12), QtCore.QPointF(10, 16)]))
    painter.end()
    button.setIcon(QtGui.QIcon(pixmap))
    button.setIconSize(QtCore.QSize(24, 24))
    button.setStyleSheet('''
        QPushButton#OpenAlgorithmDemoButton {
            color: #f0fdff; border: 1px solid #41bcd4; border-radius: 8px;
            background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #126b85,stop:1 #10485f);
            padding: 5px 14px; font-weight: 600;
        }
        QPushButton#OpenAlgorithmDemoButton:hover { background: #177a94; }
        QPushButton#OpenAlgorithmDemoButton:pressed { background: #103d53; }
        QPushButton#OpenAlgorithmDemoButton:focus { border: 2px solid #adf3ff; }
    ''')
    button.clicked.connect(callback)
    return button


def make_auto_detect_split(action: QtWidgets.QPushButton,
                           menu: QtWidgets.QToolButton) -> QtWidgets.QFrame:
    frame = QtWidgets.QFrame()
    frame.setObjectName("AutoDetectSplit")
    frame.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
    layout = QtWidgets.QHBoxLayout(frame)
    layout.setContentsMargins(1, 1, 1, 1)
    layout.setSpacing(0)
    action.setMinimumHeight(42)
    action.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
    menu.setObjectName("AutoDetectConfigMenu")
    menu.setText("")
    menu.setArrowType(QtCore.Qt.DownArrow)
    menu.setPopupMode(QtWidgets.QToolButton.InstantPopup)
    menu.setFixedSize(40, 42)
    menu.setAccessibleName("Auto detection modes and configuration")
    menu.setToolTip("Detection mode and configuration")
    menu.setFocusPolicy(QtCore.Qt.StrongFocus)
    layout.addWidget(action, 1)
    layout.addWidget(menu)
    # This local stylesheet also applies inside the floating controls panel,
    # whose generic button rules otherwise turn the menu into a black square.
    frame.setStyleSheet("""
        QFrame#AutoDetectSplit {
            background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
                stop:0 #823fe5, stop:1 #6026bf);
            border: 1px solid #aa76ec; border-radius: 9px;
        }
        QFrame#AutoDetectSplit QPushButton#AutoDetectButton,
        QFrame#AutoDetectSplit QToolButton#AutoDetectConfigMenu {
            background: transparent; color: #ffffff;
            border: 0; margin: 0; min-height: 0; min-width: 0;
            padding: 5px 9px; border-radius: 0;
        }
        QFrame#AutoDetectSplit QPushButton#AutoDetectButton {
            border-top-left-radius: 8px; border-bottom-left-radius: 8px;
        }
        QFrame#AutoDetectSplit QToolButton#AutoDetectConfigMenu {
            border-left: 1px solid rgba(239,221,255,70);
            border-top-right-radius: 8px; border-bottom-right-radius: 8px;
        }
        QFrame#AutoDetectSplit QPushButton:hover,
        QFrame#AutoDetectSplit QToolButton:hover { background: rgba(255,255,255,22); }
        QFrame#AutoDetectSplit QPushButton:pressed,
        QFrame#AutoDetectSplit QToolButton:pressed { background: rgba(30,5,60,55); }
        QFrame#AutoDetectSplit QPushButton:disabled,
        QFrame#AutoDetectSplit QToolButton:disabled { color: #b8a6d0; }
        QFrame#AutoDetectSplit QToolButton::menu-indicator { image: none; }
    """)
    return frame
