"""A single purple action with a separate, keyboard accessible menu target."""
from __future__ import annotations

from PyQt5 import QtCore, QtWidgets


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
    menu.setToolTip("Detection mode, saved demo and configuration")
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
