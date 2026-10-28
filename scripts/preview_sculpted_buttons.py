"""Render the real Qt buttons for visual QA, no screen access needed."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from PyQt5 import QtCore, QtGui, QtWidgets, QtTest
from celluniverse_napari_app.ui.sculpted_buttons import SculptedActionButton, SculptedMenuButton
from celluniverse_napari_app.ui.auto_detect_controls import make_auto_detect_split, make_open_algorithm_demo_button
from celluniverse_napari_app.ui.theme import apply_theme


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--theme', choices=('dark', 'light'), default='dark')
    args = parser.parse_args()
    app = QtWidgets.QApplication([])
    apply_theme(app, args.theme)
    host = QtWidgets.QWidget()
    host.setStyleSheet('QWidget#ButtonPreview { background: ' + ('#191329' if args.theme == 'dark' else '#eee9f4') + '; }')
    host.setObjectName('ButtonPreview')
    layout = QtWidgets.QVBoxLayout(host)
    layout.setContentsMargins(22, 20, 22, 20)
    layout.setSpacing(15)
    buttons = []
    for state in ('Idle', 'Hover', 'Pressed', 'Disabled', 'Keyboard focus'):
        layout.addWidget(QtWidgets.QLabel(state))
        row = QtWidgets.QHBoxLayout()
        action = SculptedActionButton('Auto Detect (Cell Lumen + ML)')
        action.setObjectName('AutoDetectButton')
        dropdown = SculptedMenuButton()
        row.addWidget(make_auto_detect_split(action, dropdown), 1)
        clean = SculptedActionButton('Clean Auto Detect', tone='amber', glyph='')
        clean.setObjectName('CleanAutoButton')
        row.addWidget(clean)
        layout.addLayout(row)
        demo = make_open_algorithm_demo_button(lambda: None)
        layout.addWidget(demo)
        buttons.append((state, (action, dropdown, clean, demo)))
    host.resize(680, 820)
    host.show()
    app.processEvents()
    host.clearFocus()
    for state, group in buttons:
        for button in group:
            button.clearFocus()
            button._hovered = state == 'Hover'
            button.setDown(state == 'Pressed')
            button.setEnabled(state != 'Disabled')
            if state == 'Hover':
                button._start_motion('hover')
        if state == 'Keyboard focus':
            group[0].setFocus(QtCore.Qt.TabFocusReason)
    QtTest.QTest.qWait(240)
    pixmap = QtGui.QPixmap(host.width() * 2, host.height() * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(QtCore.Qt.transparent)
    host.render(pixmap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not pixmap.save(str(args.output)):
        raise RuntimeError('Preview could not be saved')
    host.close()
    print(args.output)


if __name__ == '__main__':
    main()
