"""Render production switches at native size and enlarged for design review."""
import os
from pathlib import Path
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.ui.holographic_toggle import HolographicToggle
from celluniverse_napari_app.ui.theme import apply_theme


def main():
    output = Path(sys.argv[1])
    theme = sys.argv[2] if len(sys.argv) > 2 else 'dark'
    app = QtWidgets.QApplication([])
    apply_theme(app, theme)
    host = QtWidgets.QWidget()
    host.setObjectName('SwitchPreview')
    host.setStyleSheet('QWidget#SwitchPreview { background: ' + ('#171c24' if theme == 'dark' else '#e8e8e8') + '; }')
    grid = QtWidgets.QGridLayout(host)
    grid.setContentsMargins(28, 24, 28, 24)
    grid.setSpacing(22)
    grid.addWidget(QtWidgets.QLabel('OFF'), 0, 1)
    grid.addWidget(QtWidgets.QLabel('ON'), 0, 2)
    for row, (label, size, enabled) in enumerate((
            ('Display controls', (78, 32), True),
            ('Enlarged detail', (150, 60), True),
            ('Disabled', (78, 32), False)), 1):
        grid.addWidget(QtWidgets.QLabel(label), row, 0)
        for column, checked in enumerate((False, True), 1):
            toggle = HolographicToggle(checked)
            toggle.setFixedSize(*size)
            toggle.setMotionEnabled(False)
            toggle.setEnabled(enabled)
            toggle.setFocusPolicy(QtCore.Qt.NoFocus)
            grid.addWidget(toggle, row, column, QtCore.Qt.AlignCenter)
    host.show()
    app.processEvents()
    pixmap = QtGui.QPixmap(host.width() * 2, host.height() * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(QtCore.Qt.transparent)
    host.render(pixmap)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not pixmap.save(str(output)):
        raise RuntimeError('Could not save switch preview')
    host.close()
    print(output)


if __name__ == '__main__':
    main()
