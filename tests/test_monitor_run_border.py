import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.diagnostics.run_border import RunBorder


def test_monitor_animates_only_in_the_foreground(monkeypatch):
    monkeypatch.delenv("CELL_GENESIS_REDUCE_MOTION", raising=False)
    monkeypatch.setattr("celluniverse_napari_app.diagnostics.run_border.fancy_effects_enabled", lambda: True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monitor = QtWidgets.QWidget()
    border = RunBorder(monitor)
    review = QtWidgets.QDialog(monitor)
    try:
        monitor.show()
        monitor.activateWindow()
        border.set_running(True)
        app.processEvents()
        assert border._timer.isActive()

        review.show()
        review.activateWindow()
        app.processEvents()
        assert border.isVisible() and not border._timer.isActive()

        monitor.activateWindow()
        app.processEvents()
        assert border._timer.isActive()
        border.set_running(False)
        assert not border._timer.isActive()
    finally:
        review.close()
        monitor.close()


def test_running_rim_draws_only_strips_and_stops_outside_viewport(monkeypatch):
    monkeypatch.delenv("CELL_GENESIS_REDUCE_MOTION", raising=False)
    monkeypatch.setattr("celluniverse_napari_app.diagnostics.run_border.fancy_effects_enabled", lambda: True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    scroll = QtWidgets.QScrollArea()
    scroll.resize(460, 260)
    workspace = QtWidgets.QWidget()
    workspace.resize(400, 800)
    scroll.setWidget(workspace)
    panel = QtWidgets.QWidget(workspace)
    panel.resize(400, 210)
    border = RunBorder(panel)
    try:
        scroll.show()
        scroll.activateWindow()
        border.set_running(True)
        app.processEvents()
        assert border._timer.isActive()
        assert not border._rim.contains(panel.rect().center())

        def render():
            image = QtGui.QImage(panel.size(), QtGui.QImage.Format_ARGB32_Premultiplied)
            image.fill(QtCore.Qt.transparent)
            border.render(image, flags=QtWidgets.QWidget.DrawChildren)
            assert image.pixelColor(panel.rect().center()).alpha() == 0
            assert image.pixelColor(panel.width() // 2, 3).alpha() > 0
            return image

        first = render()
        border._phase = 512
        assert first != render()

        scroll.verticalScrollBar().setValue(500)
        app.processEvents()
        border._advance()
        assert not border._timer.isActive()
        scroll.verticalScrollBar().setValue(0)
        app.processEvents()
        assert border._timer.isActive()
        border.set_running(False)
        assert not border.isVisible() and not border._timer.isActive()
    finally:
        scroll.close()
