import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtWidgets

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
