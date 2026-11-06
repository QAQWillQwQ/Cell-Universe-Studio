"""Verify real Cocoa transport and annotation regions, without user data."""
import ctypes
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

from PyQt5 import QtCore, QtTest, QtWidgets
from celluniverse_napari_app.ui import native_glass
from celluniverse_napari_app.ui.annotation_available import PreviousAnnotationButton
from celluniverse_napari_app.ui.sequence_controls import SequencePlayButton, SequenceStepButton


def main():
    start = time.perf_counter()
    app = QtWidgets.QApplication([])
    assert app.platformName() == "cocoa"
    if not app.screens():
        raise RuntimeError("Cocoa verification requires an available GUI screen")
    bridge = ctypes.CDLL(str(Path(sys.argv[1]).resolve(strict=True)))
    window = QtWidgets.QWidget()
    window.setWindowTitle("Studio native annotation control verification")
    window.resize(700, 180)
    layout = QtWidgets.QHBoxLayout(window)
    controls = [SequenceStepButton(-1), SequencePlayButton(), SequenceStepButton(1),
                PreviousAnnotationButton()]
    for control in controls:
        layout.addWidget(control)
    window.show()
    with patch.object(native_glass, "_load_bridge", return_value=bridge):
        app.processEvents()
        for control in controls:
            control.repaint()
            assert control._material.active
            assert not control.testAttribute(QtCore.Qt.WA_NativeWindow)
            clicks = QtTest.QSignalSpy(control.clicked)
            QtTest.QTest.mouseClick(control, QtCore.Qt.LeftButton)
            assert len(clicks) == 1
            control.hide()
            app.processEvents()
            assert not control._material.active
            control.show()
        play = controls[1]
        handle = play._material._handle
        play.set_playback_state("pause")
        play.repaint()
        assert play._material._handle == handle
        assert json.loads(play._material._last_payload[-1])["symbol"] == "pause.fill"
        app.setProperty("cellGenesisTheme", "light")
        annotation = controls[-1]
        annotation.repaint()
        assert not json.loads(annotation._material._last_payload[-1])["dark"]
        for control in controls:
            control._material.close()
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        app.processEvents()
    print(json.dumps({"status": "passed", "platform": "cocoa", "controls": 4,
                      "material": "NSGlassEffectView", "test_seconds": time.perf_counter()-start,
                      "gpu_appearance_tested": False}))


if __name__ == "__main__":
    main()
