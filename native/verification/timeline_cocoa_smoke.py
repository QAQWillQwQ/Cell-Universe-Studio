"""Exercise real Qt Cocoa hosts and the compiled bridge, without a dataset.

Run with QT_QPA_PLATFORM=cocoa and a bridge path argument. This verifies native
installation and lifetime, not GPU appearance or interaction in a live dataset.
"""
import ctypes
import json
import sys
from pathlib import Path
from unittest.mock import patch

from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.ui import native_glass
from celluniverse_napari_app.ui.sequence_controls import SequenceTimelineSlider, SliceTimelineSlider
from celluniverse_napari_app.editor.synced_review import FrameRangeSlider


def main():
    app = QtWidgets.QApplication([])
    assert app.platformName() == "cocoa", "A real Cocoa window is required"
    bridge = ctypes.CDLL(str(Path(sys.argv[1]).resolve(strict=True)))
    first, second = QtWidgets.QWidget(), QtWidgets.QWidget()
    first.resize(740, 260)
    second.resize(740, 260)
    sliders = [SequenceTimelineSlider(first), SliceTimelineSlider(first),
               FrameRangeSlider(list(range(1, 150)), 2, first),
               FrameRangeSlider(list(range(1, 150)), 4, first)]
    for row, slider in enumerate(sliders):
        slider.setGeometry(20, 15 + row * 58, 700, 48)
        if isinstance(slider, SequenceTimelineSlider):
            slider.setRange(0, 148)
    first.show()
    with patch.object(native_glass, "_load_bridge", return_value=bridge):
        app.processEvents()
        for slider in sliders:
            slider.repaint()
            assert slider._material.track.active and slider._material.handle.active
            assert not slider.testAttribute(QtCore.Qt.WA_NativeWindow)
            handles = (slider._material.track._handle, slider._material.handle._handle)
            slider.blockSignals(True)
            slider.setValue(74)
            slider.blockSignals(False)
            slider.repaint()
            assert handles == (slider._material.track._handle, slider._material.handle._handle)
            state = json.loads(slider._material.handle._last_payload[-1])
            assert state["text"] in {"74", "75", "Frames 75–76", "Frames 75–78"}
            slider.hide()
            app.processEvents()
            assert not slider._material.handle.active
            slider.show()
        app.setProperty("cellGenesisTheme", "light")
        second.show()
        slider = sliders[0]
        slider.setParent(second)
        slider.show()
        app.processEvents()
        slider.repaint()
        assert slider._material.handle.active
        assert not json.loads(slider._material.handle._last_payload[-1])["dark"]
        for slider in sliders:
            slider._material.track.close()
            slider._material.handle.close()
        for window in (first, second):
            window.close()
            window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        app.processEvents()
    print(json.dumps({"status": "passed", "platform": "cocoa", "timeline_types": 4,
                      "real_bridge": True, "native_material": "NSGlassEffectView",
                      "gpu_appearance_tested": False}))


if __name__ == "__main__":
    main()
