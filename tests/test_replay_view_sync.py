import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
from types import SimpleNamespace
from qtpy import QtCore, QtGui, QtWidgets
from vispy.util.event import EmitterGroup
from celluniverse_napari_app.replay.replay_view_sync import ReplayViewSync


class ViewSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.events = EmitterGroup(zoom=None, center=None, angles=None,
                                   perspective=None, orientation=None)
        self.calls = []
        self.native = QtWidgets.QWidget()
        self.visuals = {}
        self.coordinates = [(10, 20, 30)]
        for name in ("volume", "rings", "centers"):
            self.visuals[name] = SimpleNamespace(
                _on_matrix_change=lambda n=name: self.calls.append(n),
                node=SimpleNamespace(update=lambda: None))
        def projection():
            self.calls.append("projection")
            self.events.zoom()  # Camera feedback must not start an idle loop.
        self.canvas = SimpleNamespace(
            native=self.native, view=SimpleNamespace(camera=SimpleNamespace(view_changed=projection)),
            layer_to_visual=self.visuals,
            _scene_canvas=SimpleNamespace(update=lambda: self.calls.append("draw")))
        self.sync = ReplayViewSync(SimpleNamespace(camera=SimpleNamespace(events=self.events)),
                                   SimpleNamespace(canvas=self.canvas))

    def tearDown(self):
        self.sync.close()
        self.native.close()

    def flush(self):
        for _ in range(4):
            self.app.processEvents()

    def test_zoom_burst_settles_every_visual_once_without_replacing_them(self):
        identities = {k: id(v) for k, v in self.visuals.items()}
        for _ in range(30):
            self.events.zoom()
        self.assertEqual(self.calls, [])
        self.flush()
        self.assertEqual(self.calls, ["projection", "volume", "rings", "centers", "draw"])
        self.assertEqual(identities, {k: id(v) for k, v in self.visuals.items()})
        self.assertFalse(self.sync._timer.isActive())

    def test_resize_settles_after_native_event_without_waiting_for_click(self):
        QtWidgets.QApplication.sendEvent(self.native, QtGui.QResizeEvent(
            QtCore.QSize(420, 300), QtCore.QSize(840, 600)))
        self.assertEqual(self.calls, [])
        self.flush()
        self.assertEqual(self.calls[-1], "draw")
        self.assertIn("rings", self.calls)

    def test_close_cancels_pending_refresh_and_disconnects_camera(self):
        self.events.center()
        self.sync.close()
        self.events.zoom()
        self.flush()
        self.assertEqual(self.calls, [])
        self.sync.close()


if __name__ == "__main__":
    unittest.main()
