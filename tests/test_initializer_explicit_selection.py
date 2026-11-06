"""Opening data and navigating frames must not imply a user cell pick."""
from dataclasses import asdict
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from qtpy import QtCore, QtTest, QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
from napari.components import ViewerModel


class ExplicitSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("CELL_GENESIS_TEST_ROOT"))
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")})
        self.env.start()
        self.editor = InitialStateBuilder(settings=QtCore.QSettings(str(self.root / "settings.ini"), QtCore.QSettings.IniFormat))
        e = self.editor
        e._recovery_prompt_handled = True
        e.volume_paths = [self.root / "t1.tif", self.root / "t2.tif"]
        e.volume = np.zeros((16, 16, 16), dtype=np.uint8)
        e._sequence_shape = e.volume.shape
        e.napari_viewer = ViewerModel(ndisplay=3)
        self.csv = self.root / "cells.csv"
        self.csv.write_text("file,name,x,y,z,aRadius,bRadius,cRadius\nt1.tif,A,4,5,6,3,2,2\nt1.tif,B,8,5,6,3,2,2\nt2.tif,C,8,5,6,3,2,2\n")
        e.load_gallery_result_cells_csv(self.csv)

    def tearDown(self):
        self.editor._close_approved = True
        self.editor.close()
        self.editor.deleteLater()
        self.app.processEvents()
        self.env.stop()
        self.temp.cleanup()

    def assert_unselected(self):
        e = self.editor
        self.assertEqual(e.selected_index, -1)
        self.assertEqual(e.cell_list.currentRow(), -1)
        self.assertIsNone(e.selected_cell)
        controls = e.napari_viewer.layers["selected 3D center and XYZ handles"]
        self.assertFalse(controls.visible)
        self.assertFalse(controls.editable)
        self.assertEqual(len(controls.data), 0)
        self.assertFalse(controls.selected_data)

    def test_first_pick_after_frame_changes_reuses_prepared_edit_layers(self):
        e = self.editor
        names = ("selected 3D center and XYZ handles", "selected ellipsoid rings", "selected XYZ axes")
        slots = {name: e.napari_viewer.layers[name] for name in names}
        from napari._vispy.layers.points import VispyPointsLayer
        from napari._vispy.layers.surface import VispySurfaceLayer
        # Real visual adapters receive empty/populated buffers; only the
        # unavailable hardware capability query is replaced in this test.
        with patch("napari._vispy.layers.base.get_max_texture_sizes", return_value=(16384, 2048)):
            visuals = [VispyPointsLayer(slots[names[0]]),
                       VispySurfaceLayer(slots[names[1]]),
                       VispySurfaceLayer(slots[names[2]])]
        try:
            inserted = []
            e.napari_viewer.layers.events.inserted.connect(lambda event: inserted.append(event.value.name))
            self.assert_unselected()
            for frame in (0, 1, 0):
                e.current_volume_index = frame
                e._load_sequence_editable_cells(frame)
                self.assert_unselected()
                for name, layer in slots.items():
                    self.assertIs(e.napari_viewer.layers[name], layer)
                    self.assertFalse(layer.visible)
                    data = layer.data if name == names[0] else layer.data[0]
                    self.assertEqual(len(data), 0)
                e._select_existing_cell(0)
                controls = slots[names[0]]
                self.assertEqual(len(controls.data), 7)
                np.testing.assert_allclose(controls.data[0], [e.selected_cell.z, e.selected_cell.y, e.selected_cell.x])
                controls.selected_data = {0}
                self.assertTrue(controls.visible)
                self.assertTrue(controls.editable)
                self.assertTrue(all(e.napari_viewer.layers[name] is layer for name, layer in slots.items()))
            self.assertFalse(set(names).intersection(inserted))
            e.clear_cell_selection()
            e._apply_napari_interaction_mode()
            e._raise_interaction_point_layers()
            self.assert_unselected()
        finally:
            for visual in visuals:
                visual.close()

    def test_import_reload_and_playback_frames_never_select_rows(self):
        e = self.editor
        self.assert_unselected()
        e._reload_list(refresh=False)
        self.assert_unselected()
        e._select_existing_cell(1)
        self.assertEqual(e.selected_index, 1)
        e._store_sequence_editable_cells()
        e._sequence_playback_active = True
        for index in (1, 0, 1, 0):
            e.current_volume_index = index
            e._load_sequence_editable_cells(index)
            self.assert_unselected()
        e._sequence_playback_active = False

    def test_escape_and_deselect_button_hide_handles_without_editing_cells(self):
        e = self.editor
        original = [asdict(c) for c in e.cells]
        e.show()
        e.activateWindow()
        self.app.processEvents()
        e._select_existing_cell(0)
        self.assertIn("selected 3D center and XYZ handles", e.napari_viewer.layers)
        QtTest.QTest.keyClick(e, QtCore.Qt.Key_Escape)
        self.assert_unselected()
        e._select_existing_cell(1)
        next(b for b in e.findChildren(QtWidgets.QPushButton) if b.text() == "Deselect").click()
        self.assert_unselected()
        self.assertEqual([asdict(c) for c in e.cells], original)

    def test_recovery_preserves_edits_but_does_not_revive_legacy_selection(self):
        e = self.editor
        e._select_existing_cell(1)
        e.cells[1].x = 9.25
        e._store_sequence_editable_cells()
        payload = e._initializer_recovery_payload()
        with patch.object(QtWidgets.QMessageBox, "warning"):
            e._restore_initializer_recovery(payload)
        self.assert_unselected()
        self.assertEqual(e.cells[1].x, 9.25)
