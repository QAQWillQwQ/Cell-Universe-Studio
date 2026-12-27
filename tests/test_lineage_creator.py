"""Focused integration checks; real TIFF and napari models, without a GPU canvas."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
import tifffile
from PyQt5 import QtCore, QtTest, QtWidgets
from celluniverse_napari_app.tracking.lineage_creator import LineageCreatorPage, LineageWorkspaceEditor
from napari.components import ViewerModel
from celluniverse_napari_app.tracking.auto_lineage import propose_lineage
from celluniverse_napari_app.tracking.auto_lineage_io import load_selection
from celluniverse_napari_app.annotations.csv_save_confirmation import CsvSaveConfirmation
from test_synced_workspace_parity import ModelViewer


def model_adjuster(editor):
    # The production method embeds a real napari Viewer. Model tests verify the
    # same volume/ellipsoid layers without asking offscreen Qt for OpenGL.
    if editor.napari_viewer is None:
        editor.napari_viewer = ViewerModel(ndisplay=3)
    editor.sync_napari()


def make_test_page(root):
    page = LineageCreatorPage(settings=QtCore.QSettings(str(root / "settings.ini"), QtCore.QSettings.IniFormat))
    page._recovery_offered = True
    return page


def move_center(editor, distance=1.25):
    editor._select_existing_cell(0)
    editor.sync_napari()
    layer = editor.napari_viewer.layers["selected 3D center and XYZ handles"]
    data = np.asarray(layer.data).copy()
    data[0, 2] += distance
    editor._syncing_napari = True
    layer.data = data
    editor._syncing_napari = False
    editor._sync_live_control_drag(0, finalize=True)


def crash_worker(root):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with patch.object(LineageWorkspaceEditor, "open_napari_adjuster", model_adjuster), \
            patch("napari.Viewer", ModelViewer):
        page = make_test_page(Path(root))
        page.restore_session()
        move_center(page.editor)
        assert page.editor._initializer_recovery_path().is_file()
        # No Qt event processing, aboutToQuit signal, close handler or Python
        # finally block is allowed to save anything after this point.
        os._exit(37)


class LineageCreatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("CELL_GENESIS_TEST_ROOT"))
        self.root = Path(self.temp.name).resolve()
        self.env = patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(self.root / "recovery")})
        self.env.start()
        self.models = patch.object(LineageWorkspaceEditor, "open_napari_adjuster", model_adjuster)
        self.models.start()
        # EditorReviewPane constructs napari.Viewer directly. The reduced
        # ReviewPane factory is unused here and would leave a real GL canvas.
        self.review_models = patch("napari.Viewer", ModelViewer)
        self.review_models.start()
        self.page = make_test_page(self.root)
        self.files = [self.root / f"t{i:03d}.tif" for i in (1, 2, 3)]
        for i, path in enumerate(self.files, 1):
            tifffile.imwrite(path, np.full((8, 24, 24), i, dtype=np.uint16), photometric="minisblack")
        self.seed = self.csv("seed.csv", [1])
        self.later = self.csv("later.csv", [2, 3])

    def tearDown(self):
        page = self.page
        if page.flow is not None:
            page.flow.close()
        editor = page.editor
        if getattr(editor, "_save_confirmation_dialog", None) is not None:
            editor._save_confirmation_dialog.reject()
        inventory = getattr(editor, "_gt_inventory", None)
        if inventory:
            inventory.timer.stop()
            inventory.watcher.blockSignals(True)
        QtCore.QThreadPool.globalInstance().waitForDone(10000)
        editor._sequence_thread_pool.waitForDone(10000)
        editor._sequence_preview_thread_pool.waitForDone(10000)
        editor._recovery_autosave_timer.stop()
        editor._close_approved = True
        page.close()
        editor.close()
        self.app.processEvents()
        page.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.models.stop()
        self.review_models.stop()
        self.env.stop()
        self.temp.cleanup()

    def csv(self, name, frames):
        target = self.root / name
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("file", "name", "x", "y", "z", "aRadius", "bRadius", "cRadius",
                "nodeId", "parentId", "lineageRoot", "lineageColor", "manualLineageLinked"))
            writer.writeheader()
            for frame in frames:
                for index, (x, color) in enumerate(((6., "#ff4020"), (15., "#20b8ff"))):
                    node = f"founder{index}" if frame == 1 else f"det{index}"
                    writer.writerow(dict(file=f"t{frame:03d}.tif", name=node, x=x+.1*frame, y=7+index*5, z=4,
                        aRadius=3, bRadius=2, cRadius=2, nodeId=node, parentId="", lineageRoot=node,
                        lineageColor=color if frame == 1 else "", manualLineageLinked=int(frame == 1)))
        return target

    def generate(self):
        editor = self.page.editor
        self.assertTrue(editor.load_tiff_paths(self.files, source_path=self.root))
        self.page._make_flow()
        prepared = load_selection([self.seed, self.later], self.files, editor.z_display_scale(), editor._layer_scale(), "test")
        proposal = propose_lineage(prepared.cells_by_frame, 1)
        self.page.flow.prepared = prepared
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            self.page.flow._candidate_ready(proposal)
            warning.assert_not_called()
        review = editor._synced_review_window
        deadline = time.monotonic() + 8
        while any(pane.centers is None for pane in review.panes) and time.monotonic() < deadline:
            QtTest.QTest.qWait(20)
        self.assertTrue(all(pane.centers is not None for pane in review.panes), review.status.text())
        return proposal

    def test_generate_opens_editable_real_tiff_overlay_without_export_dialog(self):
        before = {p: p.read_bytes() for p in (self.seed, self.later)}
        self.generate()
        self.assertEqual(self.page.stack.currentIndex(), 1)
        self.assertTrue(self.page._baseline.is_file())
        self.assertTrue(self.page._manifest.is_file())
        self.assertTrue(self.page.editor._editing_annotations())
        self.assertEqual(self.page.editor._interaction_mode, "edit")
        self.assertEqual(self.page.pairs.count(), 2)
        review = self.page.editor._synced_review_window
        self.assertIsNotNone(review)
        self.assertEqual([pane.frame_index for pane in review.panes], [0, 1])
        self.assertTrue(review.move_mode.isChecked())
        for pane in review.panes:
            self.assertIsNotNone(pane.image)
            self.assertIsNotNone(pane.centers)
            self.assertEqual(pane.viewer.dims.ndisplay, 3)
        viewer = self.page.editor.napari_viewer
        self.assertEqual(viewer.dims.ndisplay, 3)
        self.assertTrue(any(getattr(layer, "data", None) is not None and layer.__class__.__name__ == "Image" for layer in viewer.layers))
        colors = [self.page.editor._rgba_for_cell(cell, alpha=1) for cell in self.page.editor.cells]
        self.assertNotEqual(colors[0], colors[1])
        for source, content in before.items():
            self.assertEqual(source.read_bytes(), content)

    def test_drag_is_checkpointed_immediately_and_csv_save_keeps_changes(self):
        self.generate()
        editor = self.page.editor
        before = editor.cells[0].x
        baseline = self.page._baseline.read_bytes()
        move_center(editor)
        self.assertAlmostEqual(editor.cells[0].x, before+1.25, places=5)
        draft = json.loads(editor._initializer_recovery_path().read_text())
        self.assertAlmostEqual(draft["cells"][0]["x"], before+1.25, places=5)
        self.assertFalse(editor._recovery_autosave_timer.isActive())
        self.assertEqual(self.page._baseline.read_bytes(), baseline)
        sheet = CsvSaveConfirmation(editor)
        self.assertTrue(sheet.read_only)
        self.assertFalse(sheet.mode.model().item(1).isEnabled())
        sheet.folder_edit.setText(str(self.root))
        sheet.filename_edit.setText("corrected lineage.csv")
        with patch.object(QtWidgets.QMessageBox, "information"):
            sheet.save_button.click()
        self.assertTrue((self.root / "corrected lineage.csv").is_file())
        self.assertEqual(self.page._baseline.read_bytes(), baseline)
        self.assertFalse(editor._has_unsaved_initializer_changes())
        sheet.deleteLater()

    def test_abrupt_process_exit_restores_drag_edit_and_session(self):
        self.generate()
        before = self.page.editor.cells[0].x
        self.page.editor._close_approved = True
        self.page.editor.close()
        self.app.processEvents()
        self.page.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        result = subprocess.run([sys.executable, "-B", "-c",
            "from test_lineage_creator import crash_worker; import sys; crash_worker(sys.argv[1])", str(self.root)],
            env=dict(os.environ), capture_output=True, text=True, timeout=30)
        self.page = make_test_page(self.root)
        self.assertEqual(result.returncode, 37, result.stdout + result.stderr)
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            self.page.restore_session()
            warning.assert_not_called()
        self.assertAlmostEqual(self.page.editor.cells[0].x, before+1.25, places=5)
        self.assertTrue(self.page.editor._has_unsaved_initializer_changes())
        self.assertEqual(self.page.stack.currentIndex(), 1)
        self.assertEqual(self.page.pairs.count(), 2)
        self.assertEqual(len(self.page.editor._sequence_editable_cells_by_index), 3)
        self.assertTrue(self.page.flow.prepared_for_review_only)
        self.assertFalse(self.page.flow.generate_button.isEnabled())

    def test_failed_recovery_write_is_visible_retried_and_blocks_close(self):
        self.generate()
        editor = self.page.editor
        editor.cells[0].x += .5
        fake = unittest.mock.MagicMock()
        fake.open.return_value = False
        fake.errorString.return_value = "disk full"
        with patch("celluniverse_napari_app.editor.initial_state_tool.QtCore.QSaveFile", return_value=fake):
            editor._mark_initializer_dirty()
            self.assertTrue(editor._initializer_dirty_pending)
            self.assertTrue(editor._recovery_autosave_timer.isActive())
            self.assertIn("failed", self.page.recovery_label.text().lower())
            with patch.object(QtWidgets.QMessageBox, "warning"):
                self.assertFalse(editor.prepare_for_application_close())
        editor._recovery_autosave_timer.stop()
        self.assertTrue(editor._flush_initializer_recovery_draft(force=True))
        self.assertFalse(editor._recovery_write_error_fingerprint)

    def test_workspace_identity_and_modes_are_isolated(self):
        self.assertEqual(self.page.editor._workspace_id, "main_lineage_creator")
        self.generate()
        cells = self.page.editor.cells
        self.page.show_mode(0)
        self.page.show_mode(1)
        self.assertIs(self.page.editor.cells, cells)
        self.assertTrue(self.page.flow.embedded)

    def test_direct_drag_in_second_sync_pane_is_saved_and_undoable(self):
        from types import SimpleNamespace
        self.generate()
        editor = self.page.editor
        review = editor._synced_review_window
        pane = review.panes[1]
        cell = editor._sequence_editable_cells_by_index[1][0]
        before = cell.x
        origin = np.asarray(pane.centers.data_to_world(pane.centers.data[0]), dtype=float)
        event = SimpleNamespace(button=1, pos=(10, 10), position=origin.copy(),
            view_direction=(1., 0., 0.), dims_displayed=(0, 1, 2), modifiers=(), type="mouse_press")
        with patch.object(pane.centers, "_get_value_", return_value=0):
            drag = pane._shift_click(pane.viewer, event)
            next(drag)
            event.type = "mouse_move"
            event.pos = (20, 10)
            event.position = origin + np.array((0, 0, editor._layer_scale()[2] * 2))
            next(drag)
            event.type = "mouse_release"
            with self.assertRaises(StopIteration):
                next(drag)
        self.assertAlmostEqual(cell.x, before+2, places=5)
        self.assertTrue(pane.viewer.camera.mouse_pan)
        self.assertTrue(pane.viewer.camera.mouse_zoom)
        draft = json.loads(editor._initializer_recovery_path().read_text())
        self.assertAlmostEqual(draft["sequence_cells_by_index"]["1"][0]["x"], before+2, places=5)
        editor.undo_synced_review_link()
        self.assertAlmostEqual(editor._sequence_editable_cells_by_index[1][0].x, before, places=5)

    def test_link_edit_from_sync_views_is_checkpointed(self):
        self.generate()
        editor = self.page.editor
        editor.synced_review_detach(1, 0)
        self.assertTrue(editor._initializer_recovery_path().is_file())
        review = editor._synced_review_window
        review.select_cell(0, 0)
        review.select_cell(1, 0)
        review.link_selected()
        parent = editor._sequence_editable_cells_by_index[0][0]
        child = editor._sequence_editable_cells_by_index[1][0]
        self.assertEqual(parent.source_node_id, child.source_node_id)
        self.assertTrue(editor._has_unsaved_initializer_changes())
