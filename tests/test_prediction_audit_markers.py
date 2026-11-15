import json
import os
import unittest
from dataclasses import asdict
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")
import numpy as np
import test_synced_lineage_save as fixtures
from celluniverse_napari_app.editor.initial_state_tool import ManualCell, result_cells_from_csv_for_sequence, MANUAL_CENTER_LAYER_NAME
from celluniverse_napari_app.editor.initial_state_tool import _redirect_napari_appdirs_to_tmp
_redirect_napari_appdirs_to_tmp()
from napari.components import ViewerModel
from celluniverse_napari_app.annotations.annotation_metadata import annotation_color, is_abnormal_spheroid
from celluniverse_napari_app.annotations.prediction_audit import (
    audit_reasons, audit_details, style_audit_centers, sync_audit_overlay, OVERLAY_NAME,
)


class AuditMarkerTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)

    def test_csv_import_and_export_preserve_saved_evidence_and_original_biology(self):
        labels = ['Diffuse Chromatin', 'GT audit: wrong lineage link']
        context = 'GT pos3.csv SHA256 abc123; run candidate42; center inside GT ellipsoid'
        path = self.write('review.csv', [self.row(1, cellLabels=json.dumps(labels), description=context,
                                                nodeId='prediction1', parentId='parent1')])
        e = self.editor
        e.load_gallery_result_cells_csv(path)
        cell = e.cells[0]
        before = asdict(cell)
        self.assertFalse(is_abnormal_spheroid(cell))
        self.assertEqual(audit_reasons(cell), ('wrong lineage link',))
        self.assertIn(context, audit_details(cell))
        self.assertIn('does not mean its position or shape is wrong', audit_details(cell))
        target = self.root / 'roundtrip.csv'
        e.export_merged_lineage_csv(target)
        loaded = result_cells_from_csv_for_sequence(target, e.volume_paths, 7)[0][1]
        self.assertEqual(loaded.cell_labels, tuple(labels))
        self.assertEqual(loaded.description, context)
        for field in ('x', 'y', 'z', 'a', 'b', 'c', 'source_node_id', 'source_parent_id'):
            self.assertEqual(getattr(loaded, field), before[field])

    def test_only_exact_confirmed_prediction_labels_mark_centers(self):
        for label in ('Needs review', 'Abnormal Spheroid', 'GT audit: low IoU', 'GT audit: missing GT cell'):
            self.assertFalse(audit_reasons(ManualCell('c', 1, 'mature', 1, 2, 3, cell_labels=(label,))))
        bad = ManualCell('bad', 1, 'mature', 1, 2, 3, cell_labels=('GT audit: center unmatched',),
                         manual_lineage_linked=True, lineage_color_rgb=(0, 1, 1))
        good = ManualCell('good', 1, 'mature', 4, 5, 6)
        original = asdict(bad)
        viewer = ViewerModel(ndisplay=3)
        layer = viewer.add_points([[3, 2, 1], [6, 5, 4], [7, 8, 9]], size=[2, 5, 4.8],
                                  face_color=['cyan', 'green', 'blue'])
        style_audit_centers(layer, [bad, good, None])
        self.assertEqual(list(layer.symbol), ['x', 'disc', 'disc'])
        self.assertEqual(list(layer.size), [8, 5, 4.8])
        self.assertEqual(annotation_color(bad), (0, 1, 1))
        self.assertEqual(asdict(bad), original)
        np.testing.assert_allclose(layer.face_color[0, :3], [1, .05, .12])
        layer.selected_data = {0}
        self.assertEqual(layer.selected_data, {0})
        bad.cell_labels = ()
        style_audit_centers(layer, [bad, good, None])
        self.assertEqual(list(layer.symbol), ['disc'] * 3)
        viewer._layer_slicer.shutdown()

    def test_editor_center_control_handles_and_tooltip(self):
        e = self.editor
        e.load_gallery_result_cells_csv(self.write('review.csv', [self.row(1, cellLabels='["GT audit: wrong lineage link"]',
                                                                        description='GT SHA256 test; run test; criterion test')]))
        viewer = ViewerModel(ndisplay=3)
        e.napari_viewer = viewer
        with patch.object(e, '_selected_shell_visible', return_value=False):
            e._sync_center_point_layer((7, 1, 1))
        layer = viewer.layers[MANUAL_CENTER_LAYER_NAME]
        self.assertEqual(list(layer.symbol), ['x'])
        e.selected_index = 0
        controls = e._replace_points_layer('selected 3D center and XYZ handles', np.zeros((7, 3)),
                                          [(0, 1, 0, 1)] * 7, [5] + [4.8] * 6, (7, 1, 1))
        self.assertEqual(list(controls.symbol), ['x'] + ['disc'] * 6)
        e._style_cell_list_item(0, e.cells[0])
        self.assertIn('GT SHA256 test', e.cell_list.item(0).toolTip())
        self.assertEqual(e._diagnostic_sphere_entries(), [])
        e.napari_viewer = None
        viewer._layer_slicer.shutdown()

    def test_diagnostic_overlay_updates_and_hides_without_inventing_missing_objects(self):
        viewer = ViewerModel(ndisplay=3)
        cell = ManualCell('bad', 1, 'mature', 1, 2, 3, cell_labels=('GT audit: missing lineage link',))
        sync_audit_overlay(viewer, [cell], (4, 1, 1), visible=True)
        layer = viewer.layers[OVERLAY_NAME]
        self.assertEqual(list(layer.symbol), ['x'])
        cell.z = 8
        sync_audit_overlay(viewer, [cell], (4, 1, 1), visible=True)
        self.assertIs(viewer.layers[OVERLAY_NAME], layer)
        self.assertEqual(layer.data[0, 0], 8)
        sync_audit_overlay(viewer, [], (4, 1, 1), visible=True)
        self.assertFalse(layer.visible)
        viewer._layer_slicer.shutdown()

    def test_synchronized_review_keeps_shell_family_and_explains_link_error(self):
        from test_synced_review import editor_fixture, stub_renderer
        from celluniverse_napari_app.editor.synced_review import SynchronizedReviewWindow
        owner = editor_fixture()
        cell = owner._sequence_editable_cells_by_index[0][0]
        cell.manual_lineage_linked = True
        cell.cell_labels = ('GT audit: wrong lineage link',)
        cell.description = 'GT SHA256 preserved; criterion center inside GT; run original'
        with patch('celluniverse_napari_app.editor.synced_review._create_viewer', stub_renderer):
            window = SynchronizedReviewWindow(owner, 2)
        try:
            pane = window.panes[0]
            self.assertEqual(list(pane.centers.symbol), ['x', 'disc', 'disc'])
            np.testing.assert_allclose(pane.centers.face_color[0, :3], [1, .05, .12])
            np.testing.assert_allclose(pane.viewer.layers['GT ellipsoids'].vertex_colors[0, :3], [1, 0, .1])
            window.select_cell(0, 0)
            self.assertIn('wrong lineage link', window.status.text())
            self.assertIn(cell.description, window.status.toolTip())
            self.assertEqual(owner.calls, [])
        finally:
            window.close()
            window.deleteLater()
            self.app.processEvents()
            from qtpy import QtCore
            self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
