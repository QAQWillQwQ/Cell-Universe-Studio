import os
import unittest
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
import test_synced_lineage_save as fixtures
from qtpy import QtCore, QtWidgets
from celluniverse_napari_app.annotations.gt_comparison import ComparisonSources, GTComparisonWindow


class SourceTests(unittest.TestCase):
    def test_duplicate_ids_stay_separate_and_colors_stay_stable(self):
        model = ComparisonSources()
        one, two = Path('/tmp/version_a.csv').resolve(), Path('/tmp/version_b.csv').resolve()
        cell = SimpleNamespace(name='same_node', x=1)
        model.add_batch([one, two], lambda path: [(0, cell)])
        self.assertNotEqual(model.color(one), model.color(two))
        cell.x = 99
        self.assertEqual(model.cells(one, 0)[0].x, 1)
        color = model.color(two)
        model.hidden_frames.add((one, 0))
        self.assertFalse(model.cells(one, 0))
        self.assertEqual(len(model.cells(two, 0)), 1)
        model.remove(one)
        self.assertEqual(model.color(two), color)

    def test_failed_batch_does_not_partially_import(self):
        model = ComparisonSources()
        def parser(path):
            if path.name == 'bad.csv':
                raise ValueError('invalid')
            return [(0, SimpleNamespace(name='cell'))]
        with self.assertRaises(ValueError):
            model.add_batch(['/tmp/good.csv', '/tmp/bad.csv'], parser)
        self.assertEqual(model.sources, {})


class ComparisonWindowTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown
    write = fixtures.SyncedLineageSaveTests.write
    row = staticmethod(fixtures.SyncedLineageSaveTests.row)

    def test_conflicting_import_opens_comparison_without_changing_editor(self):
        a = self.write('a.csv', [self.row(1)])
        b = self.write('b.csv', [self.row(1)])
        self.editor.load_gallery_result_cells_csv(a)
        self.editor.cells[0].x = 123
        with (patch('celluniverse_napari_app.editor.initial_state_tool.choose_open_files', return_value=[str(b)]),
              patch.object(self.editor, 'open_gt_comparison') as comparison,
              patch.object(QtWidgets.QMessageBox, 'warning') as warning):
            self.editor.choose_annotation_source()
        comparison.assert_called_once_with([b])
        warning.assert_not_called()
        self.assertEqual(self.editor.cells[0].x, 123)
        self.assertEqual(list(self.editor._gallery_csv_sources), [a])

    def test_real_layer_models_file_visibility_and_removal_leave_files_and_edits_intact(self):
        from napari.components import ViewerModel
        a = self.write('a.csv', [self.row(1)])
        b = self.write('b.csv', [self.row(1), self.row(1, 2)])
        original = {path: path.read_bytes() for path in (a, b)}
        self.editor.load_gallery_result_cells_csv(a)
        self.editor.cells[0].x = 123
        with patch('celluniverse_napari_app.editor.synced_review._create_viewer',
                   side_effect=lambda: (ViewerModel(ndisplay=3), QtWidgets.QWidget())):
            window = GTComparisonWindow(self.editor)
        try:
            window.import_files([a, b])
            self.assertFalse('Cannot' in window.status.text(), window.status.text())
            self.assertEqual(len(window.viewer.layers), 5)  # image + two independent pairs
            self.assertEqual(window.model.cells(a, 0)[0].x, 123)
            shell = window.viewer.layers[a.name + ' shells']
            vertices = shell.data[0].copy()
            self.editor.ellipsoid_line_width_slider.setValue(40, emit=True)
            self.assertIs(window.viewer.layers[a.name + ' shells'], shell)
            self.assertFalse(np.array_equal(vertices, shell.data[0]))
            first = window.tree.topLevelItem(0)
            first.setCheckState(0, QtCore.Qt.Unchecked)
            self.assertEqual(len(window.viewer.layers), 3)
            first.setCheckState(0, QtCore.Qt.Checked)
            self.assertEqual(len(window.viewer.layers), 5)
            first.child(0).setSelected(True)
            window.remove_selected()
            self.assertEqual(len(window.viewer.layers), 3)
            self.assertEqual(self.editor.cells[0].x, 123)
            for path in original:
                self.assertEqual(path.read_bytes(), original[path])
        finally:
            window.close()


if __name__ == '__main__':
    unittest.main()
