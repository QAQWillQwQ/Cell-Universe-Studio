from pathlib import Path
from types import SimpleNamespace
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from qtpy import QtWidgets

from celluniverse_napari_app.core import io
from celluniverse_napari_app.core.viewer import install_review_cell_tools
from celluniverse_napari_app.ui.cell_history import build_history_geometry, TRAJECTORIES
from celluniverse_napari_app.diagnostics.algorithm_monitor import AlgorithmMonitor, FrameVisualData


CSV = "file,name,nodeId,parentId,x,y,z,aRadius,bRadius,cRadius,isTrash\n" \
      "t001.tif,m,m,,1,2,3,4,5,6,0\n" \
      "t002.tif,m,m,,2,2,3,4,5,6,0\n" \
      "t003.tif,d,d,m,4,2,3,4,5,6,0\n" \
      "t004.tif,trash,x,,9,9,9,4,5,6,yes\n"


class SequenceHistoryTests(unittest.TestCase):
    def test_sequence_parses_once_per_revision_with_existing_geometry_semantics(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cells.csv"
            path.write_text(CSV)
            reader = io.CellSequenceReader()
            with patch.object(io.csv, "DictReader", wraps=io.csv.DictReader) as parse:
                frames = reader.read(path)
                self.assertIs(reader.read(path), frames)
                self.assertEqual(parse.call_count, 1)
                self.assertEqual(list(frames), [1, 2, 3])
                self.assertEqual(frames[2], io.read_cells(path, 2))
                before = path.stat()
                replacement = path.with_name("next.csv")
                replacement.write_text(CSV.replace("t003", "t005"))
                os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
                replacement.replace(path)
                self.assertEqual(list(reader.read(path)), [1, 2, 5])
            result = build_history_geometry(frames, 3, TRAJECTORIES)
            np.testing.assert_array_equal(result.segments[:, :, 2], [[1, 2], [2, 4]])

    def test_changing_or_incomplete_live_csv_is_not_cached(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cells.csv"
            path.write_text(CSV)
            reader = io.CellSequenceReader()
            with patch.object(reader, "signature", side_effect=[(1,), (2,)]):
                self.assertEqual(reader.read(path), {})
            self.assertEqual(list(reader.read(path)), [1, 2, 3])
            path.write_text('file,name\n"t001.tif,unfinished\n')
            self.assertEqual(reader.read(path), {})
            self.assertIsNone(reader._key)

    def test_short_unquoted_rows_and_invalid_centers_never_become_zero_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cells.csv"
            reader = io.CellSequenceReader()
            for row in ("t005.tif,new", "t005.tif,new,1,2", "t005.tif,new,,2,3",
                        "t005.tif,new,nan,2,3", "t005.tif,new,1,inf,3"):
                with self.subTest(row=row):
                    path.write_text("file,name,x,y,z\nt001.tif,m,0,0,0\n" + row + "\n")
                    self.assertEqual(reader.read(path), {})
                    self.assertIsNone(reader._key)
            path.write_text("file,name,x,y,z\nt001.tif,m,0,0,0\n")
            frames = reader.read(path)
            self.assertEqual((frames[1][0].x, frames[1][0].y, frames[1][0].z), (0, 0, 0))


class HistoryEntryPointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_monitor_refresh_uses_new_frame_and_all_csv_history(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "cells.csv"
            source.write_text(CSV)
            monitor = AlgorithmMonitor()
            monitor.output_dir.setText(folder)
            monitor.real_tif_dir.setText(folder)
            colors = np.asarray([[0, 1, 0, 1.]])
            data = FrameVisualData(np.ones((1, 3)), colors, [], np.empty((0, 4)),
                                   np.empty((0, 3)), np.empty((0, 4)), 1, 0, False)
            states = []
            def ensure():
                monitor.napari_viewer = object()
            with patch.object(monitor, "_ensure_viewer", side_effect=ensure), \
                 patch.object(monitor, "_replace_layers"), \
                 patch.object(monitor, "_load_or_build_visual_data", return_value=data), \
                 patch.object(monitor, "_append_log"), \
                 patch.object(monitor.cell_view_tools, "refresh", side_effect=lambda viewer: states.append(monitor._cell_view_state())):
                monitor.render_frame(3, reason="manual")
            self.assertEqual(states[0]["current_frame"], 3)
            self.assertEqual(list(states[0]["frames"]), [1, 2, 3])
            self.assertEqual(tuple(states[0]["color_for_cell"](states[0]["frames"][3][0])), (0, 1, 0, 1))
            self.assertIn(monitor.cell_view_tools.history_button, monitor.viewer_host._corner_widgets)
            monitor.napari_viewer = None
            monitor.close()
            monitor.deleteLater()

    def test_standalone_viewer_retains_floating_controls_and_closes_them(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "cells.csv"
            source.write_text(CSV)
            host = QtWidgets.QWidget()
            host.resize(640, 480)
            viewer = SimpleNamespace(window=SimpleNamespace(qt_viewer=SimpleNamespace(
                canvas=SimpleNamespace(native=host), window=lambda: host)), layers={})
            created = []
            class Tools:
                def __init__(self, owner, provider):
                    self.provider = provider
                    self.numbers_button = QtWidgets.QToolButton(owner)
                    self.history_button = QtWidgets.QToolButton(owner)
                    self.refresh = Mock()
                    self.close = Mock()
                    created.append(self)
            with patch("celluniverse_napari_app.ui.cell_view_tools.CellViewTools", Tools):
                tools = install_review_cell_tools(viewer, io.CellSequenceReader(), source, 3, {})
            state = tools.provider()
            self.assertEqual(list(state["frames"]), [1, 2, 3])
            self.assertEqual(state["current_frame"], 3)
            self.assertFalse(state["centers_visible"])
            self.assertIs(viewer._cell_view_tools, tools)
            tools.refresh.assert_called_once_with(viewer)
            viewer._cell_view_lifetime.position()
            self.assertLessEqual(viewer._cell_view_toolbar.geometry().right(), host.width())
            host.close()
            tools.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
