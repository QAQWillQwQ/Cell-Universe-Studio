from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from celluniverse_napari_app.ui.cell_history import (
    CellHistoryOverlay, build_history_geometry, TRAJECTORIES, GHOSTS,
)


def cell(node="", parent="", x=0., color=(0., 1., 0.), **kwargs):
    values = dict(name="same row name", source_node_id=node, source_parent_id=parent,
                  lineage_color_rgb=color, x=x, y=2., z=3., a=5., b=4., c=2.,
                  theta_x=0., theta_y=0., theta_z=0.)
    values.update(kwargs)
    return SimpleNamespace(**values)


class HistoryGeometryTests(unittest.TestCase):
    def test_continuation_division_and_future_cutoff(self):
        cells = {0: [cell("m", x=0)], 1: [cell("m", x=2)],
                 2: [cell("a", "m", x=4), cell("b", "m", x=5)],
                 3: [cell("a", "m", x=99)]}
        result = build_history_geometry(cells, 2, TRAJECTORIES)
        self.assertEqual(result.segment_count, 3 + 2 * 72)
        self.assertEqual(result.historical_cell_count, 2)
        self.assertEqual(result.frame_count, 3)
        np.testing.assert_array_equal(result.segments[:3, :, 2], [[0, 2], [2, 4], [2, 5]])
        np.testing.assert_array_equal(result.colors[:3], [[0, 1, 0, 1]] * 3)
        self.assertEqual(cells[1][0].x, 2)  # A display operation never edits cells.

    def test_ended_branch_does_not_float_without_a_current_descendant(self):
        frames = {0: [cell("live"), cell("ended", x=50)],
                  1: [cell("live", x=1), cell("ended", x=60)],
                  2: [cell("live", x=2)]}
        result = build_history_geometry(frames, 2, TRAJECTORIES)
        self.assertLess(result.segments[:, :, 2].max(), 10)
        self.assertEqual(result.historical_cell_count, 1)

    def test_unlinked_rows_and_duplicate_nodes_are_not_joined(self):
        self.assertEqual(build_history_geometry({0: [cell(x=0)], 1: [cell(x=1)]},
                                                1, TRAJECTORIES).segment_count, 0)
        result = build_history_geometry({0: [cell("m"), cell("m", x=1)],
                                         1: [cell("m", x=2)]}, 1, TRAJECTORIES)
        self.assertEqual(result.segment_count, 0)

    def test_selection_includes_ancestors_but_excludes_sibling(self):
        result = build_history_geometry({0: [cell("m")], 1: [cell("m", x=1)],
                                         2: [cell("a", "m", x=2), cell("b", "m", x=3)]},
                                        2, TRAJECTORIES, selected_node_ids={"a"})
        np.testing.assert_array_equal(result.segments[:2, :, 2], [[0, 1], [1, 2]])

    def test_selected_unlinked_target_does_not_show_other_cells_history(self):
        frames = {0: [cell("linked")], 1: [cell("linked", x=3), cell()]}
        for mode in (TRAJECTORIES, GHOSTS):
            self.assertEqual(build_history_geometry(frames, 1, mode, selected_node_ids=[]).segment_count, 0)
            self.assertGreater(build_history_geometry(frames, 1, mode, selected_node_ids=None).segment_count, 0)

    def test_dashes_keep_all_prior_frames_and_exclude_current_and_future(self):
        result = build_history_geometry({n: [cell("m", x=n * 100)] for n in range(110)},
                                        108, GHOSTS, scale_zyx=(7, 1, 1))
        self.assertEqual(result.historical_cell_count, 108)
        self.assertEqual(result.segment_count, 108 * 3 * 24)
        self.assertLess(result.segments[:, :, 2].max(), 10800)
        # Different dashes really are disconnected, including on the same ring.
        self.assertFalse(np.array_equal(result.segments[0, 1], result.segments[1, 0]))
        self.assertLess(result.colors[0, 3], result.colors[-1, 3])

    def test_anisotropic_rotation_and_invalid_data(self):
        c = cell("m", theta_y=np.pi / 2)
        result = build_history_geometry({0: [c, cell("bad", a=float("nan"))], 1: []},
                                        1, GHOSTS, scale_zyx=(7, 1, 1))
        self.assertEqual(result.historical_cell_count, 1)
        physical = (result.segments.reshape(-1, 3) - [3, 2, 0]) * [7, 1, 1]
        np.testing.assert_allclose(np.max(np.abs(physical), axis=0), [5, 4, 14], rtol=1e-6)


class Event:
    def __init__(self):
        self.callbacks = []
    def connect(self, callback):
        self.callbacks.append(callback)
    def disconnect(self, callback):
        self.callbacks.remove(callback)


class FakeLine:
    def __init__(self, **kwargs):
        self.parent = kwargs["parent"]
        self.visible = True
    def set_gl_state(self, *args, **kwargs):
        pass
    def set_data(self, **kwargs):
        self.data = kwargs


class HistoryOverlayTests(unittest.TestCase):
    def test_ghost_cache_ignores_current_geometry_but_refreshes_prior_edits(self):
        dims = SimpleNamespace(ndisplay=3, events=SimpleNamespace(ndisplay=Event()))
        canvas = SimpleNamespace(view=SimpleNamespace(scene=object()), _scene_canvas=SimpleNamespace(update=lambda: None))
        overlay = CellHistoryOverlay(SimpleNamespace(dims=dims), canvas, line_factory=FakeLine)
        overlay.set_mode(GHOSTS)
        frames = {0: [cell("m")], 1: [cell("m", x=3)]}
        from celluniverse_napari_app.ui import cell_history
        with patch.object(cell_history, "make_cell_rings", wraps=cell_history.make_cell_rings) as rings:
            overlay.update(frames, 1)
            self.assertEqual(rings.call_count, 1)
            previous = overlay.geometry
            frames[1][0].x = 10
            frames[1][0].a = 15
            overlay.update(frames, 1)
            self.assertIs(overlay.geometry, previous)
            self.assertEqual(rings.call_count, 1)
            frames[0][0].x = 1
            overlay.update(frames, 1)
            self.assertIsNot(overlay.geometry, previous)
            self.assertEqual(rings.call_count, 2)
        overlay.close()

    def test_reordered_spatial_axes_follow_napari_including_4d_time_offset(self):
        dims = SimpleNamespace(ndisplay=3, ndim=4, displayed=(1, 2, 3),
                               events=SimpleNamespace(ndisplay=Event(), order=Event()))
        canvas = SimpleNamespace(view=SimpleNamespace(scene=object()), _scene_canvas=SimpleNamespace(update=lambda: None))
        overlay = CellHistoryOverlay(SimpleNamespace(dims=dims), canvas, line_factory=FakeLine)
        overlay.set_mode(TRAJECTORIES)
        overlay.update({0: [cell("m")], 1: [cell("m", x=1)]}, 1, scale_zyx=(7, 2, 1))
        np.testing.assert_array_equal(overlay._line.data["pos"][:2], [[0, 4, 21], [1, 4, 21]])
        dims.displayed = (3, 1, 2)
        dims.events.order.callbacks[0]()
        np.testing.assert_array_equal(overlay._line.data["pos"][:2], [[4, 21, 0], [4, 21, 1]])
        dims.displayed = (0, 1, 2)  # Time displayed as space is not one 3D frame.
        dims.events.order.callbacks[0]()
        self.assertFalse(overlay._line.visible)
        overlay.close()
        self.assertEqual(dims.events.order.callbacks, [])

    def test_cycles_calibration_2d_visibility_and_disposal_without_layers(self):
        dims = SimpleNamespace(ndisplay=3, events=SimpleNamespace(ndisplay=Event()))
        viewer = SimpleNamespace(dims=dims)
        canvas = SimpleNamespace(view=SimpleNamespace(scene=object()), _scene_canvas=SimpleNamespace(update=lambda: None))
        overlay = CellHistoryOverlay(viewer, canvas, line_factory=FakeLine)
        overlay.update({0: [cell("m")], 1: [cell("m", x=1)]}, 1, scale_zyx=(7, 2, 1))
        self.assertIsNone(overlay._line)
        self.assertEqual(overlay.cycle(), 1)
        line = overlay._line
        np.testing.assert_array_equal(line.data["pos"][:2], [[0, 4, 21], [1, 4, 21]])
        self.assertEqual(line.data["connect"], "segments")
        self.assertEqual(overlay.cycle(), 2)
        self.assertEqual(overlay.geometry.historical_cell_count, 1)
        self.assertIs(overlay._line, line)
        dims.ndisplay = 2
        dims.events.ndisplay.callbacks[0]()
        self.assertFalse(line.visible)
        dims.ndisplay = 3
        self.assertEqual(overlay.cycle(), 0)
        self.assertFalse(line.visible)
        overlay.close()
        self.assertIsNone(line.parent)
        self.assertEqual(dims.events.ndisplay.callbacks, [])
        overlay.close()

    def test_no_identity_reports_limitation_and_removes_stale_visual(self):
        dims = SimpleNamespace(ndisplay=3, events=SimpleNamespace(ndisplay=Event()))
        canvas = SimpleNamespace(view=SimpleNamespace(scene=object()), _scene_canvas=SimpleNamespace(update=lambda: None))
        overlay = CellHistoryOverlay(SimpleNamespace(dims=dims), canvas, line_factory=FakeLine)
        overlay.set_mode(TRAJECTORIES)
        overlay.update({0: [cell("a")], 1: [cell("a", x=3)]}, 1)
        self.assertTrue(overlay._line.visible)
        overlay.update({0: [cell()], 1: [cell(x=3)]}, 1)
        self.assertFalse(overlay._line.visible)
        self.assertIn("No linked movement", overlay.status)
        overlay.close()


if __name__ == "__main__":
    unittest.main()
