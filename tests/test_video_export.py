"""Frame identity, saved lineage, encoder failure and CSV first workflow."""
import csv
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import cv2
import numpy as np
import tifffile
from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.export import showcase, video_export_panel, video_source
from celluniverse_napari_app.editor.initial_state_tool import ManualCell
from celluniverse_napari_app.tracking.lineage_selection import inspect_csv_selection
from test_lineage_selection import Settings


class VideoExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("CELL_GENESIS_TEST_ROOT"))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.folder = self.root / "PAVAK/Pos1/CleanData_pos1"
        self.folder.mkdir(parents=True)
        self.csv_path = self.root / "Pos1_Lineage_NeedsReview.csv"
        self.rows = []
        for frame in (1, 2, 3):
            volume = np.zeros((8, 32, 40), np.uint16)
            volume[4, 12, 10 + frame] = 1000
            tifffile.imwrite(self.folder / f"t{frame:03}.tif", volume, photometric="minisblack")
            self.rows.append(dict(file=f"t{frame:03}.tif", name="mother", nodeId="mother",
                                  parentId="", lineageRoot="mother", manualLineageLinked="1",
                                  lineageColor="#ff1122", x=str(10 + frame), y="12", z="4",
                                  aRadius="2", bRadius="2", cRadius="2", displayZ="4", displayCRadius="2",
                                  voxel_size_x="1", voxel_size_y="1", voxel_size_z="1"))
        self.write_csv()
        self.source = video_source.inspect_video_source(self.csv_path, Settings(), self.folder)
        self.match = self.source.matches[0]

    def write_csv(self):
        with self.csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader(); writer.writerows(self.rows)

    def job(self, **changes):
        path = self.root / "job.json"
        options = dict(output=str(self.root / "movie.mp4"), width=640, height=360, data_fps=24,
                       rotate=False, first_frame=1, last_frame=3, overwrite=False)
        options.update(changes)
        video_source.write_export_job(path, self.source, self.match, **options)
        return json.loads(path.read_text())

    def test_exact_tiff_frame_geometry_and_saved_family_color(self):
        prepared = video_source.prepare_video_source(self.source, self.match)
        self.assertEqual(prepared.frames, (1, 2, 3))
        self.assertEqual(prepared.frame_indices, {1: 0, 2: 1, 3: 2})
        for frame in prepared.frames:
            cell = prepared.cells_by_frame[frame][0]
            image = tifffile.imread(prepared.volume_paths[prepared.frame_indices[frame]])
            projection = showcase.FrameProjection(image.shape, (1, 1, 1), (80, 64))
            expected = np.round(projection.points([[cell.x, cell.y, cell.z]])[0]).astype(int)
            projected = projection.volume(image, (0, 1000))
            y, x = np.unravel_index(projected.argmax(), projected.shape)
            self.assertLessEqual(np.linalg.norm(expected - [x, y]), 1.5)
            self.assertEqual(showcase.cell_color(cell), (34, 17, 255))

    def test_division_and_later_descendants_use_saved_edges(self):
        def cell(frame, node, parent=""):
            return ManualCell(node, frame, "normal", 1, 2, 3, source_node_id=node, source_parent_id=parent)
        frames = {1: [cell(1, "m")], 2: [cell(2, "a", "m"), cell(2, "b", "m")],
                  3: [cell(3, "a", "m"), cell(3, "b", "m"), cell(3, "unknown")]}
        observations, edges = showcase.observation_graph(frames)
        self.assertEqual(edges, [((1, "m"), (2, "a")), ((1, "m"), (2, "b")),
                                 ((2, "a"), (3, "a")), ((2, "b"), (3, "b"))])
        self.assertEqual(len(observations), 6)
        tree = showcase.LineagePlot(frames)
        self.assertEqual([(a, b) for a, b, _ in tree.branches],
                         [((1, "m"), (3, "a")), ((1, "m"), (3, "b"))])
        self.assertEqual(tree.render(2, 760, 660).shape, (660, 760, 3))
        frames[3].append(cell(3, "a"))
        with self.assertRaisesRegex(ValueError, "Duplicate cell ID"):
            showcase.observation_graph(frames)

    def test_long_tracks_are_single_straight_strokes_clipped_to_current_frame(self):
        frames = {f: [ManualCell("a", f, "normal", 1, 2, 3, source_node_id="a",
                                 lineage_color_rgb=(1., 0., 0.))] for f in range(1, 172)}
        tree = showcase.LineagePlot(frames)
        self.assertEqual(len(tree.edges), 170)
        self.assertEqual(len(tree.branches), 1)
        for frame in (60, 171):
            image = tree.render(frame, 760, 660)
            y, x = np.where((image[:, :, 2] > 130) & (image[:, :, 1] < 70))
            dx, dy = x - 379.5, y - (660 * .49 - .5)
            theta = tree.angles[(frame, "a")]
            radius = np.hypot(dx, dy)
            residual = dx * np.sin(theta) - dy * np.cos(theta)
            self.assertLess(np.abs(residual[radius < radius.max() - 7]).max(), 1.1)
            self.assertAlmostEqual(radius.max(), 660 * .44 * (.66 if frame == 60 else 1), delta=4)

    def test_review_state_change_splits_a_straight_run(self):
        self.rows[-1].update(manualLineageLinked="0", lineageColorMode="family",
                             autoLineageStatus="needs_review", autoLineageSource="saved")
        for row in self.rows[:-1]:
            row.update(lineageColorMode="family", autoLineageStatus="", autoLineageSource="")
        self.write_csv()
        source = video_source.inspect_video_source(self.csv_path, Settings(), self.folder)
        prepared = video_source.prepare_video_source(source, source.matches[0])
        tree = showcase.LineagePlot(prepared.cells_by_frame, prepared.rows_by_frame)
        self.assertEqual([style[1] for _, _, style in tree.branches], [False, True])

    def test_missing_frames_and_changed_csv_are_rejected(self):
        job = self.job()
        self.rows.pop(1); self.write_csv()
        with self.assertRaisesRegex(ValueError, "changed after selection"):
            video_source.source_from_job(job)
        with self.assertRaisesRegex(ValueError, "missing frames: 2"):
            video_source.inspect_video_source(self.csv_path, Settings(), self.folder)

    def test_independent_detections_do_not_gain_links_from_reused_names(self):
        for row in self.rows:
            row["manualLineageLinked"] = "0"
        self.write_csv()
        source = video_source.inspect_video_source(self.csv_path, Settings(), self.folder)
        prepared = video_source.prepare_video_source(source, source.matches[0])
        observations, edges = showcase.observation_graph(prepared.cells_by_frame, prepared.rows_by_frame)
        self.assertEqual(len(observations), 3)
        self.assertEqual(edges, [])

    def test_saved_candidates_are_drawn_without_becoming_confirmed(self):
        for row in self.rows:
            row.update(manualLineageLinked="0", lineageColorMode="family",
                       autoLineageStatus="needs_review", autoLineageSource="input.csv:row2")
        self.write_csv()
        source = video_source.inspect_video_source(self.csv_path, Settings(), self.folder)
        prepared = video_source.prepare_video_source(source, source.matches[0])
        tree = showcase.LineagePlot(prepared.cells_by_frame, prepared.rows_by_frame)
        self.assertEqual(len(tree.edges), 2)
        self.assertEqual(len(tree.candidates), 3)
        self.assertTrue(all(not c.manual_lineage_linked for cells in prepared.cells_by_frame.values() for c in cells))

    def test_unlinked_observations_do_not_compress_connected_tree(self):
        prepared = video_source.prepare_video_source(self.source, self.match)
        baseline = showcase.LineagePlot(prepared.cells_by_frame, prepared.rows_by_frame)
        cells = {f: list(items) for f, items in prepared.cells_by_frame.items()}
        for frame in range(4, 44):
            cells[frame] = [ManualCell(f"unlinked-{frame}-{i}", frame, "normal", 1, 2, 3) for i in range(30)]
        tree = showcase.LineagePlot(cells)
        self.assertEqual(tree.lanes, baseline.lanes)
        self.assertEqual(tree.lane_count, baseline.lane_count)
        self.assertEqual(len(tree.unlinked), 1200)
        self.assertEqual(tree.render(43, 900, 400).shape, (400, 900, 3))

    def test_showcase_keeps_review_large_and_saved_root_visible_on_the_first_ring(self):
        rects = showcase.showcase_rectangles(960, 540)
        rx, ry, rw, rh = rects["review"]
        tx, ty, tw, th = rects["tree"]
        self.assertGreater(rw, 960 * .55)
        self.assertGreater(rh, 540 * .9)
        self.assertLess(tx + tw, rx)
        self.assertLess(ry, ty)
        self.assertEqual(tx, rects["real"][0])
        self.assertEqual(ty + th, ry + rh)
        prepared = video_source.prepare_video_source(self.source, self.match)
        tree = showcase.LineagePlot(prepared.cells_by_frame, prepared.rows_by_frame)
        im = tree.render(1, tw, th)
        # The fixture has one linked red family. Its first tip sits well outside the center.
        blue, green, red = cv2.split(im)
        ys, xs = np.where((red > 180) & (green < 75) & (blue < 75))
        self.assertGreater(len(xs), 0)
        distance = np.hypot(xs - tw // 2, ys - round(th * .49))
        self.assertGreater(distance.max(), min(tw, th) * .23)

    def test_family_colors_match_each_rendered_ellipsoid_center_outline_and_tree(self):
        colors = [(1., .2, .4), None, (.2, .8, 1.), None]
        cells = [
            ManualCell(str(i), 1, "normal", x, y, 3, a=3, b=3, c=2,
                       lineage_root_id=root, source_node_id=str(i), lineage_color_rgb=rgb)
            for i, (x, y, root, rgb) in enumerate(zip(
                [8, 25, 8, 25], [8, 8, 22, 22], ["A", "A", "B", ""], colors))
        ]
        cells_by_frame = {1: cells, 2: [replace(cell, frame=2) for cell in cells]}
        tree = showcase.LineagePlot(cells_by_frame)
        width, height = 1920, 1080
        rects = showcase.showcase_rectangles(width, height)
        rx, ry, rw, rh = rects["review"]
        sx, sy, sw, sh = rects["synth"]
        tx, ty, tw, th = rects["tree"]
        pad, caption = 7, 32
        size = (rw - 2 * pad, rh - 2 * pad - caption)
        stack = np.zeros((8, 32, 40), np.uint8)
        scale = (1., 1., 1.)
        projection = showcase.FrameProjection(stack.shape, scale, size, bounds=tree.bounds(scale))
        image = showcase.compose_frame(stack, cells, tree, 1, (1, 2), scale, width, height,
                                       0, False, False, "sample", (0, 1))
        fit = min((sw - 2 * pad) / size[0], (sh - caption - 2 * pad) / size[1])
        ox = sx + (sw - round(size[0] * fit)) // 2
        oy = sy + caption + (sh - caption - round(size[1] * fit)) // 2
        tree_pixels = image[ty:ty + th, tx:tx + tw]
        for cell, bgr in zip(cells, [(102, 51, 255), (102, 51, 255), (255, 204, 51), (174, 184, 192)]):
            x, y = projection.points([[cell.x, cell.y, cell.z]])[0]
            np.testing.assert_array_equal(image[oy + round(y * fit), ox + round(x * fit)], bgr)
            cx, cy = rx + pad + round(x), ry + caption + pad + round(y)
            np.testing.assert_array_equal(image[cy, cx], bgr)
            # Away from the center marker, the semi-transparent ring has the same family hue.
            patch = image[cy - 55:cy + 56, cx - 55:cx + 56].copy()
            patch[47:64, 47:64] = 0
            blend = np.rint(np.array(bgr) * .66)
            self.assertTrue(np.any(np.max(np.abs(patch - blend), axis=2) < 4))
            self.assertTrue(np.any(np.all(tree_pixels == bgr, axis=2)))

    def test_video_does_not_require_a_trusted_generation_prefix(self):
        for row in self.rows:
            row["manualLineageLinked"] = ""
        self.rows[0]["lineageRoot"] = "other_family"
        self.write_csv()
        with self.assertRaises(ValueError):
            inspect_csv_selection([self.csv_path])
        source = video_source.inspect_video_source(self.csv_path, Settings(), self.folder)
        self.assertEqual(source.selection.frames, (1, 2, 3))
        self.assertTrue(source.needs_review)

    def test_encoder_failure_does_not_replace_existing_movie(self):
        output = self.root / "movie.mp4"; output.write_bytes(b"existing movie")
        with patch.object(showcase, "resolve_ffmpeg", return_value=str(self.root / "missing encoder")):
            with self.assertRaises(FileNotFoundError):
                showcase.export_video(self.job(overwrite=True))
        self.assertEqual(output.read_bytes(), b"existing movie")
        self.assertFalse(list(self.root.glob("*.partial.mp4")))

    def test_cancel_after_one_frame_preserves_old_movie_and_cleans_partial(self):
        output = self.root / "movie.mp4"; output.write_bytes(b"existing movie")
        marker = self.root / "cancel"
        def cancel(_line, **_kwargs):
            marker.touch()
        with self.assertRaisesRegex(InterruptedError, "cancelled"):
            showcase.export_video(self.job(overwrite=True, cancel_file=str(marker)), emit=cancel)
        self.assertEqual(output.read_bytes(), b"existing movie")
        self.assertFalse(list(self.root.glob("*.partial.mp4")))

    def test_real_encoder_yields_complete_mp4_and_receipt(self):
        before = self.csv_path.read_bytes()
        receipt = showcase.export_video(self.job(), emit=lambda *a, **k: None)
        self.assertEqual(receipt["video_frames"], 3)
        self.assertEqual(receipt["encoding"], {"crf": 14})
        self.assertEqual([f["frame"] for f in receipt["dataset_frames"]], [1, 2, 3])
        self.assertTrue(receipt["needs_review"])
        self.assertEqual(showcase.validate_movie(self.root / "movie.mp4", 3, 640, 360), 3)
        self.assertEqual(self.csv_path.read_bytes(), before)

    def test_gif_preserves_timing_and_uses_separate_sidecars(self):
        from PIL import Image
        output = self.root / "movie.gif"
        (self.root / "movie.json").write_text("MP4 receipt")
        receipt = showcase.export_video(self.job(output=str(output), width=480, height=270, data_fps=4, quality="Compact"))
        self.assertEqual(receipt["encoding"], {"max_colors": 128})
        with Image.open(output) as image:
            self.assertEqual((image.size, image.n_frames, image.info["loop"]), ((480, 270), 3, 0))
            for index in range(3):
                image.seek(index)
                self.assertEqual(image.info["duration"], 250)
        self.assertEqual(receipt["video_frames"], 3)
        self.assertTrue(output.with_suffix(".gif.preview.jpg").is_file())
        self.assertEqual((self.root / "movie.json").read_text(), "MP4 receipt")

    def test_ui_ambiguous_match_stays_disabled_and_stale_result_is_ignored(self):
        settings = QtCore.QSettings(str(self.root / "ui.ini"), QtCore.QSettings.IniFormat)
        with patch.object(video_export_panel, "output_root", return_value=self.root):
            panel = video_export_panel.VideoExportPanel(settings=settings)
        self.addCleanup(panel.deleteLater); self.addCleanup(panel.close)
        panel._token = 2
        panel._inspected(1, self.source, "")
        self.assertIsNone(panel.match)
        panel._inspected(2, replace(self.source, matches=(self.match, self.match)), "")
        self.assertFalse(panel.run_btn.isEnabled())
        self.assertIn("Several image folders", panel.summary.text())
        panel._inspected(2, self.source, "")
        self.assertEqual((panel.first_frame.value(), panel.last_frame.value()), (1, 3))
        self.assertTrue(panel.run_btn.isEnabled())
        self.assertTrue(panel.review.text())
        self.assertEqual(panel.file_format.currentText(), "MP4")
        self.assertEqual(panel.quality.currentData(), (3840, 2160))
        self.assertEqual(panel.encoding.currentText(), "Maximum")
        panel.file_format.setCurrentText("GIF")
        self.assertEqual(panel.quality.currentData(), (3840, 2160))
        panel.quality.setCurrentText("Share · 960 × 540")
        panel.encoding.setCurrentText("Balanced")
        self.assertEqual(panel.quality.currentData(), (960, 540))
        self.assertEqual(panel.run_btn.text(), "Export GIF")
        self.assertTrue(panel.output_mp4.text().endswith(".gif"))
        panel._inspected(2, self.source, "")
        self.assertTrue(panel.output_mp4.text().endswith(".gif"))
        panel.file_format.setCurrentText("MP4")
        self.assertEqual(panel.quality.currentData(), (960, 540))
        self.assertEqual(panel.encoding.currentText(), "Balanced")
        self.assertTrue(panel.output_mp4.text().endswith(".mp4"))

    def test_frozen_worker_uses_bundled_executable_not_environment_flag(self):
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "executable", "/app/Studio"), \
             patch.dict(os.environ, {"CELL_GENESIS_FROZEN_WORKER": "1"}):
            command = video_source.export_worker_command(["--job", "test.json"])
        self.assertEqual(Path(command[0]).name, "CellGenesisWorker" + (".exe" if os.name == "nt" else ""))
        self.assertEqual(command[1:], ["--studio-video-export", "--job", "test.json"])

    def test_packaged_entry_dispatches_video_without_launching_editor(self):
        launcher_path = Path(__file__).resolve().parents[1] / "packaging/launcher.py"
        spec = importlib.util.spec_from_file_location("video_packaging_probe", launcher_path)
        launcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(launcher)
        with patch.object(launcher, "configure_frozen_environment"), \
             patch.object(sys, "argv", ["Studio", "--studio-video-export", "--job", "test.json"]), \
             patch.object(launcher.runpy, "run_module") as run:
            self.assertEqual(launcher.main(), 0)
        run.assert_called_once_with("celluniverse_napari_app.export.showcase", run_name="__main__")


if __name__ == "__main__":
    unittest.main()
