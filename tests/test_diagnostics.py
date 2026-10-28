from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.diagnostics.diagnostics import (
    DiagnosticCell,
    DiagnosticNote,
    DiagnosticReport,
    load_report,
    report_filename,
    save_report,
)


class ReportFormatTests(unittest.TestCase):
    """The file exists so a model never has to guess which cells were meant."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        patcher = patch.dict(
            os.environ, {"CELL_GENESIS_DIAGNOSTICS_DIR": self.temp_dir.name}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def make_report(self, **overrides) -> DiagnosticReport:
        values = dict(
            dataset_name="A549 Training 02",
            dataset_path="/vol/A549",
            frame_path="/vol/A549/t013.tif",
            frame_number=13,
            frame_index=13,
            config_path="/configs/CellLumen_Best.yaml",
            config_name="CellLumen_Best.yaml",
            voxel_size_xyz=(0.1625, 0.1625, 0.65),
            total_detected_cells=30,
            notes=[
                DiagnosticNote(
                    observation="Over split, one cell detected as several",
                    cells=[DiagnosticCell("cell_7", 7, 120.5, 88.0, 14.0, "auto")],
                    created_at="2026-08-23T21:00:00+08:00",
                )
            ],
            run_log=["stage 1 ok", "stage 2 ok"],
        )
        values.update(overrides)
        return DiagnosticReport(**values)

    def test_filename_names_dataset_config_and_frame(self) -> None:
        name = report_filename("A549 Training 02", "CellLumen_Best.yaml", 13)
        self.assertEqual(name, "A549-Training-02__CellLumen_Best.yaml__f0013.json")

    def test_filename_survives_awkward_dataset_names(self) -> None:
        name = report_filename("🦠 C.elegans / embryo 1.54G", "a b.yaml", 7)
        self.assertTrue(name.endswith("__f0007.json"))
        self.assertNotIn("/", name.replace("__", ""))
        self.assertNotIn(" ", name)

    def test_frame_number_sorts_lexically(self) -> None:
        """Zero padding so a plain directory listing is in frame order."""

        names = [report_filename("d", "c.yaml", n) for n in (2, 13, 100)]
        self.assertEqual(names, sorted(names))

    def test_saved_report_carries_cells_config_and_log(self) -> None:
        target = save_report(self.make_report())
        payload = load_report(target)

        self.assertEqual(payload["frame"]["number"], 13)
        self.assertEqual(payload["config"]["name"], "CellLumen_Best.yaml")
        self.assertEqual(payload["dataset"]["path"], "/vol/A549")
        self.assertEqual(payload["total_detected_cells"], 30)
        self.assertEqual(payload["run_log"], ["stage 1 ok", "stage 2 ok"])
        note = payload["notes"][0]
        self.assertEqual(note["cell_count"], 1)
        self.assertEqual(note["cells"][0]["name"], "cell_7")
        self.assertAlmostEqual(note["cells"][0]["x"], 120.5)
        self.assertIn("voxel indices", payload["reading_guide"])

    def test_saving_twice_replaces_rather_than_duplicates(self) -> None:
        save_report(self.make_report())
        second = self.make_report()
        second.notes.append(
            DiagnosticNote("Missed completely", [DiagnosticCell("cell_9", 9, 1.0, 2.0, 3.0)])
        )
        target = save_report(second)

        self.assertEqual(len(list(Path(self.temp_dir.name).glob("*.json"))), 1)
        self.assertEqual(load_report(target)["note_count"], 2)

    def test_no_partial_file_is_left_behind(self) -> None:
        save_report(self.make_report())
        leftovers = list(Path(self.temp_dir.name).glob("*.partial"))
        self.assertEqual(leftovers, [])

    def test_report_is_valid_json_with_unicode_intact(self) -> None:
        report = self.make_report(dataset_name="C.elegans 胚胎")
        report.notes[0].observation = "内部亮峰过拆分"
        target = save_report(report)
        payload = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(payload["notes"][0]["observation"], "内部亮峰过拆分")


class DiagnosticModeTests(unittest.TestCase):
    """Selecting, labelling and clearing, without a Napari window."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        patcher = patch.dict(
            os.environ, {"CELL_GENESIS_DIAGNOSTICS_DIR": self.temp_dir.name}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def make_editor(self):
        from celluniverse_napari_app.editor.initial_state_tool import (
            InitialStateBuilder,
            ManualCell,
        )

        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id="diag")
        editor.cells = [
            ManualCell(name=f"cell_{i}", frame=1, category="auto", x=10.0 * i, y=20.0, z=5.0)
            for i in range(5)
        ]
        self.addCleanup(editor.deleteLater)
        return editor

    def test_mode_is_off_until_asked_for(self) -> None:
        editor = self.make_editor()
        self.assertFalse(editor.diagnostic_mode_enabled())

    def test_toggling_cells_builds_and_trims_the_selection(self) -> None:
        editor = self.make_editor()
        editor.set_diagnostic_mode(True)

        self.assertTrue(editor.toggle_diagnostic_cell(2))
        self.assertTrue(editor.toggle_diagnostic_cell(4))
        self.assertEqual(editor.diagnostic_selection(), [2, 4])
        self.assertFalse(editor.toggle_diagnostic_cell(2))
        self.assertEqual(editor.diagnostic_selection(), [4])

    def test_out_of_range_cells_are_refused(self) -> None:
        editor = self.make_editor()
        self.assertFalse(editor.toggle_diagnostic_cell(99))
        self.assertFalse(editor.toggle_diagnostic_cell(-1))
        self.assertEqual(editor.diagnostic_selection(), [])

    def test_leaving_the_mode_drops_the_selection(self) -> None:
        editor = self.make_editor()
        editor.set_diagnostic_mode(True)
        editor.toggle_diagnostic_cell(1)
        editor.set_diagnostic_mode(False)
        self.assertEqual(editor.diagnostic_selection(), [])

    def test_nearest_cell_takes_voxel_xyz_and_honours_a_reach(self) -> None:
        """Picks are scored against each cell's own ellipsoid, in voxels."""

        editor = self.make_editor()

        self.assertEqual(editor._nearest_cell_index((30.0, 20.0, 5.0)), 3)
        self.assertIsNone(editor._nearest_cell_index((9e5, 9e5, 9e5)))
        self.assertIsNone(editor._nearest_cell_index(None))

    def test_selection_survives_cells_being_replaced_by_a_shorter_list(self) -> None:
        """A dataset switch must not leave the selection pointing off the end."""

        editor = self.make_editor()
        editor.set_diagnostic_mode(True)
        editor.toggle_diagnostic_cell(4)
        editor.cells = editor.cells[:2]
        editor._sync_diagnostic_selection_layer()
        self.assertEqual(editor.diagnostic_selection(), [])

    def test_saving_without_labels_writes_nothing(self) -> None:
        editor = self.make_editor()
        with patch.object(QtWidgets.QMessageBox, "information", return_value=None):
            self.assertIsNone(editor.save_diagnostic_report())
        self.assertEqual(list(Path(self.temp_dir.name).glob("*.json")), [])

    def test_report_carries_the_run_log_and_every_label(self) -> None:
        editor = self.make_editor()
        editor._auto_detect_log_lines = ["cell lumen start", "cell lumen done"]
        editor.set_diagnostic_mode(True)
        editor.toggle_diagnostic_cell(1)
        editor._diagnostic_notes = [
            DiagnosticNote(
                observation="Over split",
                cells=[DiagnosticCell("cell_1", 1, 10.0, 20.0, 5.0, "auto")],
            )
        ]

        with patch.object(QtWidgets.QMessageBox, "information", return_value=None):
            target = editor.save_diagnostic_report()

        self.assertIsNotNone(target)
        payload = load_report(target)
        self.assertEqual(payload["run_log"], ["cell lumen start", "cell lumen done"])
        self.assertEqual(payload["notes"][0]["cells"][0]["name"], "cell_1")
        self.assertEqual(payload["total_detected_cells"], 5)

    def test_removing_the_last_label_is_safe_when_there_are_none(self) -> None:
        editor = self.make_editor()
        editor.remove_last_diagnostic_label()
        self.assertEqual(getattr(editor, "_diagnostic_notes", []), [])


class LabelDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_save_stays_disabled_until_something_is_written(self) -> None:
        from celluniverse_napari_app.diagnostics.diagnostic_dialog import DiagnosticLabelDialog

        dialog = DiagnosticLabelDialog(["cell_1  ·  x 1.0  y 2.0  z 3.0"])
        try:
            self.assertFalse(dialog._save_button.isEnabled())
            dialog.observation.setPlainText("Over split")
            self.assertTrue(dialog._save_button.isEnabled())
            self.assertEqual(dialog.observation_text(), "Over split")
        finally:
            dialog.deleteLater()

    def test_presets_append_rather_than_overwrite(self) -> None:
        from celluniverse_napari_app.diagnostics.diagnostic_dialog import DiagnosticLabelDialog

        dialog = DiagnosticLabelDialog([], initial_text="already typed")
        try:
            dialog._apply_preset("Missed completely, no detection here")
            text = dialog.observation_text()
            self.assertIn("already typed", text)
            self.assertIn("Missed completely", text)
        finally:
            dialog.deleteLater()


if __name__ == "__main__":
    unittest.main()


class DiagnosticPickTests(unittest.TestCase):
    """Drive the actual click path, which the first version never did.

    The original tests called toggle_diagnostic_cell directly, so they passed
    while shift clicking in the real app selected nothing at all. These go
    through _diagnostic_mouse_pick, the code a real click reaches.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        patcher = patch.dict(
            os.environ, {"CELL_GENESIS_DIAGNOSTICS_DIR": self.temp_dir.name}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def make_editor(self):
        from celluniverse_napari_app.editor.initial_state_tool import (
            InitialStateBuilder,
            ManualCell,
        )

        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id="pick")
        editor.cells = [
            ManualCell(
                name=f"cell_{i}",
                frame=1,
                category="auto",
                x=40.0 * i + 20.0,
                y=30.0,
                z=8.0,
            )
            for i in range(4)
        ]
        editor.set_diagnostic_mode(True)
        self.addCleanup(editor.deleteLater)
        return editor

    @staticmethod
    def event(*, modifiers=("Shift",), button=1, kind="mouse_press"):
        from types import SimpleNamespace

        return SimpleNamespace(type=kind, modifiers=modifiers, button=button)

    def test_shift_click_on_a_cell_selects_it(self) -> None:
        editor = self.make_editor()
        with patch.object(
            type(editor), "_record_last_world_click", return_value=(60.0, 30.0, 8.0)
        ):
            editor._diagnostic_mouse_pick(None, self.event())
        self.assertEqual(editor.diagnostic_selection(), [1])

    def test_shift_click_again_removes_it(self) -> None:
        editor = self.make_editor()
        with patch.object(
            type(editor), "_record_last_world_click", return_value=(60.0, 30.0, 8.0)
        ):
            editor._diagnostic_mouse_pick(None, self.event())
            editor._diagnostic_mouse_pick(None, self.event())
        self.assertEqual(editor.diagnostic_selection(), [])

    def test_several_cells_accumulate(self) -> None:
        editor = self.make_editor()
        for x in (20.0, 60.0, 140.0):
            with patch.object(
                type(editor), "_record_last_world_click", return_value=(x, 30.0, 8.0)
            ):
                editor._diagnostic_mouse_pick(None, self.event())
        self.assertEqual(sorted(editor.diagnostic_selection()), [0, 1, 3])

    def test_click_on_empty_space_selects_nothing(self) -> None:
        editor = self.make_editor()
        with patch.object(
            type(editor), "_record_last_world_click", return_value=(9000.0, 9000.0, 9000.0)
        ):
            editor._diagnostic_mouse_pick(None, self.event())
        self.assertEqual(editor.diagnostic_selection(), [])

    def test_click_without_shift_is_ignored(self) -> None:
        editor = self.make_editor()
        with patch.object(
            type(editor), "_record_last_world_click", return_value=(60.0, 30.0, 8.0)
        ):
            editor._diagnostic_mouse_pick(None, self.event(modifiers=()))
        self.assertEqual(editor.diagnostic_selection(), [])

    def test_click_while_mode_is_off_is_ignored(self) -> None:
        editor = self.make_editor()
        editor.set_diagnostic_mode(False)
        with patch.object(
            type(editor), "_record_last_world_click", return_value=(60.0, 30.0, 8.0)
        ):
            editor._diagnostic_mouse_pick(None, self.event())
        self.assertEqual(editor.diagnostic_selection(), [])

    def test_release_and_move_events_are_ignored(self) -> None:
        editor = self.make_editor()
        with patch.object(
            type(editor), "_record_last_world_click", return_value=(60.0, 30.0, 8.0)
        ):
            editor._diagnostic_mouse_pick(None, self.event(kind="mouse_move"))
            editor._diagnostic_mouse_pick(None, self.event(kind="mouse_release"))
        self.assertEqual(editor.diagnostic_selection(), [])

    def test_a_failed_pick_tells_the_user(self) -> None:
        """Silence is what made the broken version look like a hang."""

        editor = self.make_editor()
        messages: list[str] = []
        with patch.object(
            type(editor),
            "_show_rotation_mode_feedback",
            lambda self, text, duration: messages.append(text),
        ), patch.object(
            type(editor), "_record_last_world_click", return_value=(9000.0, 0.0, 0.0)
        ):
            editor._diagnostic_mouse_pick(None, self.event())
        self.assertTrue(any("No cell under the pointer" in m for m in messages))

    def test_a_good_pick_reports_the_running_count(self) -> None:
        editor = self.make_editor()
        messages: list[str] = []
        with patch.object(
            type(editor),
            "_show_rotation_mode_feedback",
            lambda self, text, duration: messages.append(text),
        ):
            for x in (20.0, 60.0):
                with patch.object(
                    type(editor),
                    "_record_last_world_click",
                    return_value=(x, 30.0, 8.0),
                ):
                    editor._diagnostic_mouse_pick(None, self.event())
        self.assertIn("2 cells selected", messages[-1])

    def test_reach_follows_each_cell_shape_not_a_fixed_radius(self) -> None:
        """A flat cell must not be picked from far above it.

        Scoring by one averaged radius let a coarse Z stack widen the
        tolerance sideways as well, so clicks started grabbing neighbours in
        XY. Dividing by the cell's own semi axes keeps each direction honest.
        """

        editor = self.make_editor()
        cell = editor.cells[0]
        cell.a, cell.b, cell.c = 13.0, 13.0, 3.0
        # Inside in XY, well outside the 3 voxel half height.
        self.assertIsNone(editor._nearest_cell_index((cell.x, cell.y, cell.z + 12.0)))
        # The same offset is comfortably inside a cell that is tall.
        cell.c = 20.0
        self.assertEqual(editor._nearest_cell_index((cell.x, cell.y, cell.z + 12.0)), 0)

    def test_a_wide_neighbour_does_not_steal_clicks_in_xy(self) -> None:
        editor = self.make_editor()
        for cell in editor.cells:
            cell.a, cell.b, cell.c = 8.0, 8.0, 8.0
        # Midway between cell_0 at x=20 and cell_1 at x=60, outside both.
        self.assertIsNone(editor._nearest_cell_index((40.0, 30.0, 8.0)))


class QtCanvasPickTests(unittest.TestCase):
    """Drive the Qt filter path, which is what the live workspace uses.

    The previous attempt registered a Napari mouse callback. Those only run
    on the headless path, so in the real app the handler never fired at all
    and shift clicking selected nothing while leaving no trace anywhere.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        patcher = patch.dict(
            os.environ, {"CELL_GENESIS_DIAGNOSTICS_DIR": self.temp_dir.name}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def make_editor(self, *, ndisplay=3, cursor=(35.0, 30.0, 60.0), direction=None):
        from types import SimpleNamespace

        from celluniverse_napari_app.editor.initial_state_tool import (
            InitialStateBuilder,
            ManualCell,
        )

        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id="qtpick")
        editor.cells = [
            ManualCell(
                name=f"cell_{i}",
                frame=1,
                category="auto",
                x=60.0 * i + 20.0,
                y=30.0,
                z=5.0,
                a=8.0,
                b=8.0,
                c=4.0,
            )
            for i in range(4)
        ]
        editor.napari_viewer = SimpleNamespace(
            cursor=SimpleNamespace(position=cursor),
            camera=SimpleNamespace(view_direction=direction),
            dims=SimpleNamespace(ndisplay=ndisplay),
        )
        editor.set_diagnostic_mode(True)
        self.addCleanup(editor.deleteLater)
        return editor

    def press(self, editor, *, shift=True, button=QtCore.Qt.LeftButton):
        """A real Qt press on the canvas the filter watches."""

        canvas = QtWidgets.QWidget()
        editor._napari_rotation_canvas = canvas
        event = QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonPress,
            QtCore.QPointF(10.0, 10.0),
            button,
            button,
            QtCore.Qt.ShiftModifier if shift else QtCore.Qt.NoModifier,
        )
        handled = editor._handle_diagnostic_canvas_event(canvas, event)
        canvas.deleteLater()
        return handled

    def test_shift_press_on_the_canvas_selects_a_cell(self) -> None:
        # Cursor world position sits on cell_0: voxel (20,30,5) with z scale 7.
        editor = self.make_editor(ndisplay=2, cursor=(35.0, 30.0, 20.0))
        self.assertTrue(self.press(editor))
        self.assertEqual(editor.diagnostic_selection(), [0])

    def test_pressing_the_same_cell_again_removes_it(self) -> None:
        editor = self.make_editor(ndisplay=2, cursor=(35.0, 30.0, 20.0))
        self.press(editor)
        self.press(editor)
        self.assertEqual(editor.diagnostic_selection(), [])

    def test_press_without_shift_is_not_consumed(self) -> None:
        editor = self.make_editor(ndisplay=2, cursor=(35.0, 30.0, 20.0))
        self.assertFalse(self.press(editor, shift=False))
        self.assertEqual(editor.diagnostic_selection(), [])

    def test_press_while_mode_is_off_is_not_consumed(self) -> None:
        editor = self.make_editor(ndisplay=2, cursor=(35.0, 30.0, 20.0))
        editor.set_diagnostic_mode(False)
        self.assertFalse(self.press(editor))

    def test_empty_space_reports_a_reason_rather_than_going_quiet(self) -> None:
        editor = self.make_editor(ndisplay=2, cursor=(35.0, 30.0, 9000.0))
        index, reason = editor._diagnostic_cell_under_cursor()
        self.assertIsNone(index)
        self.assertIn("radii away", reason)

    def test_a_hit_is_consumed_so_the_camera_stays_put(self) -> None:
        editor = self.make_editor(ndisplay=2, cursor=(35.0, 30.0, 20.0))
        self.assertTrue(self.press(editor), "selecting must not also move the view")

    def test_a_miss_falls_through_so_shift_drag_can_pan(self) -> None:
        """Swallowing every shift press made panning impossible."""

        editor = self.make_editor(ndisplay=2, cursor=(35.0, 30.0, 9000.0))
        self.assertFalse(
            self.press(editor),
            "an empty space shift drag has to reach Napari to pan",
        )
        self.assertEqual(editor.diagnostic_selection(), [])

    def test_a_miss_says_nothing_since_it_is_a_pan(self) -> None:
        editor = self.make_editor(ndisplay=2, cursor=(35.0, 30.0, 9000.0))
        messages: list[str] = []
        with patch.object(
            type(editor),
            "_show_rotation_mode_feedback",
            lambda self, text, duration: messages.append(text),
        ):
            self.press(editor)
        self.assertEqual(messages, [])

    def test_missing_cursor_position_is_explained(self) -> None:
        editor = self.make_editor(ndisplay=2, cursor=None)
        index, reason = editor._diagnostic_cell_under_cursor()
        self.assertIsNone(index)
        self.assertIn("cursor", reason)

    def test_no_cells_yet_is_explained(self) -> None:
        editor = self.make_editor(ndisplay=2)
        editor.cells = []
        index, reason = editor._diagnostic_cell_under_cursor()
        self.assertIsNone(index)
        self.assertIn("no cells", reason)

    def test_3d_uses_the_view_ray_not_the_cursor_depth(self) -> None:
        """In 3D the cursor is somewhere along the ray, never on the cell."""

        # Looking down +z in world. Cursor is far from the cell in depth but
        # lined up with it across the ray, so the cell must still be picked.
        editor = self.make_editor(
            ndisplay=3,
            cursor=(-500.0, 30.0, 20.0),
            direction=(1.0, 0.0, 0.0),
        )
        index, reason = editor._diagnostic_cell_under_cursor()
        self.assertEqual(index, 0, reason)

    def test_3d_still_rejects_a_ray_that_misses_everything(self) -> None:
        editor = self.make_editor(
            ndisplay=3,
            cursor=(-500.0, 9000.0, 9000.0),
            direction=(1.0, 0.0, 0.0),
        )
        index, _reason = editor._diagnostic_cell_under_cursor()
        self.assertIsNone(index)


class ReportsInGeneratedFilesTests(unittest.TestCase):
    """Saved reports belong in the Home page table like any other output."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        patcher = patch.dict(
            os.environ, {"CELL_GENESIS_DIAGNOSTICS_DIR": self.temp_dir.name}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def save_one(self, *, frame=23, notes=2, dataset="CleanData pos0 2.45G"):
        report = DiagnosticReport(
            dataset_name=dataset,
            dataset_path="/vol/clean",
            frame_path=f"/vol/clean/t{frame:04d}.tif",
            frame_number=frame,
            frame_index=frame,
            config_path="/c/CellLumen_Best.yaml",
            config_name="CellLumen_Best.yaml",
            total_detected_cells=30,
            notes=[
                DiagnosticNote(f"observation {index}", [DiagnosticCell("c", index, 1.0, 2.0, 3.0)])
                for index in range(notes)
            ],
        )
        return save_report(report)

    def test_a_saved_report_shows_up_as_a_generated_file(self) -> None:
        from celluniverse_napari_app.runtime.output_storage import scan_diagnostic_reports

        target = self.save_one()
        records = scan_diagnostic_reports()

        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record.path, target)
        self.assertEqual(record.dataset, "CleanData pos0 2.45G")
        self.assertEqual(record.frame, "23")
        self.assertEqual(record.config_name, "CellLumen_Best.yaml")
        self.assertEqual(record.location, "Diagnostics")
        self.assertIn("2 labels", record.output_type)
        self.assertGreater(record.size_bytes, 0)

    def test_one_label_is_not_pluralised(self) -> None:
        from celluniverse_napari_app.runtime.output_storage import scan_diagnostic_reports

        self.save_one(notes=1)
        self.assertIn("1 label", scan_diagnostic_reports()[0].output_type)

    def test_reports_for_several_frames_are_listed_separately(self) -> None:
        from celluniverse_napari_app.runtime.output_storage import scan_diagnostic_reports

        self.save_one(frame=7)
        self.save_one(frame=23)
        frames = sorted(record.frame for record in scan_diagnostic_reports())
        self.assertEqual(frames, ["23", "7"])

    def test_an_unreadable_report_is_listed_rather_than_dropped(self) -> None:
        """A corrupt file must still be visible so it can be deleted."""

        from celluniverse_napari_app.runtime.output_storage import scan_diagnostic_reports

        Path(self.temp_dir.name, "broken.json").write_text("{not json", encoding="utf-8")
        records = scan_diagnostic_reports()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].output_type, "diagnostic")

    def test_no_reports_yet_is_not_an_error(self) -> None:
        from celluniverse_napari_app.runtime.output_storage import scan_diagnostic_reports

        self.assertEqual(scan_diagnostic_reports(), [])

    def test_deleting_a_report_removes_the_file(self) -> None:
        from celluniverse_napari_app.runtime.output_storage import (
            delete_stored_output,
            scan_diagnostic_reports,
        )

        target = self.save_one()
        delete_stored_output(scan_diagnostic_reports()[0])
        self.assertFalse(target.exists())


class LabelManagerTests(unittest.TestCase):
    """Edits happen on a copy, so cancelling really cancels."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def notes(self):
        return [
            DiagnosticNote(
                "Over split",
                [
                    DiagnosticCell("cell_1", 1, 1.0, 2.0, 3.0),
                    DiagnosticCell("cell_2", 2, 4.0, 5.0, 6.0),
                ],
            ),
            DiagnosticNote("Missed completely", [DiagnosticCell("cell_9", 9, 7.0, 8.0, 9.0)]),
        ]

    def manager(self, **kwargs):
        from celluniverse_napari_app.diagnostics.diagnostic_dialog import DiagnosticLabelManager

        dialog = DiagnosticLabelManager(self.notes(), parent=None, **kwargs)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_editing_text_never_touches_the_originals(self) -> None:
        source = self.notes()
        from celluniverse_napari_app.diagnostics.diagnostic_dialog import DiagnosticLabelManager

        dialog = DiagnosticLabelManager(source, parent=None)
        try:
            dialog.note_list.setCurrentRow(0)
            dialog.observation.setPlainText("rewritten")
            self.assertEqual(dialog.result_notes()[0].observation, "rewritten")
            self.assertEqual(source[0].observation, "Over split")
        finally:
            dialog.deleteLater()

    def test_every_label_is_listed_with_its_cell_count(self) -> None:
        dialog = self.manager()
        self.assertEqual(dialog.note_list.count(), 2)
        self.assertIn("2 cells", dialog.note_list.item(0).text())
        self.assertIn("1 cell", dialog.note_list.item(1).text())

    def test_selecting_a_label_lists_its_cells(self) -> None:
        dialog = self.manager()
        dialog.note_list.setCurrentRow(0)
        self.assertEqual(dialog.cell_list.count(), 2)
        self.assertIn("cell_1", dialog.cell_list.item(0).text())

    def test_removing_a_cell_leaves_the_rest(self) -> None:
        dialog = self.manager()
        dialog.note_list.setCurrentRow(0)
        dialog.cell_list.item(0).setSelected(True)
        dialog._remove_cells()
        remaining = [cell.name for cell in dialog.result_notes()[0].cells]
        self.assertEqual(remaining, ["cell_2"])

    def test_deleting_a_label_drops_only_that_one(self) -> None:
        dialog = self.manager()
        dialog.note_list.setCurrentRow(0)
        dialog._delete_note()
        self.assertEqual(len(dialog.result_notes()), 1)
        self.assertEqual(dialog.result_notes()[0].observation, "Missed completely")

    def test_attach_button_is_off_without_a_canvas_selection(self) -> None:
        dialog = self.manager()
        dialog.note_list.setCurrentRow(0)
        self.assertFalse(dialog.attach_button.isEnabled())

    def test_attach_emits_the_row_for_the_editor_to_apply(self) -> None:
        dialog = self.manager(selection_summary=["cell_7  ·  x 1  y 2  z 3"])
        seen: list[int] = []
        dialog.attachRequested.connect(seen.append)
        dialog.note_list.setCurrentRow(1)
        dialog._attach_selection()
        self.assertEqual(seen, [1])

    def test_deleting_every_label_is_safe(self) -> None:
        dialog = self.manager()
        dialog.note_list.setCurrentRow(0)
        dialog._delete_note()
        dialog._delete_note()
        self.assertEqual(dialog.result_notes(), [])
        self.assertFalse(dialog.observation.isEnabled())


class NoteColorTests(unittest.TestCase):
    def test_colors_are_stable_and_cycle(self) -> None:
        from celluniverse_napari_app.diagnostics.diagnostics import NOTE_COLORS, note_color

        self.assertEqual(note_color(0), note_color(0))
        self.assertNotEqual(note_color(0), note_color(1))
        self.assertEqual(note_color(len(NOTE_COLORS)), note_color(0))

    def test_every_color_is_a_hex_string(self) -> None:
        from celluniverse_napari_app.diagnostics.diagnostics import NOTE_COLORS

        for value in NOTE_COLORS:
            self.assertRegex(value, r"^#[0-9A-Fa-f]{6}$")


class ImportAndOverwriteTests(unittest.TestCase):
    """A saved report can be reopened, edited and written back over itself."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        patcher = patch.dict(
            os.environ, {"CELL_GENESIS_DIAGNOSTICS_DIR": self.temp_dir.name}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def make_editor(self):
        from celluniverse_napari_app.editor.initial_state_tool import (
            InitialStateBuilder,
            ManualCell,
        )

        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id="import")
        editor.cells = [
            ManualCell(
                name=f"t004_cell_{i:03d}",
                frame=4,
                category="auto",
                x=10.0 * i,
                y=20.0,
                z=5.0,
            )
            for i in range(5)
        ]
        self.addCleanup(editor.deleteLater)
        return editor

    def saved_report(self, **overrides):
        values = dict(
            dataset_name="C.elegans",
            dataset_path="/vol/ce",
            frame_path="/vol/ce/t004.tif",
            frame_number=4,
            frame_index=4,
            config_path="/c/v3.yaml",
            config_name="v3.yaml",
            total_detected_cells=5,
            notes=[
                DiagnosticNote(
                    "Over split",
                    [DiagnosticCell("t004_cell_002", 2, 20.0, 20.0, 5.0, "auto")],
                )
            ],
        )
        values.update(overrides)
        return save_report(DiagnosticReport(**values))

    def test_notes_survive_a_round_trip_through_the_file(self) -> None:
        from celluniverse_napari_app.diagnostics.diagnostics import notes_from_payload

        target = self.saved_report()
        notes = notes_from_payload(load_report(target))

        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0].observation, "Over split")
        self.assertEqual(notes[0].cells[0].name, "t004_cell_002")
        self.assertAlmostEqual(notes[0].cells[0].x, 20.0)

    def test_a_malformed_report_yields_no_notes_rather_than_raising(self) -> None:
        from celluniverse_napari_app.diagnostics.diagnostics import notes_from_payload

        self.assertEqual(notes_from_payload({"notes": [None, "junk", {}]})[0].cells, [])
        self.assertEqual(notes_from_payload({}), [])
        self.assertEqual(notes_from_payload(None), [])

    def test_editing_an_import_writes_back_over_the_same_file(self) -> None:
        target = self.saved_report()
        editor = self.make_editor()
        editor._diagnostic_notes = [DiagnosticNote("rewritten", [])]
        editor._diagnostic_report_path = target

        with patch.object(QtWidgets.QMessageBox, "information", return_value=None):
            written = editor.save_diagnostic_report()

        self.assertEqual(written, target)
        self.assertEqual(len(list(Path(self.temp_dir.name).glob("*.json"))), 1)
        self.assertEqual(load_report(target)["notes"][0]["observation"], "rewritten")

    def test_without_an_import_saving_uses_the_generated_name(self) -> None:
        editor = self.make_editor()
        editor._diagnostic_notes = [DiagnosticNote("fresh", [])]
        self.assertIsNone(editor._diagnostic_report_path)

        with patch.object(QtWidgets.QMessageBox, "information", return_value=None):
            written = editor.save_diagnostic_report()

        self.assertIsNotNone(written)
        self.assertTrue(written.name.endswith(".json"))

    def test_cell_numbers_read_the_way_a_model_refers_to_them(self) -> None:
        from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder

        short = InitialStateBuilder._short_cell_number
        self.assertEqual(short("t004_cell_029"), "29")
        self.assertEqual(short("cell_060"), "60")
        self.assertEqual(short("weird name"), "weird name")


class NumberAndColourTests(unittest.TestCase):
    """Numbers must appear for imported labels, and colours must beat viridis."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

    def make_editor(self, *, with_cells: bool):
        from types import SimpleNamespace

        from celluniverse_napari_app.editor.initial_state_tool import (
            InitialStateBuilder,
            ManualCell,
        )

        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id="numbers")
        editor.cells = (
            [
                ManualCell(
                    name=f"t004_cell_{i:03d}",
                    frame=4,
                    category="auto",
                    x=10.0 * i,
                    y=20.0,
                    z=5.0,
                )
                for i in range(3)
            ]
            if with_cells
            else []
        )
        captured: dict = {}

        class Recorder:
            layers: dict = {}

            def add_points(self, data, **kwargs):
                captured["data"] = data
                captured["kwargs"] = kwargs
                raise TypeError("stop after capturing")

        viewer = Recorder()
        viewer.layers = {}
        viewer.dims = SimpleNamespace(ndisplay=3)
        editor.napari_viewer = viewer
        self.addCleanup(editor.deleteLater)
        return editor, captured

    def test_numbers_appear_for_an_imported_report_with_no_detections(self) -> None:
        """The exact regression: importing without a live run showed no numbers."""

        editor, captured = self.make_editor(with_cells=False)
        editor._diagnostic_notes = [
            DiagnosticNote(
                "Over split",
                [
                    DiagnosticCell("t004_cell_060", 60, 353.0, 263.0, 8.0),
                    DiagnosticCell("t004_cell_045", 45, 300.0, 250.0, 8.0),
                ],
            )
        ]
        editor._diagnostic_mode = True
        editor._sync_diagnostic_number_layer()

        self.assertIn("kwargs", captured, "the number layer was never built")
        self.assertEqual(captured["kwargs"]["features"]["label"], ["60", "45"])

    def test_live_cells_and_label_cells_are_merged_without_duplicates(self) -> None:
        editor, captured = self.make_editor(with_cells=True)
        editor._diagnostic_notes = [
            DiagnosticNote(
                "Over split",
                [
                    DiagnosticCell("t004_cell_001", 1, 10.0, 20.0, 5.0),
                    DiagnosticCell("t004_cell_099", 99, 999.0, 20.0, 5.0),
                ],
            )
        ]
        editor._diagnostic_mode = True
        editor._sync_diagnostic_number_layer()

        labels = captured["kwargs"]["features"]["label"]
        self.assertEqual(labels, ["0", "01", "02", "99"])
        self.assertEqual(len(labels), len(set(labels)), "no cell numbered twice")

    def test_labelled_cells_are_filled_not_hollow(self) -> None:
        editor, captured = self.make_editor(with_cells=False)
        editor._diagnostic_notes = [
            DiagnosticNote("Over split", [DiagnosticCell("c", 0, 1.0, 2.0, 3.0)])
        ]
        editor._sync_diagnostic_labelled_layer()

        face = captured["kwargs"]["face_color"]
        self.assertNotEqual(face, "transparent")
        self.assertEqual(face, ["#FF2D95"])

    def test_palette_avoids_every_viridis_hue(self) -> None:
        """Viridis is purple, blue, teal, green, yellow. Stay out of all of it."""

        from celluniverse_napari_app.diagnostics.diagnostics import NOTE_COLORS

        for value in NOTE_COLORS:
            colour = QtGui.QColor(value)
            hue = colour.hue()
            if colour.saturation() < 30:
                continue  # white is deliberate, it beats the dark end
            self.assertFalse(
                60 <= hue <= 290,
                f"{value} sits inside the viridis range at hue {hue}",
            )

    def test_neighbouring_labels_never_share_a_colour(self) -> None:
        from celluniverse_napari_app.diagnostics.diagnostics import NOTE_COLORS, note_color

        for index in range(len(NOTE_COLORS) * 2):
            self.assertNotEqual(note_color(index), note_color(index + 1))


class MultiFileImportTests(unittest.TestCase):
    """A report and the fine shape result it belongs to open together."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.addCleanup(self.temp_dir.cleanup)
        patcher = patch.dict(
            os.environ, {"CELL_GENESIS_DIAGNOSTICS_DIR": str(self.root / "diag")}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_editor(self):
        from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder

        settings = QtCore.QSettings(str(self.root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id="multi")
        self.addCleanup(editor.deleteLater)
        return editor

    def write_managed_result(self, *, source_tiff: Path, frame: int = 4) -> Path:
        folder = self.root / "managed_result"
        (folder / "fine_shape" / "run").mkdir(parents=True, exist_ok=True)
        (folder / "result.json").write_text(
            json.dumps(
                {
                    "dataset": "MDA231",
                    "frame": frame,
                    "output_type": "fine_shape",
                    "source_tiff": str(source_tiff),
                }
            ),
            encoding="utf-8",
        )
        (folder / "fine_shape" / "run" / "instance_labels.tif").write_bytes(b"not a real tif")
        return folder

    def test_a_missing_source_tiff_is_reported_not_ignored(self) -> None:
        editor = self.make_editor()
        folder = self.write_managed_result(source_tiff=self.root / "gone" / "t004.tif")

        with patch.object(QtWidgets.QMessageBox, "warning", return_value=None) as warned:
            self.assertFalse(editor.import_generated_files([folder]))
        self.assertTrue(warned.called)

    def test_files_with_no_source_at_all_say_so(self) -> None:
        editor = self.make_editor()
        stray = self.root / "stray.json"
        stray.write_text(json.dumps({"notes": []}), encoding="utf-8")

        with patch.object(QtWidgets.QMessageBox, "warning", return_value=None) as warned:
            self.assertFalse(editor.import_generated_files([stray]))
        self.assertTrue(warned.called)

    def test_a_report_and_a_result_are_read_as_one_frame(self) -> None:
        """Both kinds carry the TIFF, so selecting both is the normal case."""

        editor = self.make_editor()
        tiff = self.root / "seq" / "t004.tif"
        tiff.parent.mkdir(parents=True, exist_ok=True)
        tiff.write_bytes(b"placeholder")
        folder = self.write_managed_result(source_tiff=tiff)
        report = save_report(
            DiagnosticReport(
                dataset_name="MDA231",
                frame_path=str(tiff),
                frame_number=4,
                frame_index=4,
                config_name="v3.yaml",
                notes=[DiagnosticNote("Over split", [DiagnosticCell("c", 0, 1.0, 2.0, 3.0)])],
            )
        )

        opened: list = []
        with patch.object(
            type(editor), "_open_imported_source", lambda self, t, i: opened.append((t, i)) or True
        ), patch.object(
            type(editor), "_load_fine_topology_layer", lambda self, m: None
        ), patch.object(
            QtWidgets.QMessageBox, "information", return_value=None
        ):
            self.assertTrue(editor.import_generated_files([report, folder]))

        self.assertEqual(len(opened), 1, "one frame opened, not one per file")
        self.assertEqual(opened[0][1], 4)
        self.assertEqual(len(editor._diagnostic_notes), 1)
        self.assertEqual(editor._diagnostic_report_path, report)

    def test_report_saves_every_detection_and_points_at_the_mask(self) -> None:
        from celluniverse_napari_app.editor.initial_state_tool import ManualCell

        editor = self.make_editor()
        editor.cells = [
            ManualCell(name="c0", frame=4, category="auto", x=1.0, y=2.0, z=3.0, a=9.0),
            ManualCell(name="c1", frame=4, category="auto", x=4.0, y=5.0, z=6.0),
        ]
        editor._fine_topology_mask_path = Path("/vol/masks/instance_labels.tif")
        editor._diagnostic_notes = [DiagnosticNote("Over split", [])]

        report = editor._build_diagnostic_report()

        self.assertEqual(len(report.detections), 2, "every detection, not just labelled")
        self.assertEqual(report.detections[0]["name"], "c0")
        self.assertAlmostEqual(report.detections[0]["a"], 9.0)
        self.assertEqual(
            report.artifacts["fine_shape_mask"], "/vol/masks/instance_labels.tif"
        )
        self.assertIn("detections", report.as_dict())
        self.assertIn("artifacts", report.as_dict()["reading_guide"] and report.as_dict())


class DiagnosticDisplayRowTests(unittest.TestCase):
    """Centers and numbers get their own controls in diagnostic mode.

    The spheres were a fixed size and fully opaque, so they buried the very
    numbers they sit beside and nothing could be done about it.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

    def make_editor(self):
        from types import SimpleNamespace

        from celluniverse_napari_app.editor.initial_state_tool import (
            DIAGNOSTIC_LABELLED_LAYER_NAME,
            InitialStateBuilder,
            ManualCell,
        )

        root = Path(self.temp_dir.name)
        settings = QtCore.QSettings(str(root / "s.ini"), QtCore.QSettings.IniFormat)
        editor = InitialStateBuilder(settings=settings, workspace_id="rows")
        editor.cells = [
            ManualCell(name=f"t_cell_{i:03d}", frame=1, category="mature", x=1.0 * i, y=2.0, z=3.0)
            for i in range(3)
        ]

        class Layer:
            def __init__(self):
                self.opacity = 1.0
                self.visible = True
                self.size = 0.0

        class Layers(dict):
            pass

        layers = Layers()
        layers[DIAGNOSTIC_LABELLED_LAYER_NAME] = Layer()
        viewer = SimpleNamespace(layers=layers, dims=SimpleNamespace(ndisplay=3))
        editor.napari_viewer = viewer
        self.addCleanup(editor.deleteLater)
        return editor, layers[DIAGNOSTIC_LABELLED_LAYER_NAME]

    def test_rows_appear_only_in_diagnostic_mode(self) -> None:
        editor, _layer = self.make_editor()
        self.assertTrue(editor.diagnostic_only_widgets)
        editor._sync_diagnostic_only_controls()
        self.assertTrue(all(not w.isVisible() for w in editor.diagnostic_only_widgets))

    def test_center_opacity_slider_reaches_the_markers(self) -> None:
        editor, layer = self.make_editor()
        editor.set_diagnostic_center_opacity(35)
        self.assertAlmostEqual(float(layer.opacity), 0.35, places=3)

    def test_turning_centers_off_hides_them(self) -> None:
        editor, layer = self.make_editor()
        editor.diagnostic_center_visibility_button.setChecked(False)
        editor.toggle_diagnostic_centers()
        self.assertFalse(layer.visible)

    def test_center_size_row_drives_every_marker(self) -> None:
        """One slider owns all the center types while diagnosing."""

        editor, layer = self.make_editor()
        editor.center_point_size.setValue(4)
        small = editor._diagnostic_center_marker_size()
        editor.center_point_size.setValue(12)
        large = editor._diagnostic_center_marker_size()
        self.assertGreater(large, small)

        editor._apply_diagnostic_center_style()
        self.assertAlmostEqual(float(layer.size), large, places=3)

    def capture_number_layer(self, editor) -> dict:
        """Kwargs of the first add_points attempt, before any fallback."""

        captured: dict = {}

        def add_points(data, **kwargs):
            if not captured:
                captured.update(kwargs)
            raise TypeError("captured")

        previous = getattr(editor.napari_viewer, "add_points", None)
        editor.napari_viewer.add_points = add_points
        try:
            editor._sync_diagnostic_number_layer()
        finally:
            # Leaving the raising stub in place made the next slider move
            # explode somewhere unrelated, which is noise, not a finding.
            if previous is None:
                del editor.napari_viewer.add_points
            else:
                editor.napari_viewer.add_points = previous
        return captured

    def test_number_slider_changes_opacity_not_size(self) -> None:
        """It was wired to size, so reaching for opacity did nothing."""

        editor, _layer = self.make_editor()
        editor._diagnostic_mode = True
        editor.set_diagnostic_number_opacity(30)
        self.assertAlmostEqual(
            float(self.capture_number_layer(editor)["opacity"]), 0.30, places=3
        )

    def test_the_number_holds_one_size_against_the_cells(self) -> None:
        """Half the fix. The other half is the sphere, tested below.

        scaling makes napari divide the font by scale_factor, which
        _vispy/canvas.py sets to 1 / camera.zoom, so the digits keep one size
        in world space instead of one size in pixels.
        """

        editor, _layer = self.make_editor()
        editor._diagnostic_mode = True
        text = self.capture_number_layer(editor)["text"]
        self.assertTrue(text["scaling"])

        from napari.layers.utils.text_manager import TextManager

        manager = TextManager(**text)
        self.assertAlmostEqual(
            manager._get_scaled_size(1 / 4.0),
            manager._get_scaled_size(1 / 1.0) * 4.0,
            places=5,
        )

    def test_the_sphere_is_a_mesh_because_points_hit_a_hard_ceiling(self) -> None:
        """The root cause of every round of this, finally measured.

        Napari draws Points as GL point sprites, and this machine reports
        GL_ALIASED_POINT_SIZE_RANGE = (1, 64): a dot stops growing at 64
        device pixels whatever size or zoom asks for. Rendering confirmed it,
        a marker of size 10 measured 40px at zoom 2 and 62px at zoom 8 where
        160px was due. The number is glyph geometry with no such ceiling, so
        past that zoom the digits simply outran the sphere, and no scaling
        mode could have fixed it. Triangles have no cap.
        """

        editor, _layer = self.make_editor()
        editor._diagnostic_mode = True
        captured: dict = {}

        def add_surface(data, **kwargs):
            captured["data"] = data
            captured["kwargs"] = kwargs

        editor.napari_viewer.add_surface = add_surface
        editor._sync_diagnostic_sphere_layer()

        vertices, faces = captured["data"]
        self.assertEqual(vertices.shape[1], 3)
        self.assertEqual(faces.shape[1], 3)
        # One sphere per cell, and the editor was given three.
        self.assertEqual(len(vertices), 3 * 66)
        self.assertEqual(len(faces), 3 * 128)
        self.assertEqual(len(captured["kwargs"]["vertex_colors"]), len(vertices))

    def test_the_unit_sphere_is_actually_a_sphere(self) -> None:
        from celluniverse_napari_app.editor.initial_state_tool import unit_sphere_mesh

        verts, faces = unit_sphere_mesh(2)
        radii = np.linalg.norm(verts, axis=1)
        self.assertTrue(np.allclose(radii, 1.0))
        self.assertEqual(faces.shape, (128, 3))
        self.assertLess(faces.max(), len(verts))

    def test_the_sphere_radius_undoes_the_z_stretch(self) -> None:
        """Otherwise the layer scale turns every sphere into a tall egg."""

        editor, _layer = self.make_editor()
        editor._diagnostic_mode = True
        editor._layer_scale = lambda: (7.0, 1.0, 1.0)
        captured: dict = {}
        editor.napari_viewer.add_surface = lambda data, **kw: captured.update(data=data)
        editor._sync_diagnostic_sphere_layer()

        first = captured["data"][0][:66]
        spread = first.max(axis=0) - first.min(axis=0)
        # Z is divided by 7 in data space so it comes out round in world space.
        self.assertAlmostEqual(spread[0] * 7.0, spread[2], places=3)

    def test_the_flat_dots_step_aside_for_the_mesh(self) -> None:
        """The small ring that kept showing up inside the sphere.

        Hiding the layer in _apply_diagnostic_center_style was not enough.
        _style_high_priority_point_layer runs from several redraw paths after
        it and set visible back to True, and forced opacity to 1.0 on the way
        past, so the dot returned every redraw. The gate belongs in the one
        function that writes visible for these layers.
        """

        from types import SimpleNamespace

        from celluniverse_napari_app.editor.initial_state_tool import (
            GALLERY_CELLS_CENTER_LAYER_NAME,
            MANUAL_CENTER_LAYER_NAME,
        )

        editor, _layer = self.make_editor()
        for name in (MANUAL_CENTER_LAYER_NAME, GALLERY_CELLS_CENTER_LAYER_NAME):
            for diagnostic, expected in ((True, False), (False, True)):
                editor._diagnostic_mode = diagnostic
                dot = SimpleNamespace(name=name, visible=not expected, opacity=0.0,
                                      blending="")
                editor._style_high_priority_point_layer(dot)
                self.assertEqual(
                    dot.visible, expected, f"{name} diagnostic={diagnostic}"
                )

    def test_the_number_layer_draws_no_dot_of_its_own(self) -> None:
        editor, _layer = self.make_editor()
        editor._diagnostic_mode = True
        captured = self.capture_number_layer(editor)
        self.assertEqual(captured["border_width"], 0.0)
        self.assertEqual(captured["border_color"], "transparent")

    def test_spheres_survive_a_viewer_with_no_add_surface(self) -> None:
        editor, _layer = self.make_editor()
        editor._diagnostic_mode = True
        editor._sync_diagnostic_sphere_layer()

    def test_center_size_no_longer_moves_the_numbers(self) -> None:
        editor, _layer = self.make_editor()
        editor._diagnostic_mode = True
        editor.center_point_size.setValue(4)
        small = self.capture_number_layer(editor)["text"]["size"]
        editor.center_point_size.setValue(20)
        large = self.capture_number_layer(editor)["text"]["size"]
        self.assertEqual(small, large)

    def test_the_number_size_row_is_what_moves_them(self) -> None:
        editor, _layer = self.make_editor()
        editor._diagnostic_mode = True
        # emit=True is the drag path: the slider only fires when a person
        # moves it, so a silent setValue would not exercise the wiring.
        editor.diagnostic_number_scale_slider.setValue(5, emit=True)
        small = self.capture_number_layer(editor)["text"]["size"]
        editor.diagnostic_number_scale_slider.setValue(30, emit=True)
        large = self.capture_number_layer(editor)["text"]["size"]
        self.assertGreater(large, small)

    def test_center_size_still_moves_the_spheres(self) -> None:
        editor, _layer = self.make_editor()
        editor.center_point_size.setValue(4)
        small = editor._diagnostic_center_marker_size()
        editor.center_point_size.setValue(20)
        self.assertGreater(editor._diagnostic_center_marker_size(), small)

    def test_the_default_sphere_encloses_the_default_number(self) -> None:
        """Out of the box the circle has to frame the digits, not clip them.

        Measured off rendered pixels, not derived. A 2 digit label came out
        4.47 by 3.02 times size x zoom, a diagonal of 5.39, while a sphere of
        diameter D spans 2 x D x zoom. So D has to clear 5.39 / 2 = 2.70
        number sizes, and the shipped defaults are held above that.
        """

        editor, _layer = self.make_editor()
        ratio = editor._diagnostic_center_marker_size() / editor._diagnostic_number_size
        self.assertGreaterEqual(ratio, 2.7)

    def test_center_size_reaches_far_enough_to_wrap_a_big_number(self) -> None:
        """10 was the ceiling and could not wrap even the smallest number."""

        editor, _layer = self.make_editor()
        editor.center_point_size.setValue(editor.center_point_size.maximum())
        biggest_number = 24.0
        self.assertGreaterEqual(
            editor._diagnostic_center_marker_size() / biggest_number, 2.7
        )

    def test_spheres_start_half_solid_so_the_number_reads(self) -> None:
        editor, _layer = self.make_editor()
        self.assertAlmostEqual(editor._diagnostic_center_opacity, 0.5, places=3)

    def test_padding_zero_is_dropped_from_the_number(self) -> None:
        from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder

        short = InitialStateBuilder._short_cell_number
        self.assertEqual(short("t004_cell_003"), "03")
        self.assertEqual(short("t004_cell_029"), "29")
        self.assertEqual(short("t004_cell_000"), "0")
        # Past 99 there is no padding to drop, so nothing is touched.
        self.assertEqual(short("t004_cell_103"), "103")
        self.assertEqual(short("t004_cell_12"), "12")

    def test_numbers_sit_on_the_center_and_ignore_depth(self) -> None:
        """Offset text sat inside the model and was hidden by it."""

        editor, _layer = self.make_editor()
        editor._diagnostic_mode = True
        captured = self.capture_number_layer(editor)
        self.assertEqual(captured["text"]["anchor"], "center")
        self.assertNotIn("translation", captured["text"])
        self.assertEqual(captured["blending"], "translucent_no_depth")

    def test_center_size_row_refreshes_the_diagnostic_layers(self) -> None:
        """Dragging it used to leave a diagnostic frame untouched."""

        editor, layer = self.make_editor()
        editor._diagnostic_mode = True
        touched: list = []
        editor._apply_diagnostic_center_style = lambda: touched.append("centers")
        editor._sync_diagnostic_number_layer = lambda: touched.append("numbers")

        editor._apply_center_point_style_to_layers()

        self.assertIn("centers", touched)
        self.assertIn("numbers", touched)

    def test_numbers_can_be_switched_off_on_their_own(self) -> None:
        editor, _layer = self.make_editor()
        editor._diagnostic_mode = True
        editor.diagnostic_number_visibility_button.setChecked(False)
        editor.toggle_diagnostic_numbers()

        called: list = []
        editor.napari_viewer.add_points = lambda *a, **k: called.append(1)
        editor._sync_diagnostic_number_layer()
        self.assertEqual(called, [], "numbers off must not build the layer")
