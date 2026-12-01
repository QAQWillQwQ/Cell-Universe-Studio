from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.app.local_app import HOME_LAYOUT_SETTING, HomePage
from celluniverse_napari_app.runtime.output_storage import (
    MANIFEST_NAME,
    OUTPUT_ROOT_ENV,
    RESULTS_FOLDER_NAME,
    create_transient_result,
    discard_result,
    delete_stored_output,
    persist_result,
    result_basename,
    scan_outputs,
)


class OutputStorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings = QtCore.QSettings(
            str(self.root / "settings.ini"),
            QtCore.QSettings.IniFormat,
        )
        self.settings.setValue(HOME_LAYOUT_SETTING, "classic")
        self.env = patch.dict(
            os.environ,
            {
                OUTPUT_ROOT_ENV: str(self.root / "user_files"),
                "CELL_GENESIS_AUTO_CACHE_DIR": str(self.root / "cache"),
            },
        )
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.temp.cleanup()

    def _pending(self, *, output_type: str = "fine_shape"):
        pending = create_transient_result(
            workspace_id="main",
            dataset="A549 Lung Cancer",
            frame=42,
            output_type=output_type,
            config_name="FineTopology v3.yaml",
            source_tiff=self.root / "dataset" / "t042.tif",
        )
        (pending.path / "result.csv").write_text("x,y,z\n1,2,3\n", encoding="utf-8")
        return pending

    def test_result_name_contains_dataset_frame_type_and_yaml(self) -> None:
        name = result_basename(
            "A549 Lung Cancer",
            42,
            "fine_shape",
            "FineTopology v3.yaml",
        )
        self.assertEqual(
            name,
            "A549_Lung_Cancer__f0042__fine_shape__FineTopology_v3.yaml",
        )

    def test_temporary_result_moves_to_managed_folder_with_manifest(self) -> None:
        pending = self._pending()
        old_path = pending.path

        destination = persist_result(pending, self.settings)

        self.assertFalse(old_path.exists())
        self.assertEqual(destination.parent.name, RESULTS_FOLDER_NAME)
        self.assertIn("A549_Lung_Cancer__f0042__fine_shape", destination.name)
        manifest = json.loads((destination / MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(manifest["dataset"], "A549_Lung_Cancer")
        self.assertEqual(manifest["frame"], 42)
        self.assertEqual(manifest["output_type"], "fine_shape")
        with patch(
            "celluniverse_napari_app.runtime.output_storage.legacy_output_root",
            return_value=self.root / "missing_legacy",
        ):
            self.assertEqual(len(scan_outputs(self.settings)), 1)

    def test_discard_removes_only_transient_result(self) -> None:
        pending = self._pending(output_type="cell_lumen")
        sibling = pending.path.parent / "do_not_delete"
        sibling.mkdir()

        discard_result(pending)

        self.assertFalse(pending.path.exists())
        self.assertTrue(sibling.is_dir())

    def test_home_storage_panel_lists_saved_result(self) -> None:
        destination = persist_result(self._pending(), self.settings)
        with patch(
            "celluniverse_napari_app.runtime.output_storage.legacy_output_root",
            return_value=self.root / "missing_legacy",
        ):
            page = HomePage(lambda _key: None, self.settings)
            self._show_home(page)
            self._wait_for_storage(page)

        self.assertEqual(page.storage_table.topLevelItemCount(), 1)
        item = page.storage_table.topLevelItem(0)
        self.assertEqual(item.data(0, QtCore.Qt.UserRole), str(destination))
        self.assertIn("1 saved result", page.storage_summary.text())
        page.deleteLater()

    def test_home_layout_switch_keeps_file_selection_and_original_actions(self):
        self.settings.remove(HOME_LAYOUT_SETTING)
        destination = persist_result(self._pending(), self.settings)
        opened = []
        page = HomePage(opened.append, self.settings)
        menu = QtWidgets.QMenu()
        page.install_layout_menu(menu)
        choices = {action.data(): action for action in menu.actions()[0].menu().actions()}
        with patch("celluniverse_napari_app.runtime.output_storage.legacy_output_root",
                   return_value=self.root / "missing_legacy"), patch(
                   "celluniverse_napari_app.runtime.output_storage.scan_diagnostic_reports", return_value=[]):
            records = scan_outputs(self.settings)
        with patch("celluniverse_napari_app.app.local_app.scan_outputs", return_value=records) as scan:
            self._show_home(page)
            self.assertTrue(choices["layered"].isChecked())
            self.assertTrue(page.layered_card.isVisible())
            self.assertEqual(scan.call_count, 0)
            self.assertFalse(page.property("animatedBackdropEnabled"))

            self.assertEqual(page.layered_card.geometry(), page.rect())
            self.assertFalse(any(b.text() == "Generated files" for b in page.findChildren(QtWidgets.QPushButton)))
            choices["classic"].trigger()
            self.app.processEvents()
            self.app.processEvents()
            self._wait_for_storage(page)
            table = page.storage_table
            self.assertEqual(table.topLevelItemCount(), 1)
            self.assertEqual(table.topLevelItem(0).data(0, QtCore.Qt.UserRole), str(destination))
            table.topLevelItem(0).setSelected(True)
            choices["layered"].trigger()
            self.assertTrue(page.layered_card.isVisible())
            self.assertEqual(page.home_layout, "layered")

            choices["classic"].trigger()
            self.assertTrue(table.isVisible())
            self.assertTrue(page.property("animatedBackdropEnabled"))
            self.assertTrue(page.open_selected_output_button.isEnabled())
            self.assertEqual(page.findChildren(QtWidgets.QTreeWidget), [table])
            for button in page._classic_header.findChildren(QtWidgets.QPushButton):
                self.assertTrue(button.isVisible())
                button.click()
            self.assertEqual(opened, ["initializer", "monitor", "video"])
            self.assertEqual(scan.call_count, 1)
        reopened = HomePage(opened.append, QtCore.QSettings(self.settings.fileName(), QtCore.QSettings.IniFormat))
        self.assertEqual(reopened.home_layout, "classic")
        self.assertIsNone(reopened.layered_card)
        choices["layered"].trigger()
        self.assertTrue(page.layered_card.isVisible())
        self.assertEqual(self.settings.value(HOME_LAYOUT_SETTING), "layered")
        page.close()
        reopened.close()

    def _wait_for_storage(self, page):
        deadline = time.monotonic() + 3
        while page._storage_scan is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.002)
        self.assertIsNone(page._storage_scan)

    def _show_home(self, page):
        page.resize(900, 600)
        page.show()
        self.app.processEvents()  # First paint schedules the refresh.
        self.app.processEvents()

    def test_hidden_home_defers_scan_and_defers_results_when_user_navigates_away(self):
        page = HomePage(lambda _key: None, self.settings)
        entered, release = threading.Event(), threading.Event()

        def scan(*, root):
            entered.set()
            release.wait(2)
            return []

        with patch("celluniverse_napari_app.app.local_app.scan_outputs", side_effect=scan) as worker:
            page.refresh_storage(force=False)
            self.app.processEvents()
            self.assertEqual(worker.call_count, 0)
            self._show_home(page)
            try:
                self.assertTrue(entered.wait(1))
                page.hide()
            finally:
                release.set()
            self._wait_for_storage(page)
            self.assertEqual(page.storage_table.topLevelItemCount(), 0)
            self._show_home(page)
            self.assertEqual(page.storage_table.topLevelItemCount(), 1)
            self.assertEqual(worker.call_count, 1)
        page.close()

    def test_home_scan_keeps_ui_responsive_and_only_shows_latest_folder(self):
        page = HomePage(lambda _key: None, self.settings)
        persist_result(self._pending(), self.settings)
        with patch("celluniverse_napari_app.runtime.output_storage.legacy_output_root",
                   return_value=self.root / "missing_legacy"), patch(
                   "celluniverse_napari_app.runtime.output_storage.scan_diagnostic_reports",
                   return_value=[]):
            self._show_home(page)
            self._wait_for_storage(page)
        page.storage_table.topLevelItem(0).setSelected(True)
        self.assertTrue(page.delete_selected_output_button.isEnabled())
        entered, release = threading.Event(), threading.Event()
        roots = []
        threads = []

        def scan(*, root):
            roots.append(root)
            threads.append(threading.get_ident())
            if len(roots) == 1:
                entered.set()
                release.wait(2)
                raise OSError("Old folder unavailable")
            return []

        with patch("celluniverse_napari_app.app.local_app.scan_outputs", side_effect=scan):
            page.refresh_storage()
            try:
                self.assertTrue(entered.wait(1))
                self.assertFalse(release.is_set())
                page.refresh_storage(force=False)
                self.assertEqual(len(roots), 1)
                other = self.root / "another output"
                os.environ[OUTPUT_ROOT_ENV] = str(other)
                page.refresh_storage()
                self.assertEqual(page.storage_table.topLevelItemCount(), 0)
                self.assertFalse(page.delete_selected_output_button.isEnabled())
                page.refresh_storage()
            finally:
                release.set()
            self._wait_for_storage(page)
            page.refresh_storage(force=False)
            self.assertIsNone(page._storage_scan)
        self.assertEqual(roots, [self.root / "user_files", other])
        self.assertNotIn(threading.get_ident(), threads)
        self.assertEqual(page.storage_path.text(), str(other))
        self.assertIn("0 saved results", page.storage_summary.text())
        page.deleteLater()

    def test_home_can_retry_storage_read_error(self):
        page = HomePage(lambda _key: None, self.settings)
        with patch("celluniverse_napari_app.app.local_app.scan_outputs",
                   side_effect=[OSError("Drive unavailable"), []]):
            self._show_home(page)
            self._wait_for_storage(page)
            self.assertIn("Drive unavailable", page.storage_summary.text())
            page.refresh_storage(force=False)
            self._wait_for_storage(page)
        self.assertIn("0 saved results", page.storage_summary.text())
        page.deleteLater()

    def test_legacy_csv_and_matching_fine_shape_are_one_deletable_result(self) -> None:
        legacy = self.root / "legacy"
        legacy.mkdir()
        csv_path = legacy / "CellLumen_auto_detect_t035_035.csv"
        csv_path.write_text("x,y,z\n", encoding="utf-8")
        fine_shape = legacy / "fine_shape" / csv_path.stem
        fine_shape.mkdir(parents=True)
        (fine_shape / "instance_labels.tif").write_bytes(b"labels")

        with patch(
            "celluniverse_napari_app.runtime.output_storage.legacy_output_root",
            return_value=legacy,
        ):
            records = scan_outputs(self.settings)

        legacy_records = [record for record in records if record.location == "Legacy"]
        self.assertEqual(len(legacy_records), 1)
        self.assertEqual(legacy_records[0].frame, "35")
        self.assertEqual(legacy_records[0].output_type, "fine_shape")
        self.assertEqual(legacy_records[0].related_paths, (fine_shape,))
        delete_stored_output(legacy_records[0])
        self.assertFalse(csv_path.exists())
        self.assertFalse(fine_shape.exists())


if __name__ == "__main__":
    unittest.main()
