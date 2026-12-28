from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from celluniverse_napari_app.editor.algorithm_review import (
    AlgorithmReviewWindow, prepare_review_draft, review_tiff_paths,
)


class ReviewDraftTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.tiffs = self.root / "raw"
        self.tiffs.mkdir()
        self.csv = self.root / "candidate.csv"
        self.original = b"file,name,x,y,z\nt002.tif,cellA,2,3,4\n"
        self.csv.write_bytes(self.original)
        self.request = dict(request_id="review_002", session_dir=str(self.root),
            frame=2, draft_csv=str(self.csv), input_dir=str(self.tiffs),
            issues=[dict(cell_ids=["cellA"], reason="ambiguous")])

    def tearDown(self):
        self.temp.cleanup()

    def test_tree_buttons_retry_after_failures_and_reopen_before_deferred_deletion(self):
        from PyQt5 import QtCore, QtTest, QtWidgets
        from celluniverse_napari_app.editor import initial_state_tool

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        owner = QtWidgets.QWidget()
        owner._initializer_windows = set()
        with patch.object(QtCore.QThreadPool, "globalInstance"):
            review = AlgorithmReviewWindow(owner, self.request)
        editor = review.builder
        editor._close_approved = True
        review.tree_button.setEnabled(True)
        try:
            with patch("sys.excepthook") as uncaught, \
                    patch.object(initial_state_tool, "record_exception") as logged, \
                    patch.object(QtWidgets.QMessageBox, "warning") as warning:
                # A direct open_lineage_tree() call would miss Qt's checked argument.
                with patch.object(editor, "open_lineage_tree", side_effect=ValueError("busy")) as open_tree:
                    for button in (editor.lineage_tree_button, review.tree_button):
                        QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
                        open_tree.assert_called_with()
                self.assertEqual(warning.call_count, 2)
                self.assertEqual(logged.call_count, 2)
                editor.lineage_tree_button.click()
                tree = editor._lineage_tree_window
                self.assertTrue(tree.isVisible())
                review.tree_button.click()
                self.assertIs(editor._lineage_tree_window, tree)
                tree.showMinimized()
                editor.lineage_tree_button.click()
                self.assertFalse(tree.isMinimized())
                tree.close()
                review.tree_button.click()
                replacement = editor._lineage_tree_window
                self.assertIsNot(replacement, tree)
                app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
                self.assertIs(editor._lineage_tree_window, replacement)
                self.assertTrue(replacement.isVisible())
                self.assertEqual(warning.call_count, 2)
                uncaught.assert_not_called()
        finally:
            review.close()
            owner.deleteLater()
            app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def test_copy_keeps_algorithm_source_immutable_and_revision_separate(self):
        first = prepare_review_draft(self.request)
        second = prepare_review_draft(self.request)
        self.assertNotEqual(first.folder, second.folder)
        self.assertEqual(first.suspect_ids, frozenset({"cellA"}))
        self.assertEqual(first.draft.read_bytes(), self.original)
        first.draft.write_text("edited")
        self.assertEqual(self.csv.read_bytes(), self.original)
        self.assertEqual(second.draft.read_bytes(), self.original)
        self.assertEqual(first.source_sha256, hashlib.sha256(self.original).hexdigest())

    def test_changed_pending_candidate_is_rejected_before_copy(self):
        self.request["source_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "changed"):
            prepare_review_draft(self.request)
        self.assertFalse((self.root / "editor_drafts").exists())

    def test_request_cannot_escape_its_directory(self):
        self.request["request_id"] = "../elsewhere"
        with self.assertRaisesRegex(ValueError, "identifier"):
            prepare_review_draft(self.request)

    def test_only_history_and_requested_tiff_enter_editor(self):
        for number in (1, 2, 3):
            (self.tiffs / f"t{number:03}.tif").touch()
        paths, index = review_tiff_paths(self.tiffs, 2)
        self.assertEqual([path.name for path in paths], ["t001.tif", "t002.tif"])
        self.assertEqual(index, 1)

    def test_missing_requested_frame_is_not_replaced_by_nearest(self):
        (self.tiffs / "t001.tif").touch()
        with self.assertRaisesRegex(ValueError, "exactly one TIFF"):
            review_tiff_paths(self.tiffs, 2)

    def test_save_returns_new_file_without_resuming_algorithm(self):
        draft = prepare_review_draft(self.request)
        export = Mock(side_effect=lambda target, adopt: target)
        saved = Mock()
        owner = SimpleNamespace(open_page=Mock())
        widget = SimpleNamespace(_loaded=True, draft=draft,
            builder=SimpleNamespace(export_merged_lineage_csv=export),
            correctionSaved=SimpleNamespace(emit=saved), owner=owner,
            statusBar=lambda: SimpleNamespace(showMessage=Mock()))
        AlgorithmReviewWindow.save_correction(widget)
        AlgorithmReviewWindow.save_correction(widget)
        targets = [call.args[0] for call in export.call_args_list]
        self.assertNotEqual(targets[0], targets[1])
        self.assertTrue(all(target.parent == draft.folder for target in targets))
        self.assertEqual(saved.call_count, 2)
        owner.open_page.assert_called_with("monitor")
        self.assertEqual(self.csv.read_bytes(), self.original)


if __name__ == "__main__":
    unittest.main()
