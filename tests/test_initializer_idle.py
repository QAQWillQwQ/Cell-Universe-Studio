from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, TiffSequenceStore


def populated_store():
    frames = [np.full((4, 8, 8), i, dtype=np.uint16) for i in range(4)]
    store = TiffSequenceStore([Path(f"t{i:03d}.tif") for i in range(4)], frames[0], preview_factor=2)
    for i, frame in enumerate(frames):
        with store._lock:
            store._put_locked(i, frame)
        store.remember_preview(i, frame)
    return store, frames


class IdleCacheTests(unittest.TestCase):
    def test_idle_retains_current_full_resolution_and_preview_only(self):
        store, frames = populated_store()
        store.set_idle(True, 2)
        self.assertEqual(list(store._cache), [2])
        self.assertEqual(list(store._preview_cache), [2])
        self.assertIs(store.peek(2), frames[2])
        self.assertEqual(store._cache_bytes, frames[2].nbytes)
        self.assertEqual(store._preview_cache_bytes, store.peek_preview(2).nbytes)

    def test_late_decode_is_returned_without_refilling_spare_cache(self):
        store, frames = populated_store()
        store.set_idle(True, 2)
        with patch("celluniverse_napari_app.editor.initial_state_tool._read_compatible_sequence_frame", return_value=frames[1]):
            self.assertIs(store.load(1), frames[1])
        store.remember_preview(1, frames[1])
        self.assertIsNone(store.peek(1))
        self.assertIsNone(store.peek_preview(1))
        self.assertIs(store.peek(2), frames[2])

    def test_resume_restores_cache_limits_and_exact_source_voxels(self):
        store, frames = populated_store()
        limits = (store._cache_size_limit, store._cache_budget_bytes)
        store.set_idle(True, 2)
        store.set_idle(False, 2)
        with patch("celluniverse_napari_app.editor.initial_state_tool._read_compatible_sequence_frame", return_value=frames[1]):
            loaded = store.load(1)
        self.assertIs(loaded, frames[1])
        self.assertIs(store.peek(1), loaded)
        self.assertEqual(limits, (store._cache_size_limit, store._cache_budget_bytes))

    def test_idle_frame_change_retains_no_previous_frame(self):
        store, frames = populated_store()
        store.set_idle(True, 2)
        store.set_idle(True, 1)
        with store._lock:
            store._put_locked(1, frames[1])
        self.assertEqual(list(store._cache), [1])
        self.assertEqual(store._cache_bytes, frames[1].nbytes)


class InitializerIdleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_idle_preserves_edits_and_explicit_playback_resumes_normal_cache(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": directory}):
            settings = QtCore.QSettings(str(Path(directory) / "settings.ini"), QtCore.QSettings.IniFormat)
            editor = InitialStateBuilder(settings=settings)
            editor._close_approved = True
            try:
                store, frames = populated_store()
                editor._sequence_store = store
                editor.current_volume_index = 2
                editor.volume = frames[2]
                cells = editor.cells
                annotations = editor._sequence_editable_cells_by_index
                with patch.object(editor, "isVisible", return_value=False):
                    editor._sync_idle_resources()
                    self.assertFalse(editor._recent_tiff_availability_timer.isActive())
                    self.assertEqual(list(store._cache), [2])
                    self.assertIs(editor.volume, frames[2])
                    self.assertIs(editor.cells, cells)
                    self.assertIs(editor._sequence_editable_cells_by_index, annotations)
                    editor._sequence_playback_active = True
                    editor.sequence_play_timer.start()
                    editor._sync_idle_resources()
                    self.assertTrue(editor.sequence_play_timer.isActive())
                    self.assertIsNone(store._idle_keep_index)
                    editor._sequence_playback_active = False
                    editor.sequence_play_timer.stop()
                with patch.object(editor, "isVisible", return_value=True), patch.object(type(editor._ui_activity), "active", new_callable=lambda: property(lambda self: True)):
                    editor._sync_idle_resources()
                    self.assertTrue(editor._recent_tiff_availability_timer.isActive())
                    self.assertIsNone(store._idle_keep_index)
            finally:
                editor.close()
                editor.deleteLater()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
