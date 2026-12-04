import json
import os
import sys
from unittest.mock import patch
from pathlib import Path
import tempfile
import unittest
from celluniverse_napari_app.replay.replay_catalog import SCHEMA, read_catalog, entry_label, catalog_location


class CatalogTests(unittest.TestCase):
    def test_labels_distinguish_scope_status_and_range(self):
        label = entry_label(dict(dataset='Pos2', frame_start=1, frame_end=30,
                                 replay_scope='recorded_final_decisions_only', status='partial'))
        self.assertIn('Pos2', label)
        self.assertIn('f1–30', label)
        self.assertIn('Final decisions only', label)
        self.assertIn('partial', label)

    def test_relative_pointers_deduplicate_recents_without_loading_events(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'catalog.json'
            row = dict(manifest_path='Pos0/manifest.json', dataset='Pos0', status='complete')
            path.write_text(json.dumps(dict(schema=SCHEMA, entries=[row])))
            expected = str(path.parent / row['manifest_path'])
            rows, note = read_catalog(path, [dict(row, manifest_path=expected)])
            self.assertEqual(note, '')
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['manifest_path'], expected)
            self.assertFalse(Path(expected).exists())  # Metadata listing never reads the replay.

    def test_new_frozen_install_has_an_optional_user_catalog(self):
        from PyQt5 import QtCore
        with tempfile.TemporaryDirectory() as folder, patch.object(sys, 'frozen', True, create=True), patch.dict(
                os.environ, {'CELL_UNIVERSE_REPLAY_CATALOG': '', 'CELL_GENESIS_OUTPUT_DIR': ''}):
            settings = QtCore.QSettings(str(Path(folder) / "prefs.ini"), QtCore.QSettings.IniFormat)
            settings.setValue('storage/output_root', folder)
            path, missing_ok = catalog_location(settings)
            self.assertEqual(path, Path(folder) / 'Algorithm_Replays' / 'catalog.json')
            self.assertTrue(missing_ok)
            self.assertEqual(read_catalog(path, missing_ok=missing_ok), ([], ''))
            recent = [dict(manifest_path=str(Path(folder) / 'my recording/manifest.json'))]
            self.assertEqual(read_catalog(path, recent, missing_ok=missing_ok), (recent, ''))
            self.assertFalse(path.parent.exists())
            with patch.dict(os.environ, {'CELL_UNIVERSE_REPLAY_CATALOG': str(path)}):
                self.assertEqual(catalog_location(settings), (path, False))

    def test_missing_invalid_and_large_catalog_keep_recent_replays(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'catalog.json'
            recent = [dict(manifest_path='/some/replay/manifest.json')]
            for contents in (None, '{bad', 'x' * (2 * 1024 * 1024 + 1)):
                if contents is not None:
                    path.write_text(contents)
                rows, note = read_catalog(path, recent)
                self.assertEqual(rows, recent)
                self.assertIn('Catalog unavailable', note)
