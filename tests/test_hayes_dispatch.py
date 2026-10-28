import unittest
import os
from pathlib import Path
from unittest.mock import patch

import test_synced_lineage_save as fixtures
from qtpy import QtWidgets
from celluniverse_napari_app.algorithms.hayes_integration import is_hayes_config


class HayesDispatchTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.SyncedLineageSaveTests.setUpClass.__func__)
    setUp = fixtures.SyncedLineageSaveTests.setUp
    tearDown = fixtures.SyncedLineageSaveTests.tearDown

    def test_hayes_yaml_dispatches_sequence_without_mutating_editor(self):
        config = self.root / 'renamed.yaml'
        config.write_text('hayes_demo:\n  schema: test\n')
        self.editor.auto_config_path.setText(str(config))
        before = list(self.editor.cells)
        with patch.object(self.editor, 'open_hayes_demo') as sequence:
            self.editor.run_auto_detect_cells()
        sequence.assert_called_once_with()
        self.assertEqual(self.editor.cells, before)
        self.assertIsNone(self.editor.auto_process)

    def test_demo_mode_does_not_send_normal_yaml_to_sequence_or_detector(self):
        config = self.root / 'g2.yaml'
        config.write_text('cell_lumen:\n  enabled: true\n')
        self.editor.auto_config_path.setText(str(config))
        self.editor._hayes_demo_mode = True
        with patch.object(self.editor, 'open_hayes_demo') as sequence, \
                patch.object(QtWidgets.QMessageBox, 'information') as notice:
            self.editor.run_auto_detect_cells()
        sequence.assert_not_called()
        notice.assert_called_once()
        self.assertIsNone(self.editor.auto_process)

    def test_normal_mode_still_uses_existing_frame_check(self):
        self.editor.volume = None
        self.editor._hayes_demo_mode = False
        with patch.object(QtWidgets.QMessageBox, 'warning') as warning, \
                patch.object(self.editor, 'open_hayes_demo') as sequence:
            self.editor.run_auto_detect_cells()
        warning.assert_called_once()
        sequence.assert_not_called()

    def test_saved_demo_has_independent_button_in_both_panels(self):
        self.editor._refresh_auto_detect_config_menu()
        for button in (self.editor.auto_detect_config_button,
                       self.editor.overlay_auto_config_menu_button):
            actions = button.menu().actions()
            self.assertFalse(any('Open saved Hayes' in a.text() for a in actions))
            self.assertTrue(any(a.isCheckable() and 'Demo Mode' in a.text() for a in actions))
        for button in (self.editor.open_algorithm_demo_button,
                       self.editor.overlay_open_algorithm_demo_button):
            self.assertEqual(button.text(), 'Open saved algorithm demo')
            self.assertFalse(button.icon().isNull())
            with patch.object(self.editor, 'open_hayes_demo') as replay:
                button.click()
            replay.assert_called_once_with(saved=True)

    def test_yaml_identity_does_not_depend_on_filename(self):
        config = self.root / 'arbitrary.yaml'
        config.write_text('hayes_demo: {}')
        self.assertTrue(is_hayes_config(config))
        config.write_text('cell_lumen: {}')
        self.assertFalse(is_hayes_config(config))
        self.assertFalse(is_hayes_config(Path('/nonexistent/hayes.yaml')))

    def test_central_presets_are_discovered_without_prior_browsing(self):
        folder = self.root / 'config' / 'Yaml_Cell_Illuminate'
        folder.mkdir(parents=True)
        preset = folder / 'CellUniverse_Purturb_ResidualCost_test.yaml'
        preset.write_text('hayes_demo: {}')
        with patch('celluniverse_napari_app.runtime.portable_config.locate_cpp_root', return_value=self.root):
            self.assertIn(preset.resolve(), self.editor._auto_detect_config_candidates())

    def test_relative_paths_keep_their_meaning_when_runner_changes_directory(self):
        from celluniverse_napari_app.algorithms.hayes_integration import build_hayes_command
        from celluniverse_napari_app.replay.hayes_replay import HayesRunRequest
        from celluniverse_napari_app.runtime.portable_config import sha256
        runtime = self.root / 'scripts' / 'runner.py'
        runtime.parent.mkdir()
        runtime.write_text('# fixture')
        config = self.root / 'demo.yaml'
        config.write_text('hayes_demo:\n  runtime:\n    path: celluniverse://scripts/runner.py\n'
                          f'    sha256: {sha256(runtime)}\n')
        source = self.root / 'images'
        output = self.root / 'recording'
        request = HayesRunRequest(Path(os.path.relpath(config)), Path(os.path.relpath(source)),
                                  1, 2, Path(os.path.relpath(output)))
        with patch('celluniverse_napari_app.algorithms.hayes_integration.locate_cpp_root', return_value=self.root), \
                patch('celluniverse_napari_app.algorithms.hayes_integration._verify_python'):
            command = build_hayes_command(request)
        for option, expected in (('--config', config), ('--input-dir', source), ('--output', output)):
            self.assertEqual(command.args[command.args.index(option) + 1], str(expected.resolve()))


if __name__ == '__main__':
    unittest.main()
