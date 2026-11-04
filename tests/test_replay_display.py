import json
from test_hayes_replay import ReplayTests
from qtpy import QtCore
import numpy as np
from celluniverse_napari_app.replay.replay_display import saved_profile


class DisplayTests(ReplayTests):
    def test_display_uses_pos0_gamma_and_preserves_manual_changes(self):
        settings = QtCore.QSettings(str(self.folder / 'display.ini'), QtCore.QSettings.IniFormat)
        settings.setValue('dataset_display/pos0', json.dumps(dict(raw_display_version=2,
            source='/Volumes/T9/PAVAK_2026/Pos0/CleanData', gamma=.3699619771863118)))
        settings.setValue('dataset_display/pos1', json.dumps(dict(raw_display_version=2,
            source='/Volumes/T9/PAVAK_2026/Pos1/SPIMA', gamma=.8,
            contrast_low=0, contrast_high=20, colormap='viridis')))
        self.open_trace()
        display = self.window.display
        display.settings = settings
        raw = self.window.layers['raw']
        before = raw.data.copy()
        display.load_image('/Volumes/T9/PAVAK_2026/Pos1/SPIMA/t001.tif', raw.data, (4, 1, 1))
        self.assertAlmostEqual(raw.gamma, .3699619771863118)
        self.assertEqual(list(raw.contrast_limits), [0, 20])
        display.set_gamma(.6)
        display.shell.setValue(30, emit=True)
        display.centers.setValue(3, emit=True)
        display.load_image('/Volumes/T9/PAVAK_2026/Pos1/SPIMA/t002.tif', raw.data, (4, 1, 1))
        self.assertEqual(raw.gamma, .6)
        self.assertEqual(self.window.layers['context'].opacity, .3)
        self.assertTrue(np.all(self.window.layers['centers'].size == 3))
        np.testing.assert_array_equal(raw.data, before)
        display.shell_on.setChecked(False)
        self.window.render_event()
        self.assertFalse(self.window.layers['proposed'].visible)

    def test_input_final_previous_roles_are_independently_visible(self):
        self.open_trace()
        window = self.window
        self.assertTrue(window.layers['context'].visible)
        self.assertTrue(window.layers['final_output'].visible)
        self.assertFalse(window.layers['previous'].visible)
        window.show_input.setChecked(False)
        self.assertFalse(window.layers['context'].visible)
        self.assertTrue(window.layers['final_output'].visible)
        window.show_previous.setChecked(True)
        self.assertTrue(window.layers['previous'].visible)
        window.show_output.setChecked(False)
        self.assertFalse(window.layers['final_output'].visible)

    def test_defaults_and_bad_profile(self):
        from celluniverse_napari_app.editor.initial_state_tool import DEFAULT_CENTER_POINT_SIZE, DEFAULT_ELLIPSOID_OPACITY
        self.open_trace()
        self.assertEqual(self.window.display.centers.value(), DEFAULT_CENTER_POINT_SIZE)
        self.assertEqual(self.window.layers['context'].opacity, DEFAULT_ELLIPSOID_OPACITY)
        settings = QtCore.QSettings(str(self.folder / 'bad.ini'), QtCore.QSettings.IniFormat)
        settings.setValue('dataset_display/bad', '{broken')
        self.assertEqual(saved_profile(settings, '/some/image.tif'), {})
        display = self.window.display
        display.toggle_panel()
        self.assertFalse(display.panel.isHidden())
        display.toggle_image_panel()
        self.assertTrue(display.image_panel.isHidden())
