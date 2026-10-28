"""A presentation change must not replace controls or alter editor actions."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
from celluniverse_napari_app.ui.glow_save_button import GlowSaveButton
from celluniverse_napari_app.ui.holographic_toggle import HolographicToggle
from celluniverse_napari_app.ui.sculpted_buttons import SculptedActionButton, SculptedMenuButton
from celluniverse_napari_app.ui import loading_indicators as loading
from celluniverse_napari_app.ui.visual_style import apply_visual_style


class VisualStyleControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        apply_visual_style(self.app, "fancy")
        self.widgets = []

    def tearDown(self):
        for widget in self.widgets:
            widget.hide()
            widget.deleteLater()
        self.app.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        apply_visual_style(self.app, "fancy")
        loading.animation_clock().tick()

    def keep(self, widget):
        self.widgets.append(widget)
        return widget

    def controls(self):
        host = self.keep(QtWidgets.QWidget())
        layout = QtWidgets.QVBoxLayout(host)
        controls = [HolographicToggle(True), SculptedActionButton("Detect"),
                    SculptedMenuButton(), GlowSaveButton("Save Full Initial CSV")]
        for control in controls:
            layout.addWidget(control)
        host.resize(420, 260)
        host.show()
        self.app.processEvents()
        return controls

    def test_switching_styles_keeps_controls_actions_and_checked_state(self):
        controls = self.controls()
        clicks = [QtTest.QSignalSpy(control.clicked) for control in controls]
        toggles = QtTest.QSignalSpy(controls[0].toggled)
        for style in ("minimal", "fancy", "minimal"):
            apply_visual_style(self.app, style)
            self.app.processEvents()
            self.assertTrue(controls[0].isChecked())
            self.assertEqual([len(spy) for spy in clicks], [0, 0, 0, 0])
            self.assertEqual(len(toggles), 0)
            for control in controls:
                self.assertFalse(control.grab().isNull())
        for control in controls:
            control.setFocus()
            QtTest.QTest.keyClick(control, QtCore.Qt.Key_Space)
        self.assertEqual([len(spy) for spy in clicks], [1, 1, 1, 1])
        self.assertFalse(controls[0].isChecked())
        self.assertEqual(len(toggles), 1)
        for control in controls:
            control.setEnabled(False)
            control.click()
        self.assertEqual([len(spy) for spy in clicks], [1, 1, 1, 1])

    def test_minimal_stops_all_button_effects_and_fancy_restores(self):
        toggle, action, menu, save = self.controls()
        toggle.setChecked(False)
        action._start_motion("hover")
        menu._start_motion("hover")
        save._hovered = True
        save._animate_to_target()
        self.assertTrue(action._motion_timer.isActive())
        apply_visual_style(self.app, "minimal")
        self.assertEqual(toggle._animation.state(), QtCore.QAbstractAnimation.Stopped)
        self.assertEqual(toggle.knobPosition, 0)
        self.assertEqual(save._animation.state(), QtCore.QAbstractAnimation.Stopped)
        self.assertEqual(save.hoverProgress, 0)
        self.assertFalse(action._motion_timer.isActive())
        self.assertFalse(menu._motion_timer.isActive())
        for button in (action, menu):
            button._start_motion("click")
            self.assertFalse(button._motion_timer.isActive())
        apply_visual_style(self.app, "fancy")
        action._start_motion("hover")
        self.assertTrue(action._motion_timer.isActive())
        self.assertEqual(save._animation.state(), QtCore.QAbstractAnimation.Running)

    def test_explicit_reduced_motion_survives_both_style_changes(self):
        controls = self.controls()
        for control in controls:
            control.setMotionEnabled(False)
        for style in ("minimal", "fancy"):
            apply_visual_style(self.app, style)
            for control in controls:
                self.app.sendEvent(control, QtCore.QEvent(QtCore.QEvent.Enter))
                self.assertFalse(control._motion_enabled)
            self.assertEqual(controls[0]._animation.state(), QtCore.QAbstractAnimation.Stopped)
            self.assertFalse(controls[1]._motion_timer.isActive())
            self.assertFalse(controls[2]._motion_timer.isActive())
            self.assertEqual(controls[3]._animation.state(), QtCore.QAbstractAnimation.Stopped)

    def test_minimal_menu_still_opens_and_triggers_only_its_action(self):
        _toggle, action, button, _save = self.controls()
        menu = QtWidgets.QMenu(button)
        selected = menu.addAction("Choose config")
        button.setMenu(menu)
        button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        detect = QtTest.QSignalSpy(action.clicked)
        triggered = QtTest.QSignalSpy(selected.triggered)
        apply_visual_style(self.app, "minimal")
        QtCore.QTimer.singleShot(30, lambda: (selected.trigger(), menu.close()))
        QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
        self.assertEqual(len(triggered), 1)
        self.assertEqual(len(detect), 0)

    def test_loader_switch_retains_real_progress_caption_and_cancel(self):
        dialog = self.keep(loading.OrbProgressDialog("Reading dataset", "Cancel", 20, 40))
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setMinimumDuration(0)
        dialog.setValue(27)
        dialog.show()
        self.app.processEvents()
        bar = dialog._orb_bar
        orb = bar.orb_widget
        fancy_height = dialog.height()
        cancelled = QtTest.QSignalSpy(dialog.canceled)
        apply_visual_style(self.app, "minimal")
        self.app.processEvents()
        self.assertIs(dialog._orb_bar, bar)
        self.assertIs(bar.orb_widget, orb)
        self.assertFalse(orb.isVisible())
        self.assertEqual(bar.height(), 36)
        self.assertLess(dialog.height(), fancy_height)
        self.assertEqual((dialog.minimum(), dialog.maximum(), dialog.value()), (20, 40, 27))
        self.assertEqual(bar.progress_fraction(), .35)
        self.assertEqual(dialog.labelText(), "Reading dataset")
        self.assertEqual(len(cancelled), 0)
        self.assertFalse(loading.animation_clock().timer.isActive())
        apply_visual_style(self.app, "fancy")
        self.app.processEvents()
        self.assertTrue(orb.isVisible())
        self.assertGreater(bar.height(), 36)
        self.assertEqual(dialog.value(), 27)
        self.assertTrue(loading.animation_clock().timer.isActive())
        apply_visual_style(self.app, "minimal")
        dialog.findChild(QtWidgets.QPushButton).click()
        self.assertEqual(len(cancelled), 1)
        self.assertTrue(dialog.wasCanceled())

    def test_minimal_loader_created_during_task_never_decodes_orb(self):
        apply_visual_style(self.app, "minimal")
        with patch.object(loading, "frame_store") as frames:
            indicator = self.keep(loading.LoadingIndicator(compact=True))
            indicator.setLabelText("Reading next frame")
            indicator.setRange(0, 0)
            indicator.setBusy(True)
            self.app.processEvents()
            self.assertFalse(indicator.grab().isNull())
            self.assertEqual(indicator.progress_bar.height(), 36)
            self.assertIsNone(indicator.progress_bar.progress_fraction())
            self.assertEqual(indicator.label.text(), "Reading next frame")
            self.assertFalse(loading.animation_clock().timer.isActive())
            frames.assert_not_called()
        indicator.setRange(5, 10)
        indicator.setValue(8)
        self.assertEqual(indicator.progress_bar.progress_fraction(), .6)

    def test_minimal_unknown_progress_keeps_native_busy_motion_without_orb_clock(self):
        apply_visual_style(self.app, "minimal")
        bar = self.keep(loading.GlowProgressBar(with_orb=True))
        bar.setRange(0, 0)
        bar.resize(320, 36)
        bar.show()
        self.app.processEvents()
        first = bar.grab().toImage()
        QtTest.QTest.qWait(230)
        second = bar.grab().toImage()
        self.assertNotEqual(first, second)
        self.assertIsNone(bar.progress_fraction())
        self.assertFalse(loading.animation_clock().timer.isActive())

    def test_minimal_paints_both_color_themes_without_fancy_light_calls(self):
        from celluniverse_napari_app.ui.theme import apply_theme
        toggle, action, menu, save = self.controls()
        apply_visual_style(self.app, "minimal")
        with patch.object(save, "_light", wraps=save._light) as light:
            for theme in ("dark", "light"):
                apply_theme(self.app, theme)
                for state in ("normal", "pressed", "disabled"):
                    for control in (toggle, action, menu, save):
                        control.setEnabled(state != "disabled")
                        control.setDown(state == "pressed")
                        self.assertFalse(control.grab().isNull())
            light.assert_not_called()

    def test_light_minimal_ignores_fancy_white_text_and_recolors_replay_icon(self):
        from celluniverse_napari_app.ui.auto_detect_controls import make_open_algorithm_demo_button
        from celluniverse_napari_app.ui.theme import apply_theme
        apply_theme(self.app, "light")
        apply_visual_style(self.app, "minimal")
        buttons = [self.keep(SculptedActionButton("MMMM")), self.keep(GlowSaveButton("MMMM")),
                   self.keep(make_open_algorithm_demo_button(lambda: None))]
        buttons[2].setText("")
        buttons[2].glyph = ""
        for button in buttons:
            button.setStyleSheet("color: white; background: transparent; border: none;")
            button.setFocusPolicy(QtCore.Qt.NoFocus)
            button.resize(220, 54)
            button.show()
            self.app.processEvents()
            self.assertEqual(button.palette().color(QtGui.QPalette.ButtonText), QtGui.QColor("white"))
            image = button.grab().toImage()
            dpr = image.devicePixelRatio()
            dark_pixels = sum(image.pixelColor(x, y).lightness() < 128
                              for x in range(int(14 * dpr), int(206 * dpr))
                              for y in range(int(16 * dpr), int(38 * dpr)))
            self.assertGreater(dark_pixels, 12, type(button).__name__)

    def test_standalone_orb_releases_layout_space_and_shared_clock(self):
        orb = self.keep(loading.OrbWidget(size=72))
        orb.show()
        self.app.processEvents()
        self.assertEqual(orb.size(), QtCore.QSize(72, 72))
        apply_visual_style(self.app, "minimal")
        self.assertEqual(orb.size(), QtCore.QSize(0, 0))
        self.assertFalse(loading.animation_clock().timer.isActive())
        apply_visual_style(self.app, "fancy")
        self.assertEqual(orb.size(), QtCore.QSize(72, 72))
        self.assertTrue(loading.animation_clock().timer.isActive())

    def test_custom_indicator_orb_size_survives_both_style_changes(self):
        indicator = self.keep(loading.LoadingIndicator(orb_size=176))
        indicator.setBusy(True)
        self.app.processEvents()
        self.assertEqual(indicator.orb_widget.size(), QtCore.QSize(176, 176))
        self.assertEqual(indicator.progress_bar.height(), 212)
        apply_visual_style(self.app, "minimal")
        self.assertEqual(indicator.progress_bar.height(), 36)
        apply_visual_style(self.app, "fancy")
        self.assertEqual(indicator.orb_widget.size(), QtCore.QSize(176, 176))
        self.assertEqual(indicator.progress_bar.height(), 212)


if __name__ == "__main__":
    unittest.main()
