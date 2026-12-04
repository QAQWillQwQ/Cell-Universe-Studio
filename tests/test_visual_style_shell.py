import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtCore, QtWidgets
from celluniverse_napari_app.app.local_app import CellUniverseLocalApp
from celluniverse_napari_app.ui.theme import apply_theme
from celluniverse_napari_app.ui.visual_style import apply_visual_style, VISUAL_STYLE_SETTING, fancy_effects_enabled
from celluniverse_napari_app.ui.liquid_glass import GlassDragDeformation
from celluniverse_napari_app.ui.dialog_glass import install_dialog_glass
from celluniverse_napari_app.ui.visual_shell import PageGlassController


class VisualStyleShellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        original = QtCore.QSettings
        destination = str(Path(self.temporary.name) / "preferences.ini")
        class Settings(original):
            def __init__(self, *_args, **_kwargs):
                super().__init__(destination, original.IniFormat)
        override = patch("celluniverse_napari_app.app.local_app.QtCore.QSettings", Settings)
        override.start()
        self.addCleanup(override.stop)
        self.settings = Settings()
        self.widgets = []
        apply_visual_style(self.app, "fancy")

    def tearDown(self):
        for widget in reversed(self.widgets):
            widget.close()
            widget.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        apply_visual_style(self.app, "fancy")

    def window(self):
        with patch.object(CellUniverseLocalApp, "_build_initializer_panel", side_effect=QtWidgets.QWidget):
            window = CellUniverseLocalApp()
        self.widgets.append(window)
        window.resize(1024, 720)
        window.show()
        self.app.processEvents()
        return window

    def test_choice_persists_but_api_does_not_write_settings(self):
        apply_visual_style(self.app, "minimal")
        self.assertFalse(self.settings.contains(VISUAL_STYLE_SETTING))
        window = self.window()
        window.visual_style_combo.setCurrentIndex(window.visual_style_combo.findData("minimal"))
        self.assertEqual(self.settings.value(VISUAL_STYLE_SETTING), "minimal")
        reopened = self.window()
        self.assertEqual(reopened.visual_style_combo.currentData(), "minimal")
        self.assertFalse(fancy_effects_enabled())

    def test_color_theme_independent_and_pages_not_recreated(self):
        window = self.window()
        window.open_page("initializer")
        page = window.pages.currentWidget()
        page.unsaved_cells = [object()]
        identity = page.unsaved_cells[0]
        for color in ("dark", "light"):
            window.theme_combo.setCurrentIndex(window.theme_combo.findData(color))
            for style in ("minimal", "fancy", "minimal"):
                window.visual_style_combo.setCurrentIndex(window.visual_style_combo.findData(style))
                self.app.processEvents()
                self.assertEqual(self.app.property("cellGenesisTheme"), color)
                self.assertIs(window.pages.currentWidget(), page)
                self.assertIs(page.unsaved_cells[0], identity)
                self.assertEqual(window.pages.count(), 2)
                if style == "minimal":
                    self.assertNotIn("gradient", self.app.styleSheet())

    def test_selector_fits_narrow_toolbar_in_both_styles(self):
        window = self.window()
        toolbar = window.appearance_toolbar
        for style in ("fancy", "minimal"):
            apply_visual_style(self.app, style)
            self.app.processEvents()
            for child in (window.visual_style_combo, window.theme_combo, *window.nav_buttons.values()):
                self.assertTrue(child.isVisible())
                point = child.mapTo(toolbar, child.rect().bottomRight())
                self.assertLess(point.x(), toolbar.width())
                self.assertLess(point.y(), toolbar.height())

    def test_backdrop_hidden_and_restored_without_losing_page_request(self):
        window = self.window()
        surface = window.workspace_surface
        window.pages.widget(window.page_keys["home"])._apply_home_layout("classic")
        self.assertTrue(surface.backdrop._running_requested)
        apply_visual_style(self.app, "minimal")
        self.assertFalse(surface.backdrop.isVisible())
        self.assertFalse(surface.wash.isVisible())
        self.assertTrue(surface.backdrop._running_requested)
        apply_visual_style(self.app, "fancy")
        self.assertTrue(surface.backdrop.isVisible())

    def test_drag_animation_stops_and_restores(self):
        owner = QtWidgets.QWidget()
        self.widgets.append(owner)
        deformation = GlassDragDeformation(owner)
        deformation.begin(0)
        deformation.track(20)
        self.assertTrue(deformation._timer.isActive())
        apply_visual_style(self.app, "minimal")
        self.assertFalse(deformation._timer.isActive())
        self.assertEqual(deformation.amount, 0)
        deformation.begin(0)
        deformation.track(20)
        deformation.release()
        self.assertFalse(deformation._timer.isActive())
        apply_visual_style(self.app, "fancy")
        deformation.begin(0)
        deformation.track(20)
        self.assertTrue(deformation._timer.isActive())

    def test_shadows_restore_previous_enabled_state_and_new_widgets_stay_plain(self):
        for originally_enabled in (True, False):
            owner = QtWidgets.QWidget()
            self.widgets.append(owner)
            shadow = QtWidgets.QGraphicsDropShadowEffect(owner)
            shadow.setEnabled(originally_enabled)
            owner.setGraphicsEffect(shadow)
            apply_visual_style(self.app, "minimal")
            self.assertFalse(shadow.isEnabled())
            apply_visual_style(self.app, "fancy")
            self.assertEqual(shadow.isEnabled(), originally_enabled)
        apply_visual_style(self.app, "minimal")
        owner = QtWidgets.QWidget()
        self.widgets.append(owner)
        shadow = QtWidgets.QGraphicsDropShadowEffect(owner)
        owner.setGraphicsEffect(shadow)
        owner.show()
        self.app.processEvents()
        self.assertFalse(shadow.isEnabled())

    def test_minimal_popup_does_not_install_native_glass(self):
        manager = install_dialog_glass(self.app)
        apply_visual_style(self.app, "minimal")
        dialog = QtWidgets.QDialog()
        self.widgets.append(dialog)
        with patch("celluniverse_napari_app.ui.native_glass.apply_macos_vibrancy") as install:
            dialog.show()
            self.app.processEvents()
            manager.eventFilter(dialog, QtCore.QEvent(QtCore.QEvent.Show))
            install.assert_not_called()

    def test_fresh_minimal_pages_have_surfaces_without_native_glass(self):
        apply_visual_style(self.app, "minimal")
        page = QtWidgets.QWidget()
        self.widgets.append(page)
        panels = []
        for name in ("AlgorithmControlsSurface", "AlgorithmWorkspaceSurface",
                     "VideoExportFormSurface", "VideoExportOutputSurface"):
            panel = QtWidgets.QFrame(page)
            panel.setObjectName(name)
            panels.append(panel)
        controller = PageGlassController(page)
        with patch("celluniverse_napari_app.ui.visual_shell.apply_macos_vibrancy") as install:
            controller.prepare_page(page)
            install.assert_not_called()
        self.assertTrue(all(panel.property("pageGlassSurface") for panel in panels))
        self.assertFalse(controller._results)
        apply_visual_style(self.app, "fancy")
        controller.prepare_page(page)
        self.assertEqual(len(controller._results), 4)


if __name__ == "__main__":
    unittest.main()
