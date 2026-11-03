from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtTest, QtWidgets

from celluniverse_napari_app.ui.visual_shell import PageGlassController
from celluniverse_napari_app.ui.viewer_controls import CollapsibleSection
from celluniverse_napari_app.ui.visual_style import apply_visual_style
from celluniverse_napari_app.ui.theme import apply_theme


class PageGlassControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_page_glass_retries_when_cached_native_host_is_stale(self) -> None:
        page = QtWidgets.QWidget()
        card = QtWidgets.QFrame(page)
        card.setObjectName("HomeCard")
        controller = PageGlassController()
        controller._results[card] = 2

        with patch(
            "celluniverse_napari_app.ui.visual_shell.synchronize_macos_vibrancy",
            return_value=False,
        ), patch.object(controller, "prepare_page") as prepare:
            controller.synchronize_page(page)

        self.assertEqual(controller._results[card], 0)
        prepare.assert_called_once_with(page)

    def test_sidebar_glass_returns_after_collapse_and_preserves_inputs(self):
        page = QtWidgets.QWidget()
        panel = QtWidgets.QFrame(page)
        panel.setObjectName("ControlPanel")
        layout = QtWidgets.QVBoxLayout(panel)
        section = CollapsibleSection("Frame input", panel)
        body = QtWidgets.QVBoxLayout(section.body)
        field = QtWidgets.QLineEdit("unchanged dataset", section.body)
        body.addWidget(field)
        layout.addWidget(section)
        controller = PageGlassController()
        apply_visual_style(self.app, "fancy")
        with patch.dict(os.environ, {"CELL_GENESIS_APP_CONTENTS": "/not/a/real/bundle"}), \
                patch("celluniverse_napari_app.ui.visual_shell.apply_macos_vibrancy", return_value=2) as install, \
                patch("celluniverse_napari_app.ui.visual_shell.remove_macos_vibrancy") as remove, \
                patch("celluniverse_napari_app.ui.visual_shell.synchronize_macos_vibrancy", return_value=True):
            controller.prepare_page(page)
            page.show()
            self.app.processEvents()
            self.assertTrue(panel.property("nativeGlassActive"))
            QtTest.QTest.mouseClick(section.toggle_button, QtCore.Qt.LeftButton)
            self.assertFalse(section.is_expanded())
            panel.hide()
            self.app.processEvents()
            self.assertFalse(panel.property("nativeGlassActive"))
            remove.assert_called()
            panel.show()
            self.app.processEvents()
            self.assertTrue(panel.property("nativeGlassActive"))
            self.assertGreaterEqual(install.call_count, 2)
            for theme in ("light", "dark"):
                apply_theme(self.app, theme)
                for style in ("minimal", "fancy"):
                    apply_visual_style(self.app, style)
                    self.app.processEvents()
                    self.assertEqual(field.text(), "unchanged dataset")
                    self.assertFalse(section.is_expanded())
            QtTest.QTest.mouseClick(section.toggle_button, QtCore.Qt.LeftButton)
            self.assertTrue(section.is_expanded())
            page.close()
        page.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.assertFalse(controller._results)

    def test_deleting_controller_cancels_pending_surface_work(self):
        page = QtWidgets.QWidget()
        panel = QtWidgets.QFrame(page)
        panel.setObjectName("ControlPanel")
        controller = PageGlassController()
        controller.prepare_page(page)
        controller._schedule_sync(panel)
        self.assertTrue(controller._sync_timer.isActive())
        controller.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        with patch("celluniverse_napari_app.ui.visual_shell.apply_macos_vibrancy") as install:
            self.app.processEvents()
            install.assert_not_called()
        page.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


if __name__ == "__main__":
    unittest.main()
