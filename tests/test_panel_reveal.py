"""User input stays usable after reversing the two initializer panel animations."""
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtTest, QtWidgets

from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder


class PanelRevealTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        settings = QtCore.QSettings(str(Path(folder.name) / "settings.ini"), QtCore.QSettings.IniFormat)
        self.editor = InitialStateBuilder(settings=settings)
        self.editor._recovery_prompt_handled = True
        self.editor.resize(1340, 920)
        self.editor.show()
        self.editor.set_control_panel_visible(False)
        self.editor.toggle_voxel_display_panel(False)
        self.app.processEvents()

    def tearDown(self):
        self.editor._close_approved = True
        self.editor.close()
        self.editor.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def check_reversal(self, button, reveal, content, horizontal):
        editor = self.editor
        panel = reveal.panel
        canvas_size = editor.viewer_host.size()
        settled = QtTest.QSignalSpy(reveal.settled)
        button.click()
        self.assertTrue(reveal.running)
        # Sample frames deterministically so slow CI cannot skip the reversal.
        reveal.animation.setCurrentTime(reveal.animation.duration() // 2)
        bounds = panel.mask().boundingRect()
        if horizontal:
            self.assertLess(bounds.width(), panel.width())
            self.assertEqual(bounds.height(), panel.height())
        else:
            self.assertLess(bounds.height(), panel.height())
            self.assertEqual(bounds.width(), panel.width())
        button.click()
        self.assertTrue(reveal.running)
        self.assertFalse(reveal.target_visible)
        reveal.animation.setCurrentTime(reveal.animation.duration() // 2)
        button.click()
        self.assertTrue(reveal.running)
        self.assertTrue(settled.wait(1500))
        self.assertEqual(list(settled), [[True]])
        self.assertTrue(panel.isVisible())
        self.assertTrue(panel.mask().isEmpty())
        self.assertEqual(editor.viewer_host.size(), canvas_size)

        if not horizontal:
            editor.voxel_display_scroll.ensureWidgetVisible(content)
            self.app.processEvents()
        position = content.mapTo(editor, content.rect().center())
        self.assertIs(editor.childAt(position), content)
        clicked = QtTest.QSignalSpy(content.clicked)
        QtTest.QTest.mouseClick(editor.childAt(position), QtCore.Qt.LeftButton)
        self.assertEqual(len(clicked), 1)
        button.click()
        self.assertTrue(settled.wait(1500))
        self.assertTrue(panel.isHidden())
        self.assertEqual(editor.viewer_host.size(), canvas_size)
        self.assertIsNot(editor.childAt(position), content)

    def test_controls_reverses_without_resizing_canvas(self):
        e = self.editor
        self.check_reversal(e.control_panel_toggle_button, e._controls_reveal, e.sections_toggle_button, True)

    def test_controls_end_above_the_visible_frame_timeline(self):
        e = self.editor
        e.set_navigation_inset(54)
        e.sequence_controls.show()
        e.viewer_host.position_bottom_overlay_widgets()
        e.control_panel_toggle_button.click()
        for width, height in ((1340, 920), (900, 580)):
            e.resize(width, height)
            self.app.processEvents()
            timeline_y = e.sequence_controls.mapTo(e, QtCore.QPoint()).y()
            self.assertEqual(e.control_panel.geometry().bottom() + 7, timeline_y)
            self.assertEqual(e.control_panel.y(), 54)
        e.sequence_controls.hide()
        e.viewer_host.position_bottom_overlay_widgets()
        self.assertEqual(e.control_panel.geometry().bottom(), e.height() - 1)

    def test_voxel_reverses_and_restores_control_hit_testing(self):
        e = self.editor
        self.check_reversal(e.voxel_display_toggle_button, e._voxel_reveal, e.ellipsoid_visibility_button, False)
