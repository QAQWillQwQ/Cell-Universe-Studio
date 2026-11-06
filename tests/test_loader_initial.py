import os
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtTest, QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder, SequencePlayButton
from celluniverse_napari_app.ui.loading_indicators import LoadingIndicator


class InitialLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def tearDown(self):
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.app.processEvents()

    def test_play_button_keeps_clicks_and_normal_glyphs(self):
        button = SequencePlayButton()
        self.addCleanup(button.deleteLater)
        button.show()
        button.setText("Loading...")
        self.assertFalse(button.loading_bar.isHidden())
        self.assertIsNone(button.loading_bar.progress_fraction())
        self.assertEqual(button.size().width(), 38)
        clicks = QtTest.QSignalSpy(button.clicked)
        QtTest.QTest.mouseClick(button.loading_bar.parentWidget(), QtCore.Qt.LeftButton)
        self.assertEqual(len(clicks), 1)
        for state in ("play", "pause"):
            button.set_playback_state(state)
            self.assertTrue(button.loading_bar.isHidden())
        button.close()

    def sequence_owner(self):
        host = QtWidgets.QWidget()
        self.addCleanup(host.deleteLater)
        timer = QtCore.QTimer(host)
        timer.setSingleShot(True)
        indicator = LoadingIndicator(host, compact=True)
        owner = SimpleNamespace(sequence_loading_indicator=indicator,
                                _sequence_restore_request=None,
                                _gallery_cache_warm_pending=set(),
                                _gallery_cache_warm_total=4,
                                _sequence_loading_key=None,
                                _sequence_loading_timer=timer,
                                _position_sequence_loading=Mock())
        return owner

    def test_cache_counts_are_real_and_full_frame_wait_has_no_percent(self):
        owner = self.sequence_owner()
        owner._gallery_cache_warm_pending = {2, 3}
        InitialStateBuilder._sync_sequence_loading(owner)
        self.assertEqual(owner.sequence_loading_indicator.progress_bar.progress_fraction(), .5)
        self.assertTrue(owner._sequence_loading_timer.isActive())
        InitialStateBuilder._show_sequence_loading(owner)
        self.assertFalse(owner.sequence_loading_indicator.isHidden())
        owner._sequence_restore_request = (1, 2, 3)
        InitialStateBuilder._sync_sequence_loading(owner)
        self.assertIsNone(owner.sequence_loading_indicator.progress_bar.progress_fraction())
        self.assertTrue(owner.sequence_loading_indicator.isHidden())
        owner._sequence_restore_request = None
        owner._gallery_cache_warm_pending.clear()
        InitialStateBuilder._sync_sequence_loading(owner)
        self.assertIsNone(owner._sequence_loading_key)
        self.assertFalse(owner._sequence_loading_timer.isActive())

    def test_short_replaced_wait_does_not_flash_or_keep_animation(self):
        owner = self.sequence_owner()
        owner._sequence_restore_request = (1, 2, 3)
        InitialStateBuilder._sync_sequence_loading(owner)
        self.assertTrue(owner.sequence_loading_indicator.isHidden())
        owner._sequence_restore_request = None
        InitialStateBuilder._sync_sequence_loading(owner)
        InitialStateBuilder._show_sequence_loading(owner)
        self.assertTrue(owner.sequence_loading_indicator.isHidden())

    def test_auto_dialog_keeps_stage_log_and_cancel_without_fake_percent(self):
        owner = QtWidgets.QWidget()
        self.addCleanup(owner.deleteLater)
        owner._busy_dialog = None
        owner._auto_ml_start = None
        owner._auto_ml_receipt = None
        owner._auto_detect_log_lines = []
        owner._append_auto_log = Mock()
        owner._cancel_auto_detection_by_user = Mock()
        for name in ("_hide_busy_dialog", "_set_busy_stage"):
            setattr(owner, name, MethodType(getattr(InitialStateBuilder, name), owner))
        with patch("celluniverse_napari_app.editor.initial_state_tool.apply_macos_vibrancy", return_value=0):
            InitialStateBuilder._show_busy_dialog(owner, "Detecting", "Reading cells")
        self.assertIsNone(owner._busy_loading_indicator.progress_bar.progress_fraction())
        self.assertEqual(len(owner._busy_stage_labels), 4)
        owner._busy_cancel_button.click()
        owner._cancel_auto_detection_by_user.assert_called_once()
        owner._hide_busy_dialog()
        self.assertIsNone(owner._busy_loading_indicator)


if __name__ == "__main__":
    unittest.main()
