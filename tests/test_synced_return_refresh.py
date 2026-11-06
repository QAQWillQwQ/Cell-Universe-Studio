from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtCore, QtWidgets

from celluniverse_napari_app.editor.synced_review import (
    EditorReviewPane, SynchronizedReviewWindow, _EditorReturnRefresh,
)


class _ExposureHandle(QtCore.QObject):
    exposed = False

    def isExposed(self):
        return self.exposed


class _PaneWithoutGL(EditorReviewPane):
    def __init__(self, review, index, calls):
        QtWidgets.QWidget.__init__(self, review)
        self.index = index
        self.calls = calls
        self.allow_close = True
        self.editor = SimpleNamespace(
            auto_process=None,
            _resolve_pending_auto_result=lambda reason: self.allow_close,
        )

    def close_renderer(self):
        self.calls.append(("close_renderer", self.index))
        self.close()


class _ReviewWithoutGL(SynchronizedReviewWindow):
    """Use the production close lifecycle, without constructing napari/GL."""

    def __init__(self, owner, pane_count, calls):
        QtWidgets.QWidget.__init__(self)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.editor = owner
        self._closed = False
        self._generation = 0
        self._jobs = []
        self._executor = Mock()
        self.camera_sync = Mock()
        self._shared_refresh_timer = QtCore.QTimer(self)
        self._playback_timer = QtCore.QTimer(self)
        self._seek_timer = QtCore.QTimer(self)
        self.status = QtWidgets.QLabel(self)
        self.panes = [_PaneWithoutGL(self, index, calls) for index in range(pane_count)]


class SyncedReturnRefreshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.owner = QtWidgets.QWidget()
        self.review = QtWidgets.QWidget()
        self.owner._schedule_display_refresh = Mock()
        self.owner.show()
        self.review.show()
        self.app.processEvents()

    def tearDown(self):
        self.owner.close()
        self.review.close()
        self.owner.deleteLater()
        self.review.deleteLater()
        self.app.processEvents()

    def test_refresh_waits_for_review_to_hide_and_runs_only_once(self):
        observer = _EditorReturnRefresh(self.owner, self.review)
        self.app.processEvents()
        self.owner._schedule_display_refresh.assert_not_called()
        self.review.hide()
        self.app.processEvents()
        self.owner._schedule_display_refresh.assert_called_once_with()
        observer.eventFilter(self.owner, QtCore.QEvent(QtCore.QEvent.WindowActivate))
        self.app.processEvents()
        self.owner._schedule_display_refresh.assert_called_once_with()

    def test_fullscreen_exit_waits_for_real_window_exposure(self):
        handle = _ExposureHandle()
        with patch.object(self.owner, "windowHandle", return_value=handle):
            observer = _EditorReturnRefresh(self.owner, self.review)
            self.review.hide()
            self.app.processEvents()
            self.owner._schedule_display_refresh.assert_not_called()
            handle.exposed = True
            self.app.sendEvent(handle, QtCore.QEvent(QtCore.QEvent.Expose))
            self.app.processEvents()
            self.owner._schedule_display_refresh.assert_called_once_with()
            self.assertTrue(observer._done)

    def test_closing_owner_cancels_pending_refresh(self):
        observer = _EditorReturnRefresh(self.owner, self.review)
        self.owner._canvas_refresh_closed = True
        self.review.hide()
        self.app.processEvents()
        self.owner._schedule_display_refresh.assert_not_called()
        self.assertTrue(observer._done)

    def test_reopened_review_cancels_previous_return_request(self):
        observer = _EditorReturnRefresh(self.owner, self.review)
        self.owner._synced_review_window = Mock(_closed=False)
        self.review.hide()
        self.app.processEvents()
        self.owner._schedule_display_refresh.assert_not_called()
        self.assertTrue(observer._done)

    def test_owner_close_event_removes_exposure_filters(self):
        observer = _EditorReturnRefresh(self.owner, self.review)
        self.owner.close()
        self.app.processEvents()
        self.owner._schedule_display_refresh.assert_not_called()
        self.assertTrue(observer._done)
        self.assertEqual(observer._watched, [])

    def _review_with_production_close(self, pane_count, calls):
        self.owner.current_volume_index = 4
        for method in (
            "_load_sequence_editable_cells", "_refresh_editing_source_controls",
            "_configure_sequence_controls", "refresh_views",
        ):
            setattr(self.owner, method, Mock(side_effect=lambda *args, method=method: calls.append(method)))
        review = _ReviewWithoutGL(self.owner, pane_count, calls)
        self.owner._synced_review_window = review
        review.show()
        self.app.processEvents()
        return review

    def test_production_close_refreshes_data_then_queues_canvas_after_hide(self):
        calls = []
        review = self._review_with_production_close(2, calls)
        self.owner._schedule_display_refresh.side_effect = lambda: calls.append("canvas_refresh")
        self.assertTrue(review.close())
        self.assertEqual(calls, [
            ("close_renderer", 0), ("close_renderer", 1),
            "_load_sequence_editable_cells", "_refresh_editing_source_controls",
            "_configure_sequence_controls", "refresh_views",
        ])
        self.owner._load_sequence_editable_cells.assert_called_once_with(4)
        self.assertFalse(review.isVisible())
        self.owner._schedule_display_refresh.assert_not_called()
        self.app.processEvents()
        self.owner._schedule_display_refresh.assert_called_once_with()
        self.assertEqual(calls[-1], "canvas_refresh")

    def test_cancelled_production_close_keeps_renderers_and_has_no_refresh(self):
        calls = []
        review = self._review_with_production_close(2, calls)
        review.panes[0].allow_close = False
        self.assertFalse(review.close())
        self.app.processEvents()
        self.assertFalse(review._closed)
        self.assertTrue(review.isVisible())
        self.assertEqual(calls, [])
        self.owner._schedule_display_refresh.assert_not_called()
        self.assertEqual(self.owner.findChildren(_EditorReturnRefresh), [])
        review.panes[0].allow_close = True
        review.close()
        self.app.processEvents()

    def test_repeated_two_and_four_pane_returns_release_observers(self):
        for cycle, pane_count in enumerate((2, 4, 2, 4), 1):
            with self.subTest(pane_count=pane_count, cycle=cycle):
                calls = []
                review = self._review_with_production_close(pane_count, calls)
                self.assertTrue(review.close())
                self.app.processEvents()
                QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
                self.assertEqual(calls[:pane_count], [("close_renderer", index) for index in range(pane_count)])
                self.assertEqual(self.owner._schedule_display_refresh.call_count, cycle)
                self.assertEqual(self.owner.findChildren(_EditorReturnRefresh), [])


if __name__ == "__main__":
    unittest.main()
