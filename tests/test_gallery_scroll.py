"""Keep scroll input ahead of decorative GIF decoding and composition."""
from unittest.mock import patch
from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.datasets import dataset_gallery as gallery
from celluniverse_napari_app.ui.visual_shell import SharedWorkspaceSurface
import test_gallery_idle as fixtures

import unittest
class ScrollTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.GalleryIdleTests.setUpClass.__func__)
    setUp = fixtures.GalleryIdleTests.setUp
    close_page = fixtures.GalleryIdleTests.close_page
    add_card = fixtures.GalleryIdleTests.add_card

    def test_scroll_pauses_once_then_only_visible_cards_resume(self):
        card = self.add_card()
        signals=[];self.page.scrollingChanged.connect(signals.append)
        self.page._scroll_changed()
        self.assertEqual(card.movie.state(), QtGui.QMovie.Paused)
        self.page._refresh_visible_card_glass()
        self.assertEqual(card.movie.state(), QtGui.QMovie.Paused)
        for _ in range(10):self.page._scroll_changed()
        self.assertEqual(signals,[True])
        card.move(0, self.page.viewport().height()+100)
        self.page._finish_scroll()
        self.assertEqual(signals,[True,False])
        self.assertEqual(card.movie.state(), QtGui.QMovie.Paused)
        card.move(0,0);self.page._refresh_visible_card_glass()
        self.assertEqual(card.movie.state(), QtGui.QMovie.Running)

    def test_hidden_page_cannot_restart_after_pending_scroll(self):
        card=self.add_card();self.page._scroll_changed();self.page.hide()
        self.assertFalse(self.page._scroll_active)
        self.assertFalse(self.page._scroll_idle_timer.isActive())
        self.page._finish_scroll()
        self.assertEqual(card.movie.state(), QtGui.QMovie.Paused)

    def test_scroll_defers_storage_probes(self):
        self.add_card();self.page._scroll_changed()
        with patch.object(gallery.Path,'is_dir') as stat:
            self.page._refresh_mounted_dataset_paths();self.page.start_missing_previews()
            stat.assert_not_called()

    def test_scroll_keeps_preview_size_and_current_frame(self):
        card=self.add_card();size=card.movie.scaledSize();frame=card.movie.currentFrameNumber()
        self.page._scroll_changed()
        self.assertEqual(card.movie.scaledSize(),size)
        self.assertEqual(card.movie.currentFrameNumber(),frame)

    def test_workspace_suspends_backdrop_and_resumes_on_current_page(self):
        self.add_card()
        stack=QtWidgets.QStackedWidget();stack.addWidget(self.page)
        other=QtWidgets.QWidget();other.setProperty('animatedBackdropEnabled',True);stack.addWidget(other)
        surface=SharedWorkspaceSurface(stack);surface.resize(1000,700);surface.show();self.app.processEvents()
        try:
            self.page._scroll_changed();self.assertTrue(surface.backdrop._scroll_active)
            stack.setCurrentWidget(other);self.assertFalse(surface.backdrop._scroll_active)
            stack.setCurrentWidget(self.page);self.page._scroll_changed()
            self.page._finish_scroll();self.assertFalse(surface.backdrop._scroll_active)
        finally:
            self.page.setParent(None);surface.close()

