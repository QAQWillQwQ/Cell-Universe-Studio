from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from celluniverse_napari_app.datasets.dataset_gallery import DatasetCard, DatasetGroupCard, DatasetRecord
from celluniverse_napari_app.ui.gallery_card_surface import GradientCardSurface
from celluniverse_napari_app.ui.theme import apply_theme
from celluniverse_napari_app.ui.visual_style import apply_visual_style


class GalleryVisualStyleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.original_style = self.app.property("cellGenesisVisualStyle") or "fancy"
        self.original_theme = self.app.property("cellGenesisTheme") or "dark"
        self.original_palette = self.app.palette()
        self.original_qss = self.app.styleSheet()
        apply_visual_style(self.app, "fancy")
        self.widgets = []
        self.record = DatasetRecord("local_style", "Dataset style", "/tmp/gallery-style")

    def tearDown(self):
        for widget in self.widgets:
            widget.close()
            widget.deleteLater()
        self.app.processEvents()
        apply_visual_style(self.app, self.original_style)
        self.app.setProperty("cellGenesisTheme", self.original_theme)
        self.app.setPalette(self.original_palette)
        self.app.setStyleSheet(self.original_qss)

    def show(self, widget):
        self.widgets.append(widget)
        widget.resize(740, 300)
        widget.show()
        self.app.processEvents()
        widget.clearFocus()
        return widget

    def test_minimal_stops_glow_immediately_and_fancy_restores_same_surface(self):
        card = self.show(DatasetCard(self.record))
        card.set_path_available()
        card.set_animation_running(True)
        QtWidgets.QApplication.sendEvent(card, QtCore.QEvent(QtCore.QEvent.Enter))
        card._glow_animation.setCurrentTime(180)
        self.assertGreater(card._glow_progress, 0)
        host = card.preview_host
        title = card.title_label
        apply_visual_style(self.app, "minimal")
        self.assertEqual(card._glow_animation.state(), QtCore.QAbstractAnimation.Stopped)
        self.assertEqual(card._glow_progress, 0)
        QtWidgets.QApplication.sendEvent(card, QtCore.QEvent(QtCore.QEvent.Enter))
        self.assertEqual(card._glow_animation.state(), QtCore.QAbstractAnimation.Stopped)
        opened = []
        card.activated.connect(opened.append)
        QtTest.QTest.mouseClick(card, QtCore.Qt.LeftButton, pos=card.rect().center())
        self.assertEqual(opened, [self.record])
        apply_visual_style(self.app, "fancy")
        self.assertIs(card.preview_host, host)
        self.assertIs(card.title_label, title)
        self.assertEqual(card._glow_animation.state(), QtCore.QAbstractAnimation.Running)

    def test_native_glass_is_removed_and_restored_without_recreating_title(self):
        card = self.show(DatasetCard(self.record))
        title = card.title_label
        with patch("celluniverse_napari_app.datasets.dataset_gallery.apply_macos_vibrancy", return_value=1) as install, \
             patch("celluniverse_napari_app.datasets.dataset_gallery.remove_macos_vibrancy") as remove:
            title.set_native_glass_active(True)
            self.app.processEvents()
            self.assertEqual(title._glass_result, 1)
            apply_visual_style(self.app, "minimal")
            remove.assert_called_once_with(title)
            self.assertEqual(title._glass_result, 0)
            self.assertTrue(title._glass_viewport_requested)
            install.reset_mock()
            title._install_native_glass()  # A queued callback must not reinstall it.
            install.assert_not_called()
            with patch.object(title, "_frosted_backdrop") as blur:
                title.grab()
                blur.assert_not_called()
            apply_visual_style(self.app, "fancy")
            self.app.processEvents()
            install.assert_called_once()
            self.assertEqual(title._glass_result, 1)
            self.assertIs(card.title_label, title)
            title.set_native_glass_active(False)

    def test_minimal_keeps_single_and_group_scientific_preview_movies_running(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        gif = Path(temporary.name) / "preview.gif"
        Image.new("RGB", (20, 16), "blue").save(
            gif, save_all=True, append_images=[Image.new("RGB", (20, 16), "green")],
            duration=1000, loop=0,
        )
        single = self.show(DatasetCard(self.record))
        single.set_preview(gif, start=True)
        sequences = [DatasetRecord(f"sequence_{i}", str(i), "/tmp/gallery-style") for i in (1, 2)]
        group = self.show(DatasetGroupCard(self.record, sequences))
        for sequence in sequences:
            group.set_preview(sequence, gif, start=True)
        movies = [single.movie, *group.movies.values()]
        for style in ("minimal", "fancy", "minimal"):
            apply_visual_style(self.app, style)
            self.app.processEvents()
            self.assertEqual([single.movie, *group.movies.values()], movies)
            self.assertTrue(all(movie.state() == QtGui.QMovie.Running for movie in movies))
        single.set_animation_running(False)
        group.set_animation_running(False)

    def test_minimal_has_no_halo_and_cache_tracks_dark_light_and_fancy(self):
        surface = self.show(GradientCardSurface())
        apply_visual_style(self.app, "minimal")
        center_colors = []
        cache_keys = []
        for theme in ("dark", "light"):
            apply_theme(self.app, theme)
            surface.grab()
            cache_keys.append(surface._glow_cache_key)
            image = surface._render_surface(2.0).toImage()
            self.assertEqual(image.pixelColor(18, 300).alpha(), 0)
            center = image.pixelColor(740, 300)
            self.assertEqual(center, surface.palette().color(QtGui.QPalette.Window))
            center_colors.append(center.lightness())
        self.assertNotEqual(cache_keys[0], cache_keys[1])
        self.assertGreater(center_colors[1], center_colors[0])
        apply_visual_style(self.app, "fancy")
        fancy = surface._render_surface(2.0).toImage()
        self.assertGreater(fancy.pixelColor(18, 300).alpha(), 0)

    def test_long_title_created_in_minimal_fits_when_fancy_is_restored(self):
        apply_visual_style(self.app, "minimal")
        record = DatasetRecord(
            "long_title", "MDA231 human breast carcinoma cells infected with a pMSCV vector "
            "including the GFP sequence, embedded in a collagen matrix", "/tmp/gallery-style"
        )
        for cls in (DatasetCard, DatasetGroupCard):
            card = cls(record) if cls is DatasetCard else cls(record, [record])
            self.show(card)
            card.resize(420, 270)
            self.app.processEvents()
            for style in ("minimal", "fancy", "minimal", "fancy"):
                with self.subTest(card=cls.__name__, style=style):
                    apply_visual_style(self.app, style)
                    self.app.processEvents()
                    title = card.title_label
                    self.assertGreaterEqual(title.height(), title.heightForWidth(title.width()))
                    self.assertTrue(title.parentWidget().rect().contains(title.geometry()))


if __name__ == "__main__":
    unittest.main()
