from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from celluniverse_napari_app.datasets.dataset_gallery import (
    DatasetCard,
    DatasetGroupCard,
    DatasetRecord,
)
from celluniverse_napari_app.ui.gallery_card_surface import GradientCardSurface
from celluniverse_napari_app.ui.theme import apply_theme


class GalleryCardSurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.widgets = []
        self.record = DatasetRecord("local_glow", "Glow sample", "/tmp/glow-sample")
        self.sequences = [
            DatasetRecord(f"local_glow_{number}", f"Sequence {number}", "/tmp/glow-sample")
            for number in (1, 2)
        ]

    def tearDown(self):
        for widget in reversed(self.widgets):
            widget.close()
            widget.deleteLater()
        self.app.processEvents()

    def show_card(self, card, size=(740, 300)):
        self.widgets.append(card)
        card.resize(*size)
        card.show()
        self.app.processEvents()
        card.clearFocus()
        QtWidgets.QApplication.sendEvent(card, QtCore.QEvent(QtCore.QEvent.Leave))
        card._glow_animation.stop()
        card._set_glow_progress(0.0)
        return card

    def click_at(self, card, position):
        # Hit-test the actual child at the pointer, including Qt's mouse
        # transparency flags. Sending every click to the outer card would
        # miss regressions where a decorative child swallowed user input.
        target = card.childAt(position) or card
        local = target.mapFromGlobal(card.mapToGlobal(position))
        QtTest.QTest.mouseClick(target, QtCore.Qt.LeftButton, pos=local)
        self.app.processEvents()

    @staticmethod
    def child_center(card, child):
        return card.mapFromGlobal(child.mapToGlobal(child.rect().center()))

    def test_available_preview_click_opens_once_and_missing_preview_does_not(self):
        card = self.show_card(DatasetCard(self.record))
        opened = []
        chosen = []
        card.activated.connect(opened.append)
        card.choosePathRequested.connect(chosen.append)
        card.set_preview_error()
        card.set_path_available()
        self.click_at(card, self.child_center(card, card.preview_label))
        self.assertEqual(opened, [self.record])

        card.set_path_missing()
        self.app.processEvents()
        self.click_at(card, self.child_center(card, card.lost_label))
        self.assertEqual(opened, [self.record])
        self.click_at(card, self.child_center(card, card.choose_button))
        self.assertEqual(chosen, [self.record.dataset_id])
        self.assertEqual(opened, [self.record])

    def test_group_preview_and_folder_button_keep_separate_actions(self):
        card = self.show_card(DatasetGroupCard(self.record, self.sequences))
        for sequence in self.sequences:
            card.set_missing(sequence, "Sample preview")
        opened = []
        chosen = []
        card.activated.connect(opened.append)
        card.choosePathRequested.connect(chosen.append)
        preview = card.preview_labels[self.sequences[0].dataset_id]
        self.click_at(card, self.child_center(card, preview))
        self.assertEqual(opened, [self.record])
        self.click_at(card, self.child_center(card, card.choose_button))
        self.assertEqual(chosen, [self.record.dataset_id])
        self.assertEqual(opened, [self.record])

    def test_keyboard_open_obeys_single_card_path_availability(self):
        card = self.show_card(DatasetCard(self.record))
        opened = []
        card.activated.connect(opened.append)
        card.set_path_available()
        QtTest.QTest.keyClick(card, QtCore.Qt.Key_Return)
        self.assertEqual(opened, [self.record])
        card.set_path_missing()
        QtTest.QTest.keyClick(card, QtCore.Qt.Key_Space)
        self.assertEqual(opened, [self.record])

    def test_hover_reversal_starts_at_current_value_and_settles(self):
        surface = self.show_card(GradientCardSurface())
        QtWidgets.QApplication.sendEvent(surface, QtCore.QEvent(QtCore.QEvent.Enter))
        animation = surface._glow_animation
        self.assertEqual(animation.state(), QtCore.QAbstractAnimation.Running)
        animation.setCurrentTime(150)
        previous = surface._glow_progress
        self.assertGreater(previous, 0.0)
        QtWidgets.QApplication.sendEvent(surface, QtCore.QEvent(QtCore.QEvent.Leave))
        self.assertAlmostEqual(surface._glow_progress, previous, places=6)
        self.assertAlmostEqual(float(animation.startValue()), previous, places=6)
        animation.setCurrentTime(animation.duration())
        self.assertAlmostEqual(surface._glow_progress, 0.0, places=6)
        self.assertEqual(animation.state(), QtCore.QAbstractAnimation.Stopped)
        QtWidgets.QApplication.sendEvent(surface, QtCore.QEvent(QtCore.QEvent.Enter))
        animation.setCurrentTime(animation.duration())
        self.assertAlmostEqual(surface._glow_progress, 1.0, places=6)
        self.assertEqual(animation.state(), QtCore.QAbstractAnimation.Stopped)

    def test_hiding_stops_hover_animation_immediately(self):
        surface = self.show_card(GradientCardSurface())
        QtWidgets.QApplication.sendEvent(surface, QtCore.QEvent(QtCore.QEvent.Enter))
        surface._glow_animation.setCurrentTime(180)
        self.assertGreater(surface._glow_progress, 0.0)
        surface.hide()
        self.assertEqual(surface._glow_animation.state(), QtCore.QAbstractAnimation.Stopped)
        self.assertEqual(surface._glow_progress, 0.0)
        self.assertFalse(surface._glow_hovered)

    def test_preview_lifecycle_pauses_glow_for_both_card_types(self):
        cards = [DatasetCard(self.record), DatasetGroupCard(self.record, self.sequences)]
        for card in cards:
            with self.subTest(card=type(card).__name__):
                self.show_card(card)
                card.set_animation_running(True)
                QtWidgets.QApplication.sendEvent(card, QtCore.QEvent(QtCore.QEvent.Enter))
                card._glow_animation.setCurrentTime(180)
                self.assertGreater(card._glow_progress, 0.0)
                card.set_animation_running(False)
                self.assertEqual(card._glow_animation.state(), QtCore.QAbstractAnimation.Stopped)
                self.assertEqual(card._glow_progress, 0.0)
                self.assertFalse(card._preview_loading_timer.isActive())
                card.set_animation_running(True)
                QtWidgets.QApplication.sendEvent(card, QtCore.QEvent(QtCore.QEvent.Enter))
                self.assertEqual(card._glow_animation.state(), QtCore.QAbstractAnimation.Running)

    def test_long_title_and_folder_controls_fit_minimum_and_wide_cards(self):
        long_record = DatasetRecord(
            "local_long", "MDA231 human breast carcinoma cells infected with a pMSCV vector "
            "including the GFP sequence, embedded in a collagen matrix", "/tmp/glow-sample"
        )
        for cls in (DatasetCard, DatasetGroupCard):
            card = cls(long_record) if cls is DatasetCard else cls(long_record, self.sequences)
            self.show_card(card)
            card.set_animation_running(False)
            for width, height in ((420, 270), (900, 320)):
                with self.subTest(card=cls.__name__, size=(width, height)):
                    card.resize(width, height)
                    self.app.processEvents()
                    title = card.title_label
                    self.assertTrue(title.parentWidget().rect().contains(title.geometry()))
                    self.assertGreaterEqual(title.height(), title.heightForWidth(title.width()))
                    if cls is DatasetGroupCard:
                        button = card.choose_button
                        top_left = card.mapFromGlobal(button.mapToGlobal(QtCore.QPoint()))
                        self.assertTrue(card.rect().contains(QtCore.QRect(top_left, button.size())))
                    self.assertGreaterEqual(card.layout().contentsMargins().left(), card.HALO_MARGIN)

    def test_rim_halo_and_hover_render_at_both_pixel_densities_and_themes(self):
        original_style = self.app.styleSheet()
        original_palette = self.app.palette()
        original_theme = self.app.property("cellGenesisTheme")
        surface = self.show_card(GradientCardSurface(), (740, 300))
        try:
            for theme in ("dark", "light"):
                apply_theme(self.app, theme)
                for dpr in (1.0, 2.0):
                    with self.subTest(theme=theme, dpr=dpr):
                        surface._set_glow_progress(0.0)
                        idle = surface._render_surface(dpr).toImage()
                        self.assertEqual(idle.size(), QtCore.QSize(int(740 * dpr), int(300 * dpr)))

                        def color(image, x, y):
                            return image.pixelColor(round(x * dpr), round(y * dpr))

                        self.assertEqual(color(idle, 0, 0).alpha(), 0)
                        self.assertEqual(color(idle, 370, 150).alpha(), 255)
                        self.assertGreater(color(idle, 9, 150).alpha(), 0)
                        rim = [color(idle, x, surface.HALO_MARGIN) for x in range(80, 660, 40)]
                        self.assertTrue(all(value.alpha() > 150 for value in rim))
                        self.assertGreater(len({value.rgb() for value in rim}), 8)
                        self.assertTrue(all(value.saturation() > 80 for value in rim))
                        surface._set_glow_progress(1.0)
                        hovered = surface._render_surface(dpr).toImage()
                        self.assertNotEqual(idle, hovered)
                        self.assertGreaterEqual(color(hovered, 9, 150).alpha(), color(idle, 9, 150).alpha())
        finally:
            self.app.setStyleSheet(original_style)
            self.app.setPalette(original_palette)
            self.app.setProperty("cellGenesisTheme", original_theme)


if __name__ == "__main__":
    unittest.main()
