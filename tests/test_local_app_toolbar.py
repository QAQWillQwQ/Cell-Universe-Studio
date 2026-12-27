from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cell_genesis_test_cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cell_genesis_numba_test")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from celluniverse_napari_app.app.local_app import CellUniverseLocalApp
from celluniverse_napari_app.ui.theme import DARK_THEME, LIGHT_THEME, apply_theme
from celluniverse_napari_app.ui.visual_shell import AnimatedCellBackdrop, SharedWorkspaceSurface


class LocalAppToolbarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        apply_theme(self.app, "dark")
        self.window = CellUniverseLocalApp()
        self.window.resize(1024, 720)
        self.window.show()
        self.app.processEvents()
        self.toolbar = self.window.findChild(QtWidgets.QToolBar, "AppearanceBar")
        self.navigation_area = self.toolbar.findChild(QtWidgets.QWidget, "NavigationArea")
        self.navigation_buttons = self.toolbar.findChild(QtWidgets.QWidget, "NavigationButtons")
        self.appearance_controls = self.toolbar.findChild(QtWidgets.QWidget, "AppearanceControls")

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_diagnostics_opens_as_embedded_page_and_reuses_navigation(self) -> None:
        from celluniverse_napari_app.replay.hayes_replay import HayesReplayWindow
        from celluniverse_napari_app.editor.initial_state_tool import _redirect_napari_appdirs_to_tmp
        _redirect_napari_appdirs_to_tmp()
        from napari.components import ViewerModel
        with patch('celluniverse_napari_app.editor.synced_review._create_viewer',
                   side_effect=lambda: (ViewerModel(ndisplay=3), QtWidgets.QWidget())):
            page = self.window.open_page('diagnostics')
        try:
            self.assertIsInstance(page, HayesReplayWindow)
            self.assertFalse(page.isWindow())
            self.assertIn('diagnostics', self.window.nav_buttons)
            self.assertIsInstance(page.context_provider(), dict)
            with patch.object(page, 'choose_trace') as choose:
                self.assertIs(self.window.open_algorithm_diagnostics(saved=True), page)
                choose.assert_called_once()
            page._playing = True
            self.window.open_page('home')
            self.app.processEvents()
            self.assertFalse(page._playing)
        finally:
            page.close()

    def test_toolbar_groups_use_compact_explicit_spacing(self) -> None:
        self.assertIsNotNone(self.toolbar)
        self.assertEqual(self.navigation_area.layout().spacing(), 12)
        self.assertEqual(self.navigation_buttons.layout().spacing(), 6)
        self.assertEqual(self.appearance_controls.layout().spacing(), 6)

        title = self.navigation_area.findChild(QtWidgets.QLabel, "AppTitle")
        title_gap = self.navigation_buttons.x() - (title.x() + title.width())
        appearance_label = self.appearance_controls.findChild(QtWidgets.QLabel, "MutedLabel")
        appearance_gap = self.window.theme_combo.x() - (
            appearance_label.x() + appearance_label.width()
        )
        if title.isVisible():
            self.assertEqual(title_gap, 12)
        self.assertEqual(appearance_gap, 6)

        buttons = list(self.window.nav_buttons.values())
        for previous, following in zip(buttons, buttons[1:]):
            left = previous.mapTo(self.toolbar, previous.rect().topRight()).x()
            right = following.mapTo(self.toolbar, following.rect().topLeft()).x()
            self.assertEqual(right - left - 1, 6)
        self.assertTrue(all(button.height() <= 30 for button in buttons))
        # 38 was the old cap and it is what squeezed the tabs onto the bottom
        # border. Keep the bar compact, but never tighter than its own hint.
        self.assertLessEqual(self.toolbar.height(), 52)
        self.assertGreaterEqual(self.toolbar.height(), 46)

    def test_theme_selector_is_compact(self) -> None:
        combo = self.window.theme_combo
        self.assertGreaterEqual(combo.width(), 76)
        self.assertLessEqual(combo.width(), 90)
        self.assertLessEqual(combo.height(), 30)
        self.assertEqual(combo.sizePolicy().horizontalPolicy(), QtWidgets.QSizePolicy.Fixed)

    def test_initializer_group_stays_reachable_at_each_toolbar_width(self) -> None:
        window = self.window
        entries = [(str(i), f"Pos{i}", f"/datasets/Pos{i}") for i in range(12)]
        window.set_initializer_tabs(entries, "3")
        strip = window.initializer_tabs
        for width in (1680, 1024, 590, 406):
            window.resize(width, 700)
            self.app.processEvents()
            self.assertTrue(strip.isVisible(), width)
            controls = [*window.nav_buttons.values(), window.theme_combo, window.visual_style_combo]
            controls.append(strip.add_button)
            if strip.overflow.isVisible():
                controls.append(strip.overflow)
            for control in controls:
                center = control.mapTo(self.toolbar, control.rect().center())
                self.assertIs(self.toolbar.childAt(center), control, (width, control.objectName()))
        window.nav_buttons["initializer"].click()
        if strip._reveal.state() == QtCore.QAbstractAnimation.Running:
            self.assertTrue(QtTest.QSignalSpy(strip.revealFinished).wait(1000))
        self.assertTrue(strip.isHidden())
        self.assertEqual(window.pages.currentIndex(), window.page_keys["initializer"])
        window.nav_buttons["home"].click()
        window.nav_buttons["initializer"].click()
        if strip._reveal.state() == QtCore.QAbstractAnimation.Running:
            self.assertTrue(QtTest.QSignalSpy(strip.revealFinished).wait(1000))
        self.assertTrue(strip.isVisible())
        self.assertEqual(window.pages.currentIndex(), window.page_keys["initializer"])
        window.set_initializer_tabs([], None)
        window.nav_buttons["initializer"].click()
        self.assertTrue(strip.isHidden())

    def test_dataset_growth_reclaims_space_from_page_titles(self) -> None:
        window = self.window
        window.resize(1680, 700)
        window.open_page("initializer")
        strip = window.initializer_tabs
        chip = window.nav_buttons["initializer"]
        other_pages = [button for key, button in window.nav_buttons.items() if key != "initializer"]
        entries = [(str(i), f"Pos{i}", f"/datasets/Pos{i}") for i in range(1, 13)]

        widths, labels = [], []
        for count in (1, 4, 8, 12):
            window.set_initializer_tabs(entries[:count], "2")
            self.app.processEvents()
            self.assertEqual(strip.tabs.count(), count)
            labels.append(sum(bool(button._visible_label()) for button in other_pages))
            self.assertIn(labels[-1], (0, len(other_pages)))
            self.assertEqual(bool(chip._visible_label()), bool(labels[-1]))
            widths.append(strip.width())
            self.assertTrue(all(button.isVisible() and button.accessibleName() for button in other_pages))
            self.assertTrue(strip.add_button.isVisible())
            chip_right = chip.mapTo(self.toolbar, chip.rect().topRight()).x()
            tabs_left = strip.mapTo(self.toolbar, strip.rect().topLeft()).x()
            self.assertEqual(chip_right + 1, tabs_left)
            if count == 4:
                self.assertTrue(all(strip.tabs.rect().contains(strip.tabs.tabRect(i)) for i in range(count)))
        self.assertGreater(widths[-1], widths[1])
        self.assertEqual(labels[0], len(other_pages))
        self.assertEqual(labels[-1], 0)
        chip.click()
        if strip._reveal.state() == QtCore.QAbstractAnimation.Running:
            self.assertTrue(QtTest.QSignalSpy(strip.revealFinished).wait(1000))
        self.assertFalse(strip.isVisible())
        self.assertEqual(chip.text(), "Cell Initializer")
        self.assertGreater(sum(bool(button._visible_label()) for button in other_pages), labels[-1])
        chip.click()
        if strip._reveal.state() == QtCore.QAbstractAnimation.Running:
            self.assertTrue(QtTest.QSignalSpy(strip.revealFinished).wait(1000))
        self.assertTrue(strip.isVisible())
        self.assertEqual(strip.tabs.count(), len(entries))
        self.assertEqual(strip.tabs.tabData(strip.tabs.currentIndex()), "2")
        window.resize(2400, 900)
        window.set_initializer_tabs([(str(i), f"Position {i} replicate A", "") for i in range(24)], "2")
        self.app.processEvents()
        self.assertGreater(self.toolbar.width(), 1680)
        self.assertGreater(strip.width(), widths[-1])

    def test_monitor_titles_and_controls_still_target_their_pages_from_home(self) -> None:
        window = self.window
        window.resize(1680, 700)
        window.nav_buttons["monitor"].click()
        tabs = window.pages.currentWidget()
        first = tabs.currentWidget()
        first.assisted_panel.dataset.setText("Pos3")
        strip = window.monitor_strip
        self.assertEqual(strip.tabs.tabText(0), "Pos3")
        strip.add_button.click()
        second = tabs.currentWidget()
        self.assertIsNot(second, first)
        second.assisted_panel.dataset.setText("Pos4")

        window.nav_buttons["home"].click()
        first.assisted_panel.dataset.setText("Pos8")
        self.app.processEvents()
        self.assertEqual([strip.tabs.tabText(i) for i in range(2)], ["Pos8", "Pos4"])
        self.assertEqual(strip.tabs.currentIndex(), 1)
        self.assertEqual(window.pages.currentIndex(), window.page_keys["home"])
        self.assertTrue(strip.tabs.isVisible())
        QtTest.QTest.mouseClick(strip.tabs, QtCore.Qt.LeftButton, pos=strip.tabs.tabRect(0).center())
        self.assertIs(window.pages.currentWidget(), tabs)
        self.assertIs(tabs.currentWidget(), first)

        window.nav_buttons["home"].click()
        QtTest.QTest.mouseClick(strip.add_button, QtCore.Qt.LeftButton)
        self.assertIs(window.pages.currentWidget(), tabs)
        self.assertEqual(tabs.count(), 3)
        self.assertIsNot(tabs.currentWidget(), first)
        self.assertIsNot(tabs.currentWidget(), second)
        self.assertEqual(strip.tabs.currentIndex(), 2)

    def test_raw_dataset_drop_returns_to_owning_monitor_ready_to_run(self) -> None:
        window = self.window
        self.assertNotIn("monitor", window.page_keys)
        with tempfile.TemporaryDirectory() as tmp:
            folders = [Path(tmp) / name / "SPIMA" for name in ("Pos3", "Pos4", "Pos8")]
            for folder in folders:
                folder.mkdir(parents=True)
                for frame in (1, 2):
                    (folder / f"SPIMA_t{frame:03}.tif").touch()

            def wait_for_input(monitor, folder):
                deadline = QtCore.QDeadlineTimer(5000)
                while monitor._continuation_task is not None and not deadline.hasExpired():
                    QtTest.QTest.qWait(10)
                self.app.processEvents()
                self.assertEqual(Path(monitor.assisted_panel.input_dir.text()), folder.resolve())
                self.assertTrue(monitor.assisted_panel.start_button.isEnabled())

            window.open_monitor_dataset(str(folders[0]))
            tabs = window.pages.currentWidget()
            first = tabs.currentWidget()
            wait_for_input(first, folders[0])
            self.assertEqual(tabs.count(), 1)
            first.live_views.open_sync()
            window.open_monitor_dataset(str(folders[1]))
            second = tabs.currentWidget()
            wait_for_input(second, folders[1])
            self.assertEqual(tabs.count(), 2)
            self.assertTrue(first.live_views.sync_is_open())
            first.sidebar_host.set_expanded(False)
            child = QtWidgets.QLineEdit(first.live_views._detail_slot)
            child.setAcceptDrops(True)
            mime = QtCore.QMimeData()
            mime.setUrls([QtCore.QUrl.fromLocalFile(str(folders[2]))])
            enter = QtGui.QDragEnterEvent(QtCore.QPoint(1, 1), QtCore.Qt.CopyAction, mime,
                                          QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
            self.app.sendEvent(child, enter)
            self.assertTrue(enter.isAccepted())
            drop = QtGui.QDropEvent(QtCore.QPointF(1, 1), QtCore.Qt.CopyAction, mime,
                                    QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
            self.app.sendEvent(child, drop)
            self.assertTrue(drop.isAccepted())
            wait_for_input(first, folders[2])
            self.assertFalse(first.live_views.sync_is_open())
            self.assertIs(window.pages.currentWidget(), tabs)
            self.assertIs(tabs.currentWidget(), first)
            self.assertTrue(first.assisted_panel.start_button.isVisible())
            self.assertEqual(Path(second.assisted_panel.input_dir.text()), folders[1].resolve())
            self.assertEqual(window.monitor_strip.tabs.tabText(0), "Pos8")

    def test_toolbar_groups_do_not_overlap_at_1024_pixels(self) -> None:
        navigation_right = self.navigation_area.mapTo(
            self.toolbar, self.navigation_area.rect().topRight()
        ).x()
        appearance_left = self.appearance_controls.mapTo(
            self.toolbar, self.appearance_controls.rect().topLeft()
        ).x()
        appearance_right = self.appearance_controls.mapTo(
            self.toolbar, self.appearance_controls.rect().topRight()
        ).x()

        self.assertLess(navigation_right, appearance_left)
        self.assertLess(appearance_right, self.toolbar.width())
        self.assertTrue(self.navigation_area.isVisible())
        self.assertTrue(self.appearance_controls.isVisible())
        self.assertTrue(all(button.isVisible() for button in self.window.nav_buttons.values()))

    def test_navigation_selection_behavior_is_unchanged(self) -> None:
        self.window.open_page("initializer")
        checked = [key for key, button in self.window.nav_buttons.items() if button.isChecked()]
        self.assertEqual(checked, ["initializer"])

    def test_initializer_is_prewarmed_but_optional_pages_stay_lazy(self) -> None:
        self.assertEqual(set(self.window.page_keys), {"home", "initializer"})
        self.assertEqual(self.window.pages.count(), 2)
        self.assertIsNotNone(self.window._existing_initializer())
        self.assertTrue(callable(self.window.page_factories["monitor"]))
        self.assertTrue(callable(self.window.page_factories["lineage_creator"]))

    def test_lineage_creator_navigation_and_initializer_entry_share_one_page(self) -> None:
        initializer = self.window._existing_initializer()
        with patch("celluniverse_napari_app.tracking.lineage_creator.LineageCreatorPage.showEvent", return_value=None):
            initializer.open_auto_lineage()
            index = self.window.page_keys["lineage_creator"]
            page = self.window.pages.widget(index)
            self.assertIsNot(page.editor, initializer)
            self.assertEqual(page.editor._workspace_id, "main_lineage_creator")
            self.assertEqual(self.window.pages.currentIndex(), index)
            self.window.nav_buttons["lineage_creator"].click()
            self.assertIs(self.window.pages.widget(index), page)
            with patch.object(page, "prepare_for_application_close", return_value=False) as guard:
                self.window.close()
                guard.assert_called_once()
                self.assertTrue(self.window.isVisible())

    def test_all_pages_share_one_animated_background(self) -> None:
        self.assertIsInstance(self.window.workspace_surface, SharedWorkspaceSurface)
        self.assertIsInstance(self.window.workspace_surface.backdrop, AnimatedCellBackdrop)
        self.assertIs(self.window.workspace_surface.pages, self.window.pages)
        self.assertEqual(
            len(self.window.findChildren(AnimatedCellBackdrop)),
            1,
        )

    def test_default_aurora_runs_across_workspaces(self) -> None:
        backdrop = self.window.workspace_surface.backdrop
        home = self.window.pages.widget(self.window.page_keys["home"])
        home._apply_home_layout("layered")
        self.assertFalse(backdrop._running_requested)
        home._apply_home_layout("classic")
        self.assertTrue(backdrop._running_requested)

        self.window.open_page("initializer")
        self.assertEqual(backdrop.wallpaper, "aurora")
        self.assertTrue(backdrop._running_requested)

        with patch(
            "celluniverse_napari_app.datasets.dataset_gallery.DatasetGalleryPage.start_missing_previews"
        ):
            self.window.open_page("gallery")
        self.assertTrue(backdrop._running_requested)

        self.window.open_page("home")
        self.assertTrue(backdrop._running_requested)

    def test_backdrop_resize_leaves_gif_at_its_source_resolution(self) -> None:
        backdrop = self.window.workspace_surface.backdrop
        movie = Mock()
        backdrop._movie = movie
        try:
            event = QtGui.QResizeEvent(QtCore.QSize(3200, 2000), backdrop.size())
            backdrop.resizeEvent(event)
            movie.setScaledSize.assert_not_called()
        finally:
            backdrop._movie = None

    def test_home_function_cards_are_registered_as_glass_surfaces(self) -> None:
        home = self.window.pages.widget(self.window.page_keys["home"])
        cards = home.findChildren(QtWidgets.QFrame, "HomeCard")
        storage = home.findChild(QtWidgets.QFrame, "StorageManagerCard")
        self.assertEqual(len(cards), 3)
        self.assertTrue(all(bool(card.property("pageGlassSurface")) for card in cards))
        self.assertTrue(bool(storage.property("pageGlassSurface")))

    def test_initializer_prepares_glass_before_page_switch(self) -> None:
        initializer = self.window._existing_initializer()
        with patch.object(initializer, "prepare_native_glass_before_show") as prepare:
            page = self.window.open_page("initializer")

        self.assertIs(page, initializer)
        prepare.assert_called_once_with()
        self.assertIs(self.window.pages.currentWidget(), initializer)

    def test_initializer_resyncs_cached_glass_after_page_switch(self) -> None:
        initializer = self.window._existing_initializer()
        with patch.object(initializer, "synchronize_native_glass_after_show") as sync:
            self.window.open_page("initializer")
            self.app.processEvents()

        sync.assert_called_once_with()

    def test_initializer_page_show_queues_canvas_refresh(self) -> None:
        initializer = self.window._existing_initializer()
        with patch.object(
            self.window,
            "_queue_initializer_display_refresh",
        ) as queue_refresh:
            self.window.open_page("initializer")
            self.app.processEvents()

        queue_refresh.assert_called_once_with(initializer, delays=(0, 96), redraw_only=True)

    def test_tab_reactivation_preserves_glass_and_times_the_next_event_turn(self) -> None:
        editor = self.window._existing_initializer()
        key = self.window._active_initializer_id
        self.window.set_initializer_tabs([(key, "488", "488")], key)
        with patch("celluniverse_napari_app.app.local_app.record_event") as event, \
                patch.object(editor, "prepare_native_glass_before_show") as prepare, \
                patch.object(self.window, "_refresh_initializer_tabs") as rebuild:
            self.assertIs(self.window._select_initializer_tab(key), editor)
            self.app.processEvents()
            self.assertIs(self.window._select_initializer_tab(key), editor)
            self.app.processEvents()
        prepare.assert_called_once()
        rebuild.assert_not_called()
        timings = [call.kwargs for call in event.call_args_list if call.args[0] == "page_switch"]
        self.assertEqual([t["switching"] for t in timings if t["stage"] == "visible"], [True, False])
        resumed = [t for t in timings if t["stage"] == "event_loop"]
        self.assertEqual(len(resumed), 1)
        self.assertGreaterEqual(resumed[0]["waiting_ms"], 0)
        self.assertEqual(resumed[0]["instance"], hex(id(editor)))

    def test_visible_tab_resumes_canvas_without_reloading_image_layers(self) -> None:
        editor = self.window.open_page("initializer")
        self.app.processEvents()
        serial = self.window._initializer_display_refresh_serial
        canvas = SimpleNamespace(native=editor)
        with patch.object(editor, "_napari_qt_viewer_widget", return_value=SimpleNamespace(canvas=canvas)), \
                patch.object(editor, "_schedule_display_refresh") as full, \
                patch("celluniverse_napari_app.runtime.canvas_refresh.request_canvas_redraw",
                      return_value=True) as redraw:
            self.window._deliver_initializer_display_refresh(editor, serial, redraw_only=True)
            redraw.assert_called_once_with(canvas, native=editor, resume=True)
            full.assert_not_called()
            redraw.return_value = False
            self.window._deliver_initializer_display_refresh(editor, serial, redraw_only=True)
            full.assert_called_once()

    def test_visible_initializer_refresh_skips_hidden_page(self) -> None:
        initializer = self.window._existing_initializer()
        with patch.object(initializer, "_schedule_display_refresh") as refresh:
            self.window._initializer_display_refresh_serial = 7
            self.window._deliver_initializer_display_refresh(initializer, 7)
            refresh.assert_not_called()

            self.window.pages.setCurrentWidget(initializer)
            self.app.processEvents()
            refresh.reset_mock()
            self.window._deliver_initializer_display_refresh(initializer, 7)

        refresh.assert_called_once_with()

    def test_gallery_dataset_load_queues_fresh_visible_refresh_batch(self) -> None:
        initializer = self.window._existing_initializer()
        prepared = SimpleNamespace(
            record=SimpleNamespace(tiff_path=Path("/tmp/gallery-dataset"), geff=None,
                                   dataset_id="pos4", title="Pos4"),
            ground_truth_points_tzyx=None,
            ground_truth_node_ids=None,
            ground_truth_source=None,
            tiff_paths=(Path("/tmp/gallery-dataset/t000.tif"),),
            first_volume=None,
        )
        self.window._dataset_preparation_request_serial = 4
        self.window._gallery_request_serial = 4
        with patch.object(
            initializer,
            "open_gallery_dataset",
            return_value=True,
        ) as load, patch.object(
            self.window,
            "_queue_initializer_display_refresh",
        ) as queue_refresh, patch.object(
            self.window,
            "_close_dataset_progress_dialog",
        ):
            self.window._apply_prepared_gallery_dataset(initializer, prepared)

        load.assert_called_once()
        queue_refresh.assert_called_once_with(initializer)

    def test_gallery_page_is_lazy_and_reused(self) -> None:
        with patch(
            "celluniverse_napari_app.datasets.dataset_gallery.DatasetGalleryPage.start_missing_previews"
        ), patch("celluniverse_napari_app.ui.loading_indicators.page_loading") as loader:
            first = self.window.open_page("gallery")
            self.window.open_page("home")
            second = self.window.open_page("gallery")

        loader.assert_called_once_with(self.window, "Opening page…")
        self.assertIs(first, second)
        self.assertEqual(self.window.pages.count(), 3)
        self.assertTrue(self.window.nav_buttons["gallery"].isChecked())

    def test_navigation_button_signals_keep_their_page_keys(self) -> None:
        opened_pages: list[str] = []
        self.window.open_page = opened_pages.append

        self.window.nav_buttons["video"].click()

        self.assertEqual(opened_pages, ["video"])

    def test_theme_selector_still_applies_both_themes(self) -> None:
        dark_index = self.window.theme_combo.findData("dark")
        self.window.theme_combo.setCurrentIndex(dark_index)
        self.app.processEvents()
        self.assertEqual(
            self.app.palette().color(QtGui.QPalette.Window).name(),
            DARK_THEME.window,
        )

        light_index = self.window.theme_combo.findData("light")
        self.window.theme_combo.setCurrentIndex(light_index)
        self.app.processEvents()

        self.assertEqual(self.window.theme_combo.currentData(), "light")
        self.assertEqual(
            self.app.palette().color(QtGui.QPalette.Window).name(),
            LIGHT_THEME.window,
        )
        self.assertEqual(self.app.property("cellGenesisTheme"), "light")

    def test_system_theme_follows_current_macos_appearance(self) -> None:
        system_index = self.window.theme_combo.findData("system")
        with patch(
            "celluniverse_napari_app.app.local_app.system_uses_dark_appearance",
            return_value=False,
        ), patch.object(self.window, "_refresh_all_glass_materials") as refresh:
            self.window.theme_combo.setCurrentIndex(system_index)
            self.window._apply_selected_theme(force=True)
            self.app.processEvents()

        self.assertEqual(self.window.theme_combo.currentData(), "system")
        self.assertEqual(
            self.app.palette().color(QtGui.QPalette.Window).name(),
            LIGHT_THEME.window,
        )
        refresh.assert_called()

    def test_system_appearance_change_reapplies_theme_once(self) -> None:
        system_index = self.window.theme_combo.findData("system")
        self.window.theme_combo.setCurrentIndex(system_index)
        self.window._effective_theme_name = "dark"

        with patch(
            "celluniverse_napari_app.app.local_app.system_uses_dark_appearance",
            return_value=False,
        ), patch("celluniverse_napari_app.app.local_app.apply_theme") as apply:
            self.window._refresh_system_appearance()

        apply.assert_called_once_with(self.app, "light")


if __name__ == "__main__":
    unittest.main()


class ToolbarHeightTests(unittest.TestCase):
    """The tab row must not be squeezed against the bar's bottom border.

    A fixed height of 38 was six pixels under what the bar needs, so the tabs
    ended one pixel above the border and read as clipped by the page below.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_bar_is_at_least_as_tall_as_it_asks_to_be(self) -> None:
        from celluniverse_napari_app.app.local_app import CellUniverseLocalApp

        window = CellUniverseLocalApp()
        window.resize(1200, 800)
        window.show()
        self.app.processEvents()
        try:
            toolbar = window.appearance_toolbar
            button = window.nav_buttons["initializer"]
            top = button.mapTo(toolbar, QtCore.QPoint(0, 0)).y()
            self.assertGreaterEqual(
                toolbar.height(),
                46,
                "the tab row needs the taller bar to clear the bottom border",
            )
            self.assertGreaterEqual(
                toolbar.rect().bottom() - (top + button.height()),
                4,
                "tabs are sitting on the bottom border again",
            )
        finally:
            window.close()
            window.deleteLater()

    def test_navigation_floats_over_layered_home_and_clears_classic_controls(self) -> None:
        from celluniverse_napari_app.app.local_app import CellUniverseLocalApp

        window = CellUniverseLocalApp()
        window.resize(1200, 800)
        window.show()
        self.app.processEvents()
        try:
            toolbar = window.appearance_toolbar
            surface = window.centralWidget()
            home = window.open_page("home")
            home._apply_home_layout("layered")
            self.assertIs(toolbar.parentWidget(), surface)
            self.assertEqual(window.pages.geometry(), surface.rect())
            self.assertGreater(toolbar.y(), 0)
            self.assertGreater(toolbar.x(), 0)
            self.assertGreater(home.layered_card._navigation_inset, toolbar.geometry().bottom())
            for width in (1680, 1024, 590, 406):
                window.resize(width, 750)
                self.app.processEvents()
                controls = [*window.nav_buttons.values(), window.theme_combo, window.visual_style_combo]
                for control in controls:
                    center = control.mapTo(surface, control.rect().center())
                    self.assertTrue(toolbar.geometry().contains(center), (width, control.objectName()))
                    self.assertIs(surface.childAt(center), control)
            home._apply_home_layout("classic")
            self.assertGreater(window.pages.y(), toolbar.geometry().bottom())
            toolbar.hide()
            self.assertEqual(window.pages.geometry(), surface.rect())
            toolbar.show()
            self.assertGreater(window.pages.y(), toolbar.geometry().bottom())

            window.resize(1200, 800)
            editor = window.open_page("initializer")
            self.app.processEvents()
            self.assertEqual(window.pages.geometry(), surface.rect())
            self.assertLess(editor.viewer_host.mapTo(surface, QtCore.QPoint()).y(), toolbar.geometry().bottom())
            for widget in (editor.control_panel, editor.control_panel_toggle_button):
                self.assertGreater(widget.mapTo(surface, QtCore.QPoint()).y(), toolbar.geometry().bottom())
            editor.set_workspace_fullscreen(True)
            self.assertTrue(toolbar.isHidden())
            self.assertEqual(editor._navigation_inset, 0)
            editor.set_workspace_fullscreen(False)
            self.assertFalse(toolbar.isHidden())
            self.assertGreater(editor._navigation_inset, toolbar.geometry().bottom())
        finally:
            window.close()
            window.deleteLater()


class ExtraWindowTests(unittest.TestCase):
    """An extra 3D window is the whole app, not a bare editor.

    It used to be a StandaloneInitializerWindow holding only the builder, so
    it had no navigation and the only way to reach another dataset was to
    drag a TIFF onto it.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def make_window(self, number=None):
        from celluniverse_napari_app.app.local_app import CellUniverseLocalApp

        # These are shell routing tests. A real editor starts unrelated screen
        # observers and recovery UI, which must not influence this fixture.
        with patch.object(CellUniverseLocalApp, "_build_initializer_panel", side_effect=QtWidgets.QWidget):
            window = CellUniverseLocalApp(workspace_number=number)
        self.addCleanup(window.deleteLater)
        return window

    def test_extra_window_has_every_page_tab(self) -> None:
        window = self.make_window(3)
        self.assertEqual(
            set(window.nav_buttons),
            {"home", "gallery", "initializer", "lineage_creator", "monitor", "diagnostics", "video"},
        )

    def test_extra_window_can_reach_the_gallery(self) -> None:
        window = self.make_window(3)
        self.assertIsNotNone(window.open_page("gallery"))

    def test_extra_window_keeps_its_own_draft_identity(self) -> None:
        """Two windows editing the same dataset must not share a recovery file."""

        window = self.make_window(3)
        self.assertEqual(window._workspace_id, "window_3")
        self.assertEqual(self.make_window()._workspace_id, "main")

    def test_extra_window_is_titled_by_its_number(self) -> None:
        self.assertEqual(
            self.make_window(4).windowTitle(), "Cell Universe Studio · Window 4"
        )
        self.assertEqual(self.make_window().windowTitle(), "Cell Universe Studio")

    def test_only_home_and_initializer_are_built_up_front(self) -> None:
        """The heavy pages stay lazy, which is what keeps an extra window cheap."""

        window = self.make_window(3)
        self.assertEqual(set(window.page_keys), {"home", "initializer"})
        self.assertNotIn("webgl_tracks", window.page_factories)

    def test_archived_webgl_cannot_be_opened_by_an_old_callback(self) -> None:
        window = self.make_window()
        with patch.object(window, "_build_webgl_tracks_panel", side_effect=AssertionError("Must stay archived")):
            window.page_factories["webgl_tracks"] = window._build_webgl_tracks_panel
            self.assertIsNone(window.open_page("webgl_tracks"))
        self.assertNotIn("webgl_tracks", window.page_keys)
        home = window.pages.widget(window.page_keys["home"])
        self.assertFalse(any("WebGL" in button.text() for button in home.findChildren(QtWidgets.QPushButton)))


class HomePageImportTests(unittest.TestCase):
    """The context menu runs as a Qt slot, so it must never raise.

    It called open_page when HomePage stores _open_page, and on macOS an
    unhandled exception in a slot takes the process down instead of showing a
    dialog, so the app just vanished. These go through the real HomePage.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def make_home(self, opened):
        from celluniverse_napari_app.app.local_app import HomePage

        settings = QtCore.QSettings("CellGenesisStudioTest", "HomePageImportTests")
        page = HomePage(lambda key: opened.append(key) or self.fake_initializer, settings)
        self.addCleanup(page.deleteLater)
        return page

    @property
    def fake_initializer(self):
        imported: list = []
        self._imported = imported

        class FakeInitializer(QtWidgets.QWidget):
            def import_generated_files(self, paths):
                imported.append(list(paths))
                return True

        return FakeInitializer()

    def test_importing_reaches_the_initializer(self) -> None:
        from types import SimpleNamespace

        opened: list = []
        page = self.make_home(opened)
        records = [
            SimpleNamespace(path=Path("/tmp/a.json")),
            SimpleNamespace(path=Path("/tmp/b")),
        ]

        page._import_records_to_viewer(records)

        self.assertEqual(opened, ["initializer"])
        self.assertEqual(self._imported, [[Path("/tmp/a.json"), Path("/tmp/b")]])

    def test_a_failing_import_reports_instead_of_crashing(self) -> None:
        from types import SimpleNamespace

        opened: list = []
        page = self.make_home(opened)

        def boom(key):
            raise RuntimeError("page is gone")

        page._open_page = boom
        with patch.object(QtWidgets.QMessageBox, "critical", return_value=None) as shown:
            page._import_records_to_viewer([SimpleNamespace(path=Path("/tmp/a.json"))])
        self.assertTrue(shown.called, "a failure must surface, never take the app down")

    def test_the_menu_handler_survives_a_broken_selection(self) -> None:
        opened: list = []
        page = self.make_home(opened)

        def boom():
            raise RuntimeError("selection is gone")

        page._selected_storage_records = boom
        page._storage_context_menu(QtCore.QPoint(0, 0))
