"""Native shared controls keep actions and leave no opaque Qt backing plate."""
from contextlib import ExitStack
from unittest.mock import Mock, patch

from PyQt5 import QtCore, QtGui, QtTest, QtWidgets, sip

from celluniverse_napari_app.ui import native_glass
from celluniverse_napari_app.ui.cell_view_tools import CellViewButton
from celluniverse_napari_app.ui.dialog_glass import DialogGlassManager
from celluniverse_napari_app.ui.theme import apply_theme
from celluniverse_napari_app.ui.viewer_controls import (
    ViewerGlassToolButton, DimensionModeToolButton, FullscreenToolButton,
    CameraViewToolButton, NapariToolsButton, DiagnosticModeToolButton,
    OverlayVisibilityButton, NewViewerToolButton,
)


def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def transparent_render(widget):
    image = QtGui.QImage(widget.size(), QtGui.QImage.Format_ARGB32)
    image.fill(QtCore.Qt.transparent)
    widget.render(image, flags=QtWidgets.QWidget.DrawChildren)
    return image


def test_shared_buttons_native_pixels_and_active_states():
    application = app()
    old_style = application.styleSheet()
    old_palette = application.palette()
    apply_theme(application, 'dark')
    buttons = [DimensionModeToolButton(), FullscreenToolButton(), CameraViewToolButton(),
               NapariToolsButton(), DiagnosticModeToolButton(), OverlayVisibilityButton(),
               NewViewerToolButton(), CellViewButton('numbers'), CellViewButton('history'),
               ViewerGlassToolButton(symbol='arrow.triangle.branch'), ViewerGlassToolButton()]
    buttons[-1].setArrowType(QtCore.Qt.LeftArrow)
    symbols = ['rectangle', 'arrow.up.left.and.arrow.down.right', 'globe',
               'wrench.and.screwdriver', 'magnifyingglass', 'eye.slash', 'plus',
               'number', 'point.topleft.down.to.point.bottomright.curvepath',
               'arrow.triangle.branch', 'chevron.left']
    try:
        for button, symbol in zip(buttons, symbols):
            button.resize(30, 30)
            button.setToolTip('Shared 3D control')
            button.show()
            with patch.object(button._material, 'update', return_value=True) as native:
                image = transparent_render(button)
                assert native.call_args.kwargs['symbol'] == symbol
                assert button._material.role == 'viewer_button'
                # With native decoration active, Qt must not paint the old
                # black or simulated glass plate underneath it.
                assert image.pixelColor(15, 15).alpha() == 0
                assert DialogGlassManager._uses_native_tooltip(button)
                assert not button.testAttribute(QtCore.Qt.WA_NativeWindow)
            with patch.object(button._material, 'update', return_value=False):
                image = transparent_render(button)
                assert image.pixelColor(4, 15).alpha() > 0  # Complete plain fallback.
        eye = buttons[5]
        eye.set_observation_mode('image')
        with patch.object(eye._material, 'update', return_value=True) as native:
            transparent_render(eye)
            assert native.call_args.kwargs['active'] is True
        dimension = buttons[0]
        dimension.setCheckable(True)
        dimension.setChecked(True)
        with patch.object(dimension._material, 'update', return_value=True) as native:
            transparent_render(dimension)
            assert native.call_args.kwargs['symbol'] == 'square.3.layers.3d'
            assert native.call_args.kwargs['active'] is True
        history = buttons[8]
        history.history_mode = 2
        with patch.object(history._material, 'update', return_value=True) as native:
            transparent_render(history)
            assert native.call_args.kwargs['symbol'] == 'square.3.layers.3d'
    finally:
        for button in buttons:
            button.close(); sip.delete(button)
        application.setStyleSheet(old_style)
        application.setPalette(old_palette)


def test_monitor_run_uses_native_tooltip_and_leaves_corners_clear():
    from celluniverse_napari_app.diagnostics.assisted_monitor_panel import BusyRunButton
    application = app()
    button = BusyRunButton()
    try:
        button.resize(150, 40)
        button.show()
        application.processEvents()
        assert DialogGlassManager._uses_native_tooltip(button)
        with patch.object(button._material, 'update', return_value=True):
            image = transparent_render(button)
            for point in (QtCore.QPoint(0, 0), button.rect().center(), button.rect().bottomRight()):
                assert image.pixelColor(point).alpha() == 0
    finally:
        button.close()
        sip.delete(button)


def test_monitor_running_keeps_the_rim_and_animates_only_the_visible_renderer():
    from celluniverse_napari_app.diagnostics.assisted_monitor_panel import BusyRunButton
    application = app()
    button = BusyRunButton()
    try:
        button.resize(150, 40)
        button.setEnabled(False)  # The panel blocks a second run.
        button.set_busy(True)
        button.show()
        application.processEvents()
        with patch.object(button._material, 'update', return_value=True) as native:
            image = transparent_render(button)
            assert native.call_args.kwargs['details']['starLink']
            assert native.call_args.kwargs['details']['runLoader']
            assert native.call_args.kwargs['text'] == 'Running'
            assert image.pixelColor(button.rect().center()).alpha() == 0
            assert not button._spinner_timer.isActive()
        with patch.object(button._material, 'update', return_value=False), patch.object(button, '_clock') as clock:
            clock.elapsed.return_value = 0
            button._advance()
            first = transparent_render(button)
            clock.elapsed.return_value = 1250
            button._advance()
            later = transparent_render(button)
            assert first.copy(8, 6, 24, 28) != later.copy(8, 6, 24, 28)  # square
            assert first.copy(50, 1, 50, 3) != later.copy(50, 1, 50, 3)  # rim
            assert first.pixelColor(80, 2).saturation() > 130
            assert max(first.pixelColor(x, y).green() - first.pixelColor(x, y).red()
                       for x in range(10, 32) for y in range(6, 34)) > 120
            assert first.pixelColor(0, 0).alpha() == 0
            assert button._spinner_timer.isActive()
        clicked = QtTest.QSignalSpy(button.clicked)
        button.click()
        assert len(clicked) == 0
        button.hide()
        assert not button._spinner_timer.isActive()
        button.set_busy(False)
        button.setEnabled(True)
        button.setProperty("starLinkStill", True)
        with patch.object(button._material, 'update', return_value=True) as native:
            transparent_render(button)
            assert native.call_args.kwargs['details']['starLink']
            assert native.call_args.kwargs['details']['starLinkStill']
            assert not native.call_args.kwargs['details'].get('runLoader')
            button.setProperty("starLinkStill", False)
            transparent_render(button)
            assert not native.call_args.kwargs['details']['starLinkStill']
    finally:
        button.close()
        sip.delete(button)


def test_native_backdrop_distinguishes_tooltips_from_titled_dialogs():
    application = app()
    owner = QtWidgets.QDialog()
    owner.show()
    application.processEvents()
    bridge = Mock()
    bridge.CGSInstallGlass.return_value = 0
    try:
        QtWidgets.QToolTip.showText(QtCore.QPoint(80, 80), 'Algorithm Monitor', owner)
        application.processEvents()
        tip = next(w for w in application.allWidgets() if w.inherits('QTipLabel') and w.isVisible())
        with patch.object(native_glass, '_has_cocoa_window', return_value=True), \
                patch.object(native_glass, 'glass_effects_enabled', return_value=True), \
                patch.object(native_glass, '_load_bridge', return_value=bridge):
            native_glass.apply_macos_vibrancy(tip, behind_window=True)
            native_glass.apply_macos_vibrancy(owner, behind_window=True)
            native_glass.apply_macos_vibrancy(owner)
        assert [call.args[-1] for call in bridge.CGSInstallGlass.call_args_list] == [2, 1, 0]
    finally:
        QtWidgets.QToolTip.hideText()
        owner.close()
        sip.delete(owner)


def test_real_qt_tooltip_has_no_opaque_stylesheet_backing():
    application = app()
    old_style = application.styleSheet()
    old_palette = application.palette()
    apply_theme(application, 'dark')
    manager = DialogGlassManager()
    application.installEventFilter(manager)
    owner = ViewerGlassToolButton()
    owner.resize(30, 30); owner.show()
    application.processEvents()
    region = Mock(); region.update.return_value = True
    try:
        with ExitStack() as patches:
            patches.enter_context(patch.object(DialogGlassManager, '_native_requested', return_value=True))
            patches.enter_context(patch.object(native_glass, 'NativeGlassRegion', return_value=region))
            patches.enter_context(patch.object(native_glass, 'apply_macos_vibrancy', return_value=2))
            patches.enter_context(patch.object(native_glass, 'synchronize_macos_vibrancy'))
            patches.enter_context(patch.object(native_glass, 'remove_macos_vibrancy'))
            patches.enter_context(patch.object(QtWidgets.QApplication, 'widgetAt', return_value=owner))
            manager.eventFilter(owner, QtCore.QEvent(QtCore.QEvent.ToolTip))
            QtWidgets.QToolTip.showText(QtCore.QPoint(80, 80), 'Synchronized views', owner)
            application.processEvents()
            tooltip = next(w for w in application.allWidgets() if w.inherits('QTipLabel') and w.isVisible())
            assert tooltip.property('nativeGlassActive') is True
            assert not tooltip.testAttribute(QtCore.Qt.WA_StyledBackground)
            assert not tooltip.autoFillBackground()
            assert 'transparent' in tooltip.styleSheet()
            original_tooltip_style = tooltip._studio_tooltip_stylesheet
            image = transparent_render(tooltip)
            assert image.pixelColor(image.width() // 2, image.height() // 2).alpha() == 0
            assert region.update.call_args.kwargs['text'] == 'Synchronized views'
            # A failed or disabled native path restores a fully readable Qt
            # tooltip instead of leaving invisible text on a clear window.
            DialogGlassManager._surface(tooltip, False)
            assert tooltip.testAttribute(QtCore.Qt.WA_StyledBackground)
            assert tooltip.styleSheet() == original_tooltip_style
            region.update.return_value = False
            image = transparent_render(tooltip)
            assert image.pixelColor(5, image.height() // 2).alpha() > 0
            QtWidgets.QToolTip.hideText()
            application.processEvents()
    finally:
        QtWidgets.QToolTip.hideText()
        application.removeEventFilter(manager)
        owner.close(); sip.delete(owner); sip.delete(manager)
        application.setStyleSheet(old_style)
        application.setPalette(old_palette)


def test_plus_button_click_and_double_click_keep_distinct_actions():
    application = app()
    previous_interval = application.doubleClickInterval()
    application.setDoubleClickInterval(20)
    button = NewViewerToolButton()
    button.setMenu(QtWidgets.QMenu(button)); button.menu().addAction('2 synchronized views')
    single = QtTest.QSignalSpy(button.clicked); double = QtTest.QSignalSpy(button.doubleClicked)
    try:
        QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
        QtTest.QTest.qWait(40)
        assert (len(single), len(double)) == (1, 0)
        assert button.menu().isVisible()
        button.menu().hide()
        QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
        QtTest.QTest.mouseDClick(button, QtCore.Qt.LeftButton)
        QtTest.QTest.mouseRelease(button, QtCore.Qt.LeftButton)
        QtTest.QTest.qWait(40)
        assert (len(single), len(double)) == (1, 1)
        assert not button.menu().isVisible()
    finally:
        button.menu().close(); button.close(); sip.delete(button)
        application.setDoubleClickInterval(previous_interval)


def test_initializer_and_sync_share_native_controls():
    import test_synced_workspace_parity as fixtures
    fixtures.SyncedWorkspaceParityTests.setUpClass()
    case = fixtures.SyncedWorkspaceParityTests()
    case.setUp()
    try:
        case.window = fixtures.SynchronizedReviewWindow(case.owner, 2)
        for editor in [case.owner, *(pane.editor for pane in case.window.panes)]:
            for name in ('control_panel_toggle_button', 'voxel_display_toggle_button',
                         'dimension_mode_button', 'workspace_camera_button', 'workspace_overlay_button',
                         'diagnostic_mode_button', 'workspace_napari_tools_button',
                         'workspace_fullscreen_button', 'lineage_tree_button',
                         'workspace_new_viewer_button', 'dataset_display_toggle_button',
                         'sequence_overlay_toggle'):
                button = getattr(editor, name)
                assert isinstance(button, ViewerGlassToolButton), name
                assert button._material.role == 'viewer_button'
                assert DialogGlassManager._uses_native_tooltip(button)
                assert button.receivers(button.clicked) > 0
            assert isinstance(editor.cell_view_tools.history_button, ViewerGlassToolButton)
            assert isinstance(editor.cell_view_tools.numbers_button, ViewerGlassToolButton)
    finally:
        case.tearDown()
        case.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        case.app.processEvents()
