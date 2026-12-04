"""Check the exposed parts of the Home slices, including their real input targets."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5 import QtCore, QtTest, QtWidgets

from celluniverse_napari_app.ui.layered_home import LayeredHomeCard, PAGES


@pytest.fixture
def card():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    opened = []
    widget = LayeredHomeCard(opened.append)
    widget.resize(720, 600)
    widget.show()
    app.processEvents()
    yield widget, opened
    widget.close()
    widget.deleteLater()
    app.processEvents()


def point_on_slice(bounds, fraction):
    return QtCore.QPointF(
        bounds.left() + bounds.width() * fraction * .82,
        bounds.top() + bounds.height() * (1 - fraction + .04),
    ).toPoint()


@pytest.mark.parametrize("size", [(350, 350), (1920, 1080), (590, 980)])
def test_each_exposed_slice_routes_a_real_click(card, size):
    widget, opened = card
    widget.resize(*size)
    QtWidgets.QApplication.sendEvent(widget, QtCore.QEvent(QtCore.QEvent.Enter))
    QtTest.QTest.mouseMove(widget, widget.rect().center())
    QtTest.QTest.qWait(2250)
    bounds = widget.card_rect()
    assert bounds.width() / bounds.height() == pytest.approx(widget.width() / widget.height())
    assert PAGES[0][0] == "initializer"
    assert {key for key, _ in PAGES} == {
        "initializer", "gallery", "lineage_creator", "monitor", "diagnostics", "video",
    }
    for (key, _), fraction in zip(PAGES, (.83, .72, .61, .50, .39, .28), strict=True):
        pos = point_on_slice(widget.card_rect(), fraction)
        assert widget.page_at(QtCore.QPointF(pos)) == key
        receiver = widget.childAt(pos) or widget
        QtTest.QTest.mouseClick(receiver, QtCore.Qt.LeftButton, pos=receiver.mapFrom(widget, pos))
        assert opened[-1:] == [key]
    assert len(opened) == len(PAGES)
    # The rounded cutout in the Video slice exposes Diagnostics beneath it.
    bounds = widget.card_rect()
    cutout = QtCore.QPointF(bounds.left() + bounds.width() * .268,
                            bounds.top() + bounds.height() * .970).toPoint()
    assert widget.page_at(QtCore.QPointF(cutout)) == "diagnostics"
    receiver = widget.childAt(cutout) or widget
    QtTest.QTest.mouseClick(receiver, QtCore.Qt.LeftButton, pos=receiver.mapFrom(widget, cutout))
    assert opened[-1] == "diagnostics"


def test_keyboard_targets_use_page_names_and_route_once(card):
    widget, opened = card
    for button, (key, label) in zip(widget.buttons, PAGES, strict=True):
        assert button.accessibleName() == label
        button.setFocus(QtCore.Qt.TabFocusReason)
        QtTest.QTest.keyClick(button, QtCore.Qt.Key_Space)
        assert opened[-1:] == [key]
    assert len(opened) == len(PAGES)


def test_hover_only_tints_the_exposed_surface_of_its_own_plate(card):
    widget, _ = card
    widget.set_home_palette("original")  # Compare against a stationary background.
    widget._advance(2000)
    bounds = widget.card_rect()
    points = [QtCore.QPointF(bounds.width() * .15, bounds.height() * (1 - f + .09)).toPoint()
              for f in (.83, .72, .61, .50, .39, .28)]
    assert [widget.page_at(QtCore.QPointF(p)) for p in points] == [key for key, _ in PAGES]

    def samples():
        image = widget.grab().toImage()
        return [image.pixelColor(p * image.devicePixelRatioF()).rgba() for p in points]

    idle = samples()
    for i in range(len(points)):
        widget._tint(i, 1.)
        highlighted = samples()
        assert [j for j, rgba in enumerate(highlighted) if rgba != idle[j]] == [i]
        widget._tint(i, 0.)


def test_theme_menu_preserves_page_and_global_choices(tmp_path, card, monkeypatch):
    from celluniverse_napari_app.app.local_app import CellUniverseLocalApp

    settings_type = QtCore.QSettings
    path = str(tmp_path / "preferences.ini")
    monkeypatch.setattr(QtCore, "QSettings", lambda *args: settings_type(path, settings_type.IniFormat))
    window = CellUniverseLocalApp()
    theme = next(action.menu() for action in window.menuBar().actions() if action.text() == "Theme")
    entire, current = [action.menu() for action in theme.actions()]
    def choose(menu, key):
        next(action for action in menu.actions() if action.data() == key).trigger()
    choose(entire, "violet")
    window.open_page("gallery")
    assert window.workspace_surface.backdrop.wallpaper == "violet"
    choose(current, "aurora")
    window.open_page("home")
    assert window.pages.currentWidget().layered_card.home_palette == "violet"
    reopened = CellUniverseLocalApp()
    reopened.open_page("gallery")
    assert reopened.workspace_surface.backdrop.wallpaper == "aurora"
    window.open_page("gallery")
    choose(current, "inherit")
    assert window.workspace_surface.backdrop.wallpaper == "violet"
    for owner in (window, reopened):
        owner.close()
        owner.deleteLater()


@pytest.mark.parametrize("size", [(1680, 945), (590, 980)])
def test_floating_navigation_keeps_full_background_and_clickable_slices(card, size):
    widget, _ = card
    widget.resize(*size)
    widget._advance(2000)
    for inset in (60, 0, 45):
        widget.set_navigation_inset(inset)
        bounds = widget.card_rect()
        assert bounds.top() == inset
        assert bounds.bottom() == widget.height()
        assert widget.page_at(QtCore.QPointF(bounds.center().x(), 3)) is None
        for button, (key, _), fraction in zip(widget.buttons, PAGES, (.83, .72, .61, .50, .39, .28)):
            assert widget.page_at(QtCore.QPointF(button.geometry().center())) == key
            assert widget.page_at(QtCore.QPointF(point_on_slice(bounds, fraction))) == key
        image = widget.grab().toImage()
        for x in (0, image.width() // 2, image.width() - 1):
            pixel = image.pixelColor(x, 0)
            assert pixel.alpha() == 255 and pixel.saturation() > 30


def test_keyboard_focus_and_pointer_activation_remain_distinct(card):
    widget, opened = card
    gallery = widget.buttons[1]
    gallery.setFocus(QtCore.Qt.TabFocusReason)
    QtTest.QTest.qWait(2100)
    diagnostics = point_on_slice(widget.card_rect(), .39)
    QtTest.QTest.mouseMove(widget, diagnostics)
    assert (widget._keyboard, widget._hot) == (1, 4)
    QtTest.QTest.keyClick(gallery, QtCore.Qt.Key_Return)
    QtTest.QTest.mouseClick(widget, QtCore.Qt.LeftButton, pos=diagnostics)
    assert opened == ["gallery", "diagnostics"]


def test_qt_key_forwarding_uses_the_native_focus_ring(card, monkeypatch):
    from celluniverse_napari_app.ui import native_home_glass

    widget, opened = card
    # Both Qt and AppKit can deliver keyboard events. AppKit can move the
    # ring independently between two Qt presses (e.g. with Full Keyboard Access).
    ring = [1]
    monkeypatch.setattr(native_home_glass, "focus_index", lambda target: ring[0])
    monkeypatch.setattr(native_home_glass, "set_focus_index", lambda target, i: ring.__setitem__(0, i))
    widget._native = True
    QtTest.QTest.keyClick(widget, QtCore.Qt.Key_Return)
    ring[0] = 4
    QtTest.QTest.keyClick(widget, QtCore.Qt.Key_Right)
    QtTest.QTest.keyClick(widget, QtCore.Qt.Key_Return)
    assert opened == ["gallery", "video"]
    widget._native = False
