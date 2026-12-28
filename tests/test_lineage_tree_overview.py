"""Exercise viewport mouse events, not programmatic graphics-item selection."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from unittest.mock import Mock, patch

import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.editor.lineage_tree import FrameRecordItem, TreeView


@pytest.fixture(scope='module')
def qapp():
    yield QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def overview(qapp):
    app = qapp
    scene = QtWidgets.QGraphicsScene()
    scene.setSceneRect(-12500, -8000, 25000, 16000)
    view = TreeView(scene)
    view.resize(900, 640)
    font = QtGui.QFont(); font.setPixelSize(18)
    cards = {}
    for row, track in enumerate(('track_a', 'track_b')):
        for frame in range(80):
            key = (track, frame, row)
            card = FrameRecordItem(key, f'C{row+1} · f{frame+1}',
                                   ('#40d9d0', '#ff47e8')[row], font)
            card.setPos(frame * 220 - 8800, (row * 2 - 1) * 1000)
            card.setToolTip(f'Full CSV identity: {track}\nThis record: frame {frame+1}')
            scene.addItem(card)
            cards[key] = card
    view.set_frame_records(cards)
    navigate = Mock()

    def on_selection():
        selected = scene.selectedItems()
        if selected:
            navigate(selected[0].data(0))

    scene.selectionChanged.connect(on_selection)
    view.show(); app.processEvents()
    view.fitInView(scene.sceneRect(), QtCore.Qt.KeepAspectRatio)
    app.processEvents()
    assert 0 < view.transform().m11() < .05
    yield app, scene, view, cards, navigate
    scene.selectionChanged.disconnect(on_selection)
    view.set_frame_records({})
    scene.clear()
    view.close(); app.processEvents()


def mouse(app, view, kind, position, button=QtCore.Qt.NoButton, buttons=QtCore.Qt.NoButton):
    event = QtGui.QMouseEvent(kind, QtCore.QPointF(position), button, buttons,
                             QtCore.Qt.NoModifier)
    app.sendEvent(view.viewport(), event)


def click(app, view, position):
    mouse(app, view, QtCore.QEvent.MouseButtonPress, position,
          QtCore.Qt.LeftButton, QtCore.Qt.LeftButton)
    mouse(app, view, QtCore.QEvent.MouseButtonRelease, position,
          QtCore.Qt.LeftButton, QtCore.Qt.NoButton)


def wheel(app, view, position, ticks=120):
    position = QtCore.QPointF(position)
    event = QtGui.QWheelEvent(position, position, QtCore.QPoint(), QtCore.QPoint(0, ticks),
                             QtCore.Qt.NoButton, QtCore.Qt.NoModifier,
                             QtCore.Qt.NoScrollPhase, False)
    app.sendEvent(view.viewport(), event)


def exposed_pair(view):
    """Find two adjacent observations clear of track-caption hit boxes."""
    layout = view.screen_layout()
    for frame in range(15, 60):
        a, b = ('track_a', frame, 0), ('track_a', frame+1, 0)
        pa, pb = layout['points'][a], layout['points'][b]
        samples = (pa + QtCore.QPointF(0, 3), pa * .25 + pb * .75)
        if not any(label['rect'].contains(point) for label in layout['labels'] for point in samples):
            return a, b, pa, pb
    raise AssertionError('No exposed adjacent records available in fixture')


def test_overview_keeps_every_point_and_clickable_readable_track_labels(overview):
    app, scene, view, cards, navigate = overview
    layout = view.screen_layout()
    assert layout['overview']
    assert set(layout['points']) == set(cards)
    assert len(layout['labels']) == 2
    assert {label['key'][0] for label in layout['labels']} == {'track_a', 'track_b'}
    bounds = QtCore.QRectF(view.viewport().rect())
    rects = [label['rect'] for label in layout['labels']]
    assert not rects[0].intersects(rects[1])
    for label in layout['labels']:
        assert label['rect'].height() >= 12
        assert bounds.contains(label['rect'])
        assert ' · f' not in label['text']
        click(app, view, label['rect'].center())
        assert navigate.call_args.args == (label['key'],)
    assert all(card.isVisible() for card in cards.values())


def test_hiding_labels_keeps_points_clickable_and_restores_same_view(overview):
    app, scene, view, cards, navigate = overview
    view.set_frame_records(cards, [('f1', QtCore.QPointF(0, 0))])
    original = view.screen_layout()
    assert original['labels'] and original['guides']
    view.set_labels_visible(False)
    hidden = view.screen_layout()
    assert hidden['points'] == original['points']
    assert not hidden['labels'] and not hidden['guides']
    key = ('track_a', 31, 0)
    point = hidden['points'][key]
    mouse(app, view, QtCore.QEvent.MouseMove, point)
    click(app, view, point)
    navigate.assert_called_once_with(key)
    assert not view.screen_callouts()
    view.set_labels_visible(True)
    assert view.screen_layout()['labels'] == original['labels']
    assert scene.selectedItems() == [cards[key]]


def test_dense_overview_keeps_captions_close_and_dots_exposed(overview):
    _, scene, view, _, _ = overview
    cards = {}
    for index in range(100):
        key = (f'cell{index}', 0, index)
        card = FrameRecordItem(key, f'C{index} · f1', '#40d9d0', view.font())
        card.setPos((index % 10 - 5) * 180, (index // 10 - 5) * 180)
        cards[key] = card
        scene.addItem(card)
    view.set_frame_records(cards)
    layout = view.screen_layout()
    assert layout['overview'] and len(layout['points']) == 100
    assert 0 < len(layout['labels']) < 100
    for i, label in enumerate(layout['labels']):
        rect, point = label['rect'], label['point']
        assert rect.adjusted(-6, -6, 6, 6).contains(point)
        assert not any(rect.contains(p) for p in layout['points'].values())
        assert not any(rect.intersects(other['rect'].adjusted(-12, -12, 12, 12))
                       for other in layout['labels'][:i])
    view.zoom_at(8, view.viewport().rect().center())
    assert len(view.screen_layout()['labels']) > len(layout['labels'])


def test_animated_backdrop_reuses_record_paint_until_tree_or_view_changes(overview):
    app, scene, view, cards, _navigate = overview
    key = ('track_a', 30, 0)
    def render():
        image = QtGui.QImage(view.viewport().size(), QtGui.QImage.Format_ARGB32_Premultiplied)
        image.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(image)
        view.drawForeground(painter, scene.sceneRect())
        painter.end()
        return image

    original = render()
    with patch.object(view, "_render_record_labels", wraps=view._render_record_labels) as draw:
        assert render() == original
        assert render() == original
        draw.assert_not_called()
        cards[key].setSelected(True)
        assert render() != original
        cards[key].setSelected(False)
        old_point = view.screen_layout()['points'][key]
        cards[key].setPos(cards[key].pos() + QtCore.QPointF(400, 0))
        app.processEvents()
        assert view.screen_layout()['points'][key] != old_point
        moved = render()
        cards[key].color = QtGui.QColor('#ffee11')
        view.set_frame_records(cards)
        assert render() != moved
        before = draw.call_count
        view.scale(1.5, 1.5)
        render()
        assert draw.call_count == before + 1


def test_small_offset_click_selects_nearest_frame_and_empty_space_does_not(overview):
    app, scene, view, cards, navigate = overview
    a, b, pa, pb = exposed_pair(view)
    offset = pa + QtCore.QPointF(0, 3)
    assert view.record_at(offset) == a
    click(app, view, offset)
    navigate.assert_called_once_with(a)
    near_b = pa * .25 + pb * .75
    assert view.record_at(near_b) == b
    click(app, view, near_b)
    assert navigate.call_args.args == (b,)
    blank = QtCore.QPointF(18, 18)
    assert view.record_at(blank) is None
    click(app, view, blank)
    assert not scene.selectedItems()
    assert navigate.call_count == 2


def test_hover_exposes_exact_identity_and_frame_without_navigation(overview):
    app, scene, view, cards, navigate = overview
    key, _, point, _ = exposed_pair(view)
    point += QtCore.QPointF(0, 3)
    mouse(app, view, QtCore.QEvent.MouseMove, point)
    assert view._hover_record == key
    assert not scene.selectedItems()
    navigate.assert_not_called()
    with patch.object(QtWidgets.QToolTip, 'showText') as tooltip:
        event = QtGui.QHelpEvent(QtCore.QEvent.ToolTip, point.toPoint(),
                                view.viewport().mapToGlobal(point.toPoint()))
        app.sendEvent(view.viewport(), event)
    tooltip.assert_called_once()
    assert 'Full CSV identity: track_a' in tooltip.call_args.args[1]
    assert f'frame {key[1]+1}' in tooltip.call_args.args[1]
    mouse(app, view, QtCore.QEvent.MouseMove, QtCore.QPointF(18, 18))
    assert view._hover_record is None
    navigate.assert_not_called()


def test_hover_detail_label_is_itself_clickable(overview):
    app, scene, view, cards, navigate = overview
    key, _, point, _ = exposed_pair(view)
    mouse(app, view, QtCore.QEvent.MouseMove, point + QtCore.QPointF(0, 3))
    assert view._hover_record == key
    callout = next(label for label in view.screen_callouts() if label['key'] == key)
    assert callout['text'] == cards[key].label
    assert f'f{key[1]+1}' in callout['text']
    click(app, view, callout['rect'].center())
    navigate.assert_called_once_with(key)


def test_zoom_resize_and_pan_refresh_hit_coordinates_before_next_paint(overview):
    app, scene, view, cards, navigate = overview
    key = ('track_b', 30, 1)
    before = view.screen_layout()['points'][key]
    # Deliberately do not process pending paint events after these changes.
    wheel(app, view, QtCore.QPointF(240, 180))
    view.resize(1050, 700)
    view.horizontalScrollBar().setValue(view.horizontalScrollBar().value() + 31)
    layout = view.screen_layout()
    point = layout['points'][key]
    assert (point - before).manhattanLength() > 2
    mapped = view.viewportTransform().map(cards[key].pos())
    assert (point - mapped).manhattanLength() < .001
    # An overlay label may bind this exact point to its own record; use a
    # nearby exposed observation so the test exercises node picking itself.
    target = next(k for k, p in layout['points'].items()
                  if 20 <= k[1] <= 35 and not any(label['rect'].contains(p)
                                                 for label in layout['labels']))
    target_point = layout['points'][target]
    assert view.record_at(target_point) == target
    click(app, view, target_point)
    navigate.assert_called_once_with(target)


def test_continuous_zoom_defers_full_label_layout_until_settled(overview):
    app, _, view, _, _ = overview
    from qtpy.QtTest import QTest
    view.screen_layout()
    with patch.object(view, '_place_record_labels', wraps=view._place_record_labels) as place:
        for _ in range(8):
            wheel(app, view, view.viewport().rect().center())
            layout = view.screen_layout()
            assert layout['points'] and layout['labels']
        place.assert_not_called()
        QTest.qWait(130)
        view.screen_layout()
        place.assert_called_once()


def test_zoom_keeps_major_rings_and_restores_minor_rings_without_changing_picks(overview):
    from qtpy.QtTest import QTest
    app, scene, view, cards, _ = overview
    pen = QtGui.QPen(QtCore.Qt.white)
    view.set_frame_records(cards, rings=[(200, True, pen), (300, False, pen), (400, True, pen)])
    def ring_count():
        image = QtGui.QImage(600, 600, QtGui.QImage.Format_ARGB32_Premultiplied)
        image.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(image)
        with patch.object(painter, 'drawEllipse', wraps=painter.drawEllipse) as draw:
            view.drawBackground(painter, scene.sceneRect())
            count = draw.call_count
        painter.end()
        return count
    assert ring_count() == 3
    view.screen_layout()
    wheel(app, view, view.viewport().rect().center(), ticks=600)
    assert ring_count() == 2
    QTest.qWait(130)
    assert ring_count() == 3
    assert not scene.selectedItems()
    assert set(view._records) == set(cards)


def test_hover_and_click_reuse_cached_captions_and_dot_positions(overview):
    app, _, view, _, _ = overview
    layout = view.screen_layout()
    label = layout['labels'][0]
    with patch.object(view, '_place_record_labels', wraps=view._place_record_labels) as place:
        mouse(app, view, QtCore.QEvent.MouseMove, label['rect'].center())
        app.processEvents()
        click(app, view, label['rect'].center())
        app.processEvents()
        assert view.screen_layout() is layout
        place.assert_not_called()
        assert len(view._caption_cache) <= 192
        assert 'record_image' not in layout


def test_rapid_tree_clicks_navigate_only_to_last_record(qapp, tmp_path):
    from types import SimpleNamespace
    from qtpy.QtTest import QTest
    from celluniverse_napari_app.editor.lineage_tree import LineageTreeWindow
    owner = QtWidgets.QWidget()
    owner.volume_paths = [tmp_path / f'f{i:03}.tif' for i in range(1, 4)]
    owner._sequence_store = object()
    owner._gallery_csv_sources = []
    owner._sequence_editable_cells_by_index = {
        i: [SimpleNamespace(source_node_id='A', source_parent_id='', name='A', manual_lineage_linked=True)]
        for i in range(3)}
    owner._store_sequence_editable_cells = Mock()
    owner.show_lineage_record = Mock()
    tree = LineageTreeWindow(owner)
    tree.show()
    qapp.processEvents()
    tree.show_labels.setChecked(False)
    tree.fit()
    for i in range(3):
        click(qapp, tree.view, tree.view.screen_layout()['points']['A', i, 0])
    assert tree.selected_record == ('A', 2, 0)
    owner.show_lineage_record.assert_not_called()
    QTest.qWait(130)
    owner.show_lineage_record.assert_called_once_with(2, 0)
    click(qapp, tree.view, tree.view.screen_layout()['points']['A', 0, 0])
    wheel(qapp, tree.view, tree.view.viewport().rect().center())
    QTest.qWait(130)
    owner.show_lineage_record.assert_called_once()
    tree.close()
    owner.close()


@pytest.mark.parametrize('gesture', ['drag', 'wheel', 'pinch'])
def test_drag_or_zoom_started_on_label_never_selects_on_release(overview, gesture):
    app, scene, view, cards, navigate = overview
    if gesture == 'drag':
        # A fitted scene has no scroll range; magnify before checking panning.
        view.zoom_at(2, view.viewport().rect().center())
    start = view.screen_layout()['labels'][0]['rect'].center()
    old_scroll = view.horizontalScrollBar().value()
    old_scale = view.transform().m11()
    mouse(app, view, QtCore.QEvent.MouseButtonPress, start,
          QtCore.Qt.LeftButton, QtCore.Qt.LeftButton)
    end = start
    if gesture == 'drag':
        end = start + QtCore.QPointF(70, 45)
        mouse(app, view, QtCore.QEvent.MouseMove, end,
              QtCore.Qt.NoButton, QtCore.Qt.LeftButton)
    elif gesture == 'wheel':
        wheel(app, view, start)
    else:
        event = QtGui.QNativeGestureEvent(QtCore.Qt.ZoomNativeGesture,
                                         start, start, start, .2, 0, 0)
        app.sendEvent(view.viewport(), event)
    mouse(app, view, QtCore.QEvent.MouseButtonRelease, end,
          QtCore.Qt.LeftButton, QtCore.Qt.NoButton)
    assert not scene.selectedItems()
    navigate.assert_not_called()
    if gesture == 'drag':
        assert view.horizontalScrollBar().value() != old_scroll
    else:
        assert view.transform().m11() != old_scale
