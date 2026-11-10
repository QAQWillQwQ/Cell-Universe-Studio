from PyQt5.QtCore import QPointF, QRectF

from celluniverse_napari_app.editor.lineage_label_layout import place_screen_labels


def candidate(key, x, y, width=48, height=20):
    return dict(key=key, point=QPointF(x, y), width=width, height=height)


def assert_clear(labels, bounds, occupied=()):
    for i, label in enumerate(labels):
        rect = label['rect']
        assert bounds.contains(rect)
        assert (rect.width(), rect.height()) == (label['width'], label['height'])
        assert all(not rect.intersects(other['rect'].adjusted(-3, -3, 3, 3)) for other in labels[:i])
        assert all(not rect.intersects(other.adjusted(-3, -3, 3, 3)) for other in occupied)


def test_edge_labels_stay_inside_viewport_with_original_sizes_and_points():
    bounds = QRectF(0, 0, 120, 80)
    candidates = [candidate('top', 1, 1), candidate('bottom', 119, 79)]
    labels = place_screen_labels(candidates, bounds)
    assert len(labels) == 2
    assert_clear(labels, bounds)
    assert [label['point'] for label in labels] == [c['point'] for c in candidates]
    assert all('rect' not in c for c in candidates)


def test_dense_labels_skip_when_full_instead_of_shrinking_or_overlapping():
    bounds = QRectF(0, 0, 240, 160)
    candidates = [candidate(i, 120, 80) for i in range(100)]
    labels = place_screen_labels(candidates, bounds)
    assert 1 < len(labels) < len(candidates)
    assert labels[0]['key'] == 0
    assert_clear(labels, bounds)


def test_occupied_rectangles_are_avoided_even_when_partly_outside_bounds():
    bounds = QRectF(0, 0, 240, 160)
    occupied = [QRectF(80, 50, 80, 60), QRectF(-10, -10, 30, 30)]
    labels = place_screen_labels([candidate('a', 120, 80), candidate('b', 2, 2)], bounds, occupied)
    assert len(labels) == 2
    assert_clear(labels, bounds, occupied)


def test_layout_is_deterministic_and_nearby_space_is_preferred():
    bounds = QRectF(0, 0, 400, 300)
    candidates = [candidate(i, 200 + i % 3, 150 + i % 5) for i in range(20)]
    first = place_screen_labels(candidates, bounds)
    second = place_screen_labels(candidates, bounds)
    assert [(r['key'], r['rect']) for r in first] == [(r['key'], r['rect']) for r in second]
    rect = first[0]['rect']; point = first[0]['point']
    nearest = max(rect.left() - point.x(), 0, point.x() - rect.right()) ** 2
    nearest += max(rect.top() - point.y(), 0, point.y() - rect.bottom()) ** 2
    assert nearest == 6 ** 2


def test_oversized_or_invalid_labels_are_not_resized_into_the_viewport():
    bounds = QRectF(0, 0, 120, 80)
    candidates = [candidate('wide', 60, 40, 121), candidate('high', 60, 40, height=81),
                  candidate('empty', 60, 40, 0), candidate('nan', float('nan'), 40)]
    assert place_screen_labels(candidates, bounds) == []


def test_dense_top_labels_find_space_between_compass_directions():
    bounds = QRectF(0, 0, 300, 160)
    # A narrow open pocket lies between the eight original search directions.
    occupied = [QRectF(0, 0, 300, 30), QRectF(0, 30, 130, 34),
                QRectF(192, 30, 108, 34), QRectF(0, 64, 300, 96)]
    labels = place_screen_labels([candidate('single_frame', 100, 10)], bounds, occupied)
    assert len(labels) == 1
    assert labels[0]['key'] == 'single_frame'
    assert_clear(labels, bounds, occupied)
    rect, point = labels[0]['rect'], labels[0]['point']
    distance = max(rect.left() - point.x(), 0, point.x() - rect.right()) ** 2
    distance += max(rect.top() - point.y(), 0, point.y() - rect.bottom()) ** 2
    assert distance <= 120 ** 2
