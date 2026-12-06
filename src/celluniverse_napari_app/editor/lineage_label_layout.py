"""Place readable lineage labels in viewport pixels without overlap."""
from collections import defaultdict
from functools import lru_cache
import math

from PyQt5.QtCore import QRectF


@lru_cache(maxsize=256)
def _offsets(width, height, nearby=False):
    directions = ((1, 0), (-1, 0), (0, -1), (0, 1),
                  (1, -1), (-1, -1), (1, 1), (-1, 1))
    options = []
    for radius in ((0,) if nearby else (0, 16, 36, 64, 100)):
        for dx, dy in directions:
            x = dx * (width / 2 + 6 + radius)
            y = dy * (height / 2 + 6 + radius)
            distance = max(abs(x) - width / 2, 0) ** 2 + max(abs(y) - height / 2, 0) ** 2
            if distance <= 120 ** 2:
                options.append((distance, x * x + y * y, x, y))
    return tuple((x, y) for _distance, _center, x, y in sorted(options))


@lru_cache(maxsize=256)
def _fallback_offsets(width, height):
    """Search between the fast compass rays only after they are exhausted."""
    options = []
    for radius in range(24, 169, 12):
        for direction in range(32):
            if direction % 4 == 0:
                continue
            angle = direction * math.pi / 16
            x, y = radius * math.cos(angle), radius * math.sin(angle)
            distance = max(abs(x) - width / 2, 0) ** 2 + max(abs(y) - height / 2, 0) ** 2
            if 6 ** 2 <= distance <= 120 ** 2:
                options.append((distance, radius, x, y))
    return tuple((x, y) for _distance, _radius, x, y in sorted(options))


def _attempts(width, height):
    yield from _offsets(width, height)
    yield from _fallback_offsets(width, height)


def place_screen_labels(candidates, bounds, occupied=(), *, nearby=False, overview=False):
    """Place candidates in priority order, retaining their fixed pixel sizes.

    Each candidate is a dict with key, point (QPointF), width and height.
    Returned dicts preserve those fields and add rect (QRectF). Unplaceable
    labels are omitted; their underlying nodes must remain visible to callers.
    Existing occupied rectangles and new labels retain at least 3px clearance.
    """
    bounds = QRectF(bounds)
    if bounds.isEmpty():
        return []
    grid, placed = defaultdict(list), []
    placed_tracks = set()
    # Leave most of the overview available for reading the branches.
    area_left = .16 * bounds.width() * bounds.height() if overview else math.inf

    def cells(rect):
        for x in range(math.floor(rect.left() / 64), math.floor(rect.right() / 64) + 1):
            for y in range(math.floor(rect.top() / 64), math.floor(rect.bottom() / 64) + 1):
                yield x, y

    def reserve(rect, padding=3):
        expanded = QRectF(rect).adjusted(-padding, -padding, padding, padding).intersected(bounds)
        if not expanded.isEmpty():
            for cell in cells(expanded):
                grid[cell].append(expanded)

    for rect in occupied:
        reserve(rect)
    for candidate in candidates:
        if overview and candidate['key'][0] in placed_tracks:
            continue
        point = candidate['point']
        width, height = float(candidate['width']), float(candidate['height'])
        if (not all(math.isfinite(v) for v in (width, height, point.x(), point.y()))
                or width <= 0 or height <= 0 or width > bounds.width() or height > bounds.height()):
            continue
        if width * height > area_left:
            continue
        offsets = _offsets(width, height, nearby=True) if nearby else _attempts(width, height)
        for dx, dy in offsets:
            rect = QRectF(point.x() + dx - width / 2, point.y() + dy - height / 2, width, height)
            if not bounds.contains(rect):
                continue
            if any(rect.intersects(other) for cell in cells(rect) for other in grid.get(cell, ())):
                continue
            placed.append(dict(candidate, rect=rect))
            reserve(rect, padding=12 if overview else 3)
            if overview:
                placed_tracks.add(candidate['key'][0])
                area_left -= width * height
            break
    return placed
