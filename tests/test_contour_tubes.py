"""Physical tube thickness is independent of voxel anisotropy and orientation."""

import numpy as np
import pytest

from celluniverse_napari_app.core.contour_tubes import tube_mesh


def ring(scale=(1, 1, 1)):
    angle = np.linspace(0, 2 * np.pi, 65)
    # Rotated plane, offset from the origin, with unequal elliptical radii.
    u = np.asarray((1., 1., 0.)) / np.sqrt(2)
    v = np.asarray((-1., 1., 2.)) / np.sqrt(6)
    physical = (3 * np.cos(angle)[:, None] * u
                + 7 * np.sin(angle)[:, None] * v + [10, 20, 30])
    return physical / np.asarray(scale)


@pytest.mark.parametrize("scale", [(1, 1, 1), (4, 1, 1), (.65, .1625, .1625)])
def test_every_cross_section_is_round_in_physical_space(scale):
    centers, directions, faces, colors = tube_mesh([ring(scale)], [(1, .2, .3, .5)], scale)
    physical_offsets = directions.reshape(64, 12, 3) * scale
    np.testing.assert_allclose(np.linalg.norm(physical_offsets, axis=2), 1., atol=1e-6)
    np.testing.assert_allclose(physical_offsets.mean(axis=1), 0., atol=1e-6)
    # Adjacent directions sample equal angles, rather than a flat strip or four
    # unequal sides that become wider in the Z-scaled view.
    cosine = np.sum(physical_offsets * np.roll(physical_offsets, -1, axis=1), axis=2)
    np.testing.assert_allclose(cosine, np.cos(2*np.pi/12), atol=1e-6)
    assert centers.shape == directions.shape == (64 * 12, 3)
    assert faces.shape == (64 * 12 * 2, 3)
    np.testing.assert_allclose(colors, np.tile([1, .2, .3, .5], (len(centers), 1)))


def test_closed_tube_has_no_seam_or_zero_area_triangles():
    centers, offsets, faces, _ = tube_mesh([ring()], [(1, 1, 1, 1)])
    vertices = centers + offsets * .05
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    assert np.min(areas) > 1e-6
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2), "Closed tubes must have no boundary edges"


def test_open_straight_axis_has_round_perpendicular_sections_and_caps():
    scale = np.asarray([4, 1, .25])
    path = np.asarray([[1, 2, 3], [7, 5, 4]], dtype=float)
    centers, offsets, faces, _ = tube_mesh([path], [(0, 1, 0)], scale)
    physical = offsets[:-2] * scale
    tangent = (path[1] - path[0]) * scale
    np.testing.assert_allclose(physical @ tangent, 0., atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(physical, axis=1), 1., atol=1e-6)
    assert centers.shape == (26, 3)  # two rings, plus the two cap centers
    assert faces.shape == (48, 3)
    np.testing.assert_array_equal(offsets[-2:], 0)


def test_duplicate_points_and_damaged_paths_do_not_create_spurious_connections():
    path = ring()
    duplicate = np.insert(path, 20, path[20], axis=0)
    invalid = np.asarray([[0, 0, 0], [np.nan, 1, 1]])
    centers, offsets, faces, colors = tube_mesh(
        [duplicate, invalid, path + 40], [(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)])
    assert len(centers) == 2 * 64 * 12
    assert np.isfinite(centers).all() and np.isfinite(offsets).all()
    # No mesh face may connect the red and blue paths.
    assert np.all(np.ptp(faces // (64 * 12), axis=1) == 0)
    assert set(map(tuple, np.unique(colors, axis=0))) == {(1, 0, 0, 1), (0, 0, 1, 1)}


def test_empty_and_degenerate_paths_return_typed_empty_mesh():
    for paths, colors in [([], []), ([[[1, 1, 1]]], [(1, 1, 1, 1)]),
                          ([[[1, 1, 1], [1, 1, 1]]], [(1, 1, 1, 1)])]:
        centers, offsets, faces, rgba = tube_mesh(paths, colors)
        assert centers.shape == offsets.shape == faces.shape == (0, 3)
        assert rgba.shape == (0, 4)
        assert centers.dtype == offsets.dtype == rgba.dtype == np.float32
        assert faces.dtype == np.int32


def test_invalid_settings_are_explicit_errors():
    with pytest.raises(ValueError, match="scale"):
        tube_mesh([], [], scale_zyx=(0, 1, 1))
    with pytest.raises(ValueError, match="color"):
        tube_mesh([ring()], [])
    with pytest.raises(ValueError, match="six sides"):
        tube_mesh([], [], sides=4)


@pytest.mark.parametrize("position", [(130., 240., 18.), (1130., 2240., 118.)])
def test_actual_ellipsoid_rings_keep_all_three_closed_contours(monkeypatch, position):
    from celluniverse_napari_app.core.geometry import make_cell_rings
    from celluniverse_napari_app.core.models import CellRecord
    from celluniverse_napari_app.core import contour_tubes

    def unexpected_transport(*_args):
        raise AssertionError("Planar ellipsoid rings should use vectorized frames")

    monkeypatch.setattr(contour_tubes, "_transport", unexpected_transport)
    cell = CellRecord("t1.tif", "A", *position, 13., 8., 3., .3, .8, .7, {})
    scale = (.65, .1625, .1625)
    paths = make_cell_rings(cell, segments=48, rings_per_axis=1, layer_scale_zyx=scale)
    # make_cell_rings uses endpoint=True: 48 samples contain 47 unique points.
    centers, offsets, faces, _ = tube_mesh(paths, [(1, 0, 1, 1)] * 3, scale)
    assert centers.shape == (3 * 47 * 12, 3)
    assert faces.shape == (3 * 47 * 12 * 2, 3)
    np.testing.assert_allclose(np.linalg.norm(offsets * scale, axis=1), 1., atol=1e-6)


def test_nonplanar_closed_contour_remains_round_with_transport_frames():
    path = ring()
    path[:, 0] += .2 * np.sin(np.linspace(0, 6 * np.pi, len(path)))
    centers, offsets, faces, _ = tube_mesh([path], [(1, 1, 1, 1)])
    assert centers.shape == (64 * 12, 3)
    assert faces.shape == (64 * 12 * 2, 3)
    np.testing.assert_allclose(np.linalg.norm(offsets, axis=1), 1., atol=1e-6)


def test_cached_tubes_preserve_geometry_and_invalidate_coordinates_and_calibration(monkeypatch):
    from celluniverse_napari_app.core import contour_tubes
    cache = contour_tubes.TubeMeshCache()
    paths = [ring(), ring() + 20]
    colors = [(1., .2, .4, 1.), (0., 1., .4, .3)]
    original = tube_mesh(paths, colors)
    cached = cache.mesh(paths, colors)
    for expected, actual in zip(original, cached):
        np.testing.assert_array_equal(actual, expected)
    # Different frame or pane lists, recoloring, and removal of one selected
    # shell reuse the identical physical sections, with fresh combined indices.
    with monkeypatch.context() as scoped:
        scoped.setattr(contour_tubes, "_frames", lambda *_a, **_k: pytest.fail("unchanged contour was rebuilt"))
        recolored = cache.mesh([paths[1].copy()], [(1., 0., 0., 1.)])
    np.testing.assert_array_equal(recolored[0], original[0][len(original[0]) // 2:])
    assert recolored[2].max() < len(recolored[0])
    np.testing.assert_array_equal(recolored[3], np.tile([1., 0., 0., 1.], (len(recolored[0]), 1)))
    paths[0][1, 2] += .5
    for scale in ((1, 1, 1), (4, 1, .5)):
        expected = tube_mesh(paths, colors, scale)
        actual = cache.mesh(paths, colors, scale)
        for left, right in zip(expected, actual):
            np.testing.assert_array_equal(left, right)


def test_contour_cache_respects_byte_budget_and_does_not_pin_oversized_paths():
    from celluniverse_napari_app.core.contour_tubes import TubeMeshCache
    cache = TubeMeshCache(max_bytes=65_000)
    for index in range(8):
        cache.mesh([ring() + index], [(1, 1, 1, 1)])
        assert cache.bytes_used <= cache.max_bytes
    assert len(cache._entries) == 1
    cache = TubeMeshCache(max_bytes=10)
    cached = cache.mesh([ring()], [(1, 1, 1, 1)])
    assert len(cached[0]) > 0
    assert cache.bytes_used == 0
    assert not cache._entries
