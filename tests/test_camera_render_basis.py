"""Use the actual Vispy camera matrices without drawing a GPU frame."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('CELL_GENESIS_USE_TMP_NAPARI_DIRS', '1')
os.environ.setdefault('CELL_GENESIS_DISABLE_GLASS', '1')

import numpy as np
import pytest
from qtpy import QtWidgets
from vispy import scene
from celluniverse_napari_app.editor.initial_state_tool import InitialStateBuilder
from napari.components import Camera, Dims
from napari._vispy.camera import VispyCamera


@pytest.fixture(scope='module')
def rendered_camera():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # macOS reports zero physical display size in an offscreen process. An
    # explicit DPI keeps this matrix test independent of an attached screen.
    canvas = scene.SceneCanvas(size=(800, 600), show=False, dpi=96)
    view = canvas.central_widget.add_view()
    model = Camera()
    adapter = VispyCamera(view, model, Dims(ndim=3, ndisplay=3))
    # A real QtViewer performs this initial synchronization after construction.
    # Without it, an unchanged default Camera angle emits no update event.
    adapter._on_ndisplay_change()
    try:
        yield SimpleNamespace(app=app, canvas=canvas, view=view, model=model,
                              adapter=adapter)
    finally:
        canvas.close()


@pytest.mark.parametrize('orientation', [
    ('towards', 'down', 'right'),
    ('away', 'down', 'right'),
    ('towards', 'up', 'left'),
])
@pytest.mark.parametrize('angles', [
    (0., 0., 90.),       # Straight down Z.
    (35., 0., 90.),      # Roll with the same view direction.
    (30., 45., 70.),     # Oblique view and roll.
    (0., 90., 90.),      # Side view, near an Euler singularity.
])
def test_edit_basis_follows_actual_render_camera(rendered_camera, orientation, angles):
    rendered = rendered_camera
    rendered.model.orientation = orientation
    rendered.model.angles = angles

    def no_model_fallback(*_args):
        pytest.fail('An available rendered camera must own the screen basis')

    editor = SimpleNamespace(
        napari_viewer=SimpleNamespace(camera=rendered.model),
        _napari_qt_viewer_widget=lambda: SimpleNamespace(
            canvas=SimpleNamespace(view=rendered.view)),
        _rotation_axes_from_view=no_model_fallback,
    )
    right, up = InitialStateBuilder._camera_rotation_axes(editor)

    # Invert the actual camera transform, independently of Camera.view_direction
    # and Camera.up_direction (which do not account for orientation flips).
    # Vectors have w=0, so camera translation and zoom do not affect this check.
    camera_coordinates = np.asarray(rendered.view.camera.transform.imap(
        [np.r_[right, 0.], np.r_[up, 0.]]), dtype=float)[:, :3]
    np.testing.assert_allclose(camera_coordinates,
                               [[1., 0., 0.], [0., 1., 0.]], atol=1e-12)
    np.testing.assert_allclose(np.dot(right, up), 0., atol=1e-12)
    np.testing.assert_allclose([np.linalg.norm(right), np.linalg.norm(up)],
                               [1., 1.], atol=1e-12)

    if orientation == ('towards', 'down', 'right') and angles == (0., 0., 90.):
        # The old cross(view, up) calculation mirrored the default horizontal
        # direction. This is a concrete sign check, not merely orthogonality.
        np.testing.assert_allclose(right, [1., 0., 0.], atol=1e-12)
        np.testing.assert_allclose(up, [0., -1., 0.], atol=1e-12)
