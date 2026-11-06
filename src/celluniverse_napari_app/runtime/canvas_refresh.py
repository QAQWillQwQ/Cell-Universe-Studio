"""Request canvas redraws without entering OpenGL or changing native surfaces.

Napari wraps its Vispy SceneCanvas.  A normal redraw follows SceneCanvas's
coalescing; a caller restoring an exposed editor may explicitly request one
backend update even if a paint scheduled while hidden never arrived.
"""
from __future__ import annotations

from PyQt5 import QtCore, sip


def resolve_scene_canvas(canvas):
    """Return the real canvas for both Napari wrappers and legacy canvases."""
    if canvas is None:
        return None
    try:
        scene = getattr(canvas, "_scene_canvas", None)
        return scene if scene is not None else canvas
    except RuntimeError:
        return None  # A Qt wrapper can outlive its C++ object during teardown.


def _deleted(obj):
    return isinstance(obj, QtCore.QObject) and sip.isdeleted(obj)


def request_canvas_redraw(canvas, native=None, resume=False) -> bool:
    """Schedule a live canvas redraw, returning whether a request was accepted.

    ``resume`` is for a bounded show/return repair, not a polling loop.  Calling
    Vispy's public base Canvas.update bypasses SceneCanvas's pending-request
    coalescing without changing its private flags.  Neither path paints
    synchronously, reads pixels, creates a native handle, or resizes the widget.
    """
    scene = resolve_scene_canvas(canvas)
    if scene is None:
        return False
    try:
        if _deleted(scene) or getattr(scene, "_closed", False):
            return False
        backend = getattr(scene, "_backend", scene)
        if backend is None or _deleted(backend):
            return False
        # A detached Qt backend silently drops redraws.  Reject it before any
        # native or SceneCanvas calls, including when the native hint is stale.
        if getattr(backend, "_vispy_canvas", scene) is None:
            return False
        if native is None:
            native = getattr(scene, "native", None)
        if native is not None and _deleted(native):
            return False
        if isinstance(native, QtCore.QObject) and QtCore.QThread.currentThread() != native.thread():
            return False
        if native is not None and hasattr(native, "updatesEnabled") and not native.updatesEnabled():
            return False

        update = getattr(scene, "update", None)
        requested = False
        if resume:
            from vispy.app import Canvas

            if isinstance(scene, Canvas):
                Canvas.update(scene)
                requested = True
        if not requested and callable(update):
            update()
            requested = True
        # Also schedule Qt composition after re-exposure.  This is asynchronous
        # QWidget.update(), never repaint(), makeCurrent(), or a GL operation.
        update_native = getattr(native, "update", None)
        if callable(update_native):
            update_native()
            requested = True
        return requested
    except (AttributeError, RuntimeError, TypeError):
        return False  # Closing an editor invalidates its C++ canvas first.
