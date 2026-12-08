"""Schedule Vispy redraws and restore the Qt window that presents them.

Napari wraps its Vispy SceneCanvas.  A normal redraw follows SceneCanvas's
coalescing; a caller restoring an exposed editor may explicitly request one
backend update even if a paint scheduled while hidden never arrived.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache

from PyQt5 import QtCore, QtGui, QtWidgets, sip


@lru_cache(maxsize=1)
def _qt_widget_backing_store():
    # QWidget::backingStore() is public in Qt 5 but omitted from PyQt5.
    # Resolve the accessor from the Qt library already linked to the binding.
    # No separate Qt installation or platform plugin is loaded.
    try:
        accessor = ctypes.CDLL(QtWidgets.__file__)._ZNK7QWidget12backingStoreEv
    except (OSError, AttributeError):
        return None
    accessor.argtypes = (ctypes.c_void_p,)
    accessor.restype = ctypes.c_void_p
    return accessor


def _window_backing_store(window):
    accessor = _qt_widget_backing_store()
    if accessor is not None:
        address = accessor(sip.unwrapinstance(window))
        if address:
            # wrapinstance returns a borrowed object owned by QWidget. Use it
            # only in the current GUI callback, never retain or delete it.
            return sip.wrapinstance(address, QtGui.QBackingStore)
    return None


def restore_tab_presentation(canvas) -> str:
    """Recompose a newly exposed canvas once at its owning window."""
    if (sip.isdeleted(canvas) or not canvas.isVisible()
            or QtCore.QThread.currentThread() != canvas.thread()):
        return "inactive"
    window = canvas.window()
    handle = window.windowHandle()
    if handle is None or window.isMinimized() or not window.updatesEnabled():
        return "inactive"
    canvas.update()
    # Native controls can promote each dataset's WorkspacePanel to its own Qt
    # window. Request composition on that surface even when the canvas itself
    # is an alien widget with no windowHandle(). Never create one via winId().
    host = canvas.nativeParentWidget()
    if host is not None and host is not window:
        host.update()
        host_handle = host.windowHandle()
        if host_handle is not None:
            host_handle.requestUpdate()
    window.update()
    if getattr(window, "_initializer_size_restore_pending", False):
        return "pending"
    original = window.size()
    if (not window.isFullScreen() and not window.isMaximized()
            and original.width() > window.minimumWidth() + 1):
        # A real drag of the window edge resumes presentation on affected Macs.
        # A pair of synchronous canvas resizes only recreates its private FBO.
        # Change the real window surface and allow Cocoa to compose at that size.
        temporary = original - QtCore.QSize(1, 0)
        window._initializer_size_restore_pending = True
        window.resize(temporary)

        def restore_geometry():
            if sip.isdeleted(window):
                return
            window._initializer_size_restore_pending = False
            if (window.size() == temporary and not window.isFullScreen()
                    and not window.isMaximized()):
                window.resize(original)
            window.update()

        QtCore.QTimer.singleShot(34, restore_geometry)
        return "window-resize"

    # Leave fullscreen, maximized and fixed-size window geometry to the user.
    # On its next paint Qt sees the backing store size mismatch, reallocates the
    # window surface to its real size and repaints the full composition.
    store = _window_backing_store(window)
    if store is not None and not store.size().isEmpty():
        store.resize(QtCore.QSize(1, 1))
        window.update()
        return "backing-store"
    handle.requestUpdate()
    return "window-update"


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
