"""Shared frame-arrow recognition and ownership for 3D workspaces."""
from qtpy import QtCore, QtGui, QtWidgets


def abnormal_label_key(event):
    if event.type() not in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress):
        return False
    modifiers = int(event.modifiers()) & ~int(QtCore.Qt.KeypadModifier)
    shift = int(QtCore.Qt.ShiftModifier)
    return not modifiers & ~shift and (event.key() == QtCore.Qt.Key_Question
        or event.key() == QtCore.Qt.Key_Slash and bool(modifiers & shift))


def frame_key_delta(event):
    if event.type() not in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress):
        return None
    # On macOS the arrow cluster can carry KeypadModifier even without a held
    # modifier. Requiring modifiers() == 0 silently rejects real arrow presses.
    modifiers = int(event.modifiers()) & ~int(QtCore.Qt.KeypadModifier)
    if modifiers:
        return None
    return {QtCore.Qt.Key_Left: -1, QtCore.Qt.Key_Up: -1,
            QtCore.Qt.Key_Right: 1, QtCore.Qt.Key_Down: 1}.get(event.key())


def owns_frame_key_target(owner, target):
    if isinstance(target, QtWidgets.QWidget):
        return target.window() is owner.window()
    if isinstance(target, QtGui.QWindow):
        handle = owner.window().windowHandle()
        while target is not None:
            if target is handle:
                return True
            target = target.parent()
    return False
