"""Keep native Points drag math, with Studio's visible control selected once."""
from napari.layers.points._points_mouse_bindings import select


def select_control_point(layer, event, pick):
    """Pin only the native press pick; restore the layer before any drag yield.

    Points.select normally repeats the ray/depth pick after Studio has picked
    in screen space. That can replace the center with a foreground axis tip.
    Its first advance computes selection and the drag offset synchronously.
    All later moves/releases use the unchanged native generator and methods.
    """
    missing = object()
    previous = layer.__dict__.get('_get_value_', missing)
    native = select(layer, event)
    try:
        layer._value = pick  # Hover outline and pressed selection must agree.
        layer._get_value_ = lambda *args, **kwargs: pick
        try:
            next(native)
        finally:
            if previous is missing:
                del layer._get_value_
            else:
                layer._get_value_ = previous
        yield
        yield from native
    finally:
        native.close()
