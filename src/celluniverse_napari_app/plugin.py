"""Compatibility entrypoint; implementation lives in app."""
import sys
from .app import plugin as _implementation

sys.modules[__name__] = _implementation
