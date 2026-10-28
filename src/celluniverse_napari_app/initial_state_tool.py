"""Compatibility entrypoint; implementation lives in editor."""
import sys
from .editor import initial_state_tool as _implementation

sys.modules[__name__] = _implementation
