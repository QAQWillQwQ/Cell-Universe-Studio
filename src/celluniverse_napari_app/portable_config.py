"""Compatibility entrypoint; implementation lives in runtime."""
import sys
from .runtime import portable_config as _implementation

sys.modules[__name__] = _implementation
