"""Compatibility entrypoint; implementation lives in startup."""
import sys
from .startup import startup_entry as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.run_splash_process())
else:
    sys.modules[__name__] = _implementation
