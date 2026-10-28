"""Compatibility entrypoint; implementation lives in app."""
import sys
from .app import bootstrap as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.main())
else:
    sys.modules[__name__] = _implementation
