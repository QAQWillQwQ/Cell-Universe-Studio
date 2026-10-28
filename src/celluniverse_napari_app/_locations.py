"""Stable source and asset locations shared by every feature package.

Feature modules must not count their own parent directories to find resources.
The package layout is identical in development, local apps and frozen apps.
"""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
RESOURCE_ROOT = PACKAGE_ROOT / "resources"
SOURCE_ROOT = PACKAGE_ROOT.parent
STUDIO_ROOT = SOURCE_ROOT.parent


def repository_root_for(module_path: Path) -> Path:
    """Find the source tree owning either a legacy or nested module path."""
    module_path = Path(module_path).expanduser().resolve(strict=False)
    for parent in module_path.parents:
        if parent.name == "celluniverse_napari_app":
            return parent.parent.parent
    # Existing callers may pass a synthetic <repo>/src/package/module.py path
    # when inspecting another installation. Preserve that discovery contract.
    return module_path.parents[2]
