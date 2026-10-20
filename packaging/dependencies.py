"""Collect imports of shipped runtime entry points, not historical experiments."""
from __future__ import annotations

import ast
import json
from pathlib import Path

ENTRY_SCRIPTS = (
    "scripts/hayes_demo_runtime.py",
    "scripts/run_cell_lumen_true_rolling_audit.py",
    "scripts/run_cell_lumen_pending_repair_audit.py",
    "scripts/export_fine_shape_masks_from_cells.py",
    "scripts/build_embryo_showcase_mp4.py",
)
TOOL_DIRECTORY = "config/A549 lung cancer/cell_illuminate_Tuning/tools"
FINE_SHAPE_SCRIPTS = (
    "prototype_a549_fine_shape.py", "prototype_a549_fine_shape_v2.py",
    "prototype_a549_fine_shape_center_only_v4.py", "prototype_a549_fine_shape_soft_bound_v5.py",
    "prototype_cell_lumen_fine_shape_multi_instance_v1.py",
)


def platform_candidate(root: Path, candidate: Path | None) -> Path | None:
    """Resolve one explicitly selected generated experiment, never a glob."""
    if candidate is None:
        return None
    root = root.resolve()
    chosen = candidate.expanduser().resolve(strict=True)
    if chosen.parent != root / "runtime" or not chosen.name.startswith("platform_") or not chosen.is_dir():
        raise ValueError("Platform candidate must be one direct runtime/platform_* directory inside the algorithm root")
    provenance = json.loads((chosen / "provenance.json").read_text(encoding="utf-8"))
    if provenance.get("schema") != "cell_genesis_platform_candidates_v1" or provenance.get("production_eligible") is not False:
        raise ValueError("Platform candidate needs generated provenance and production_eligible=false")
    return chosen.relative_to(root)


def include_resource(relative: Path, candidate: Path | None = None) -> bool:
    parts = relative.parts
    if any(part in {".git", "__pycache__", ".DS_Store"} or part.startswith((".platform_prepare_", "._")) for part in parts) or relative.suffix in {".pyc", ".pyo"}:
        return False
    if len(parts) >= 2 and parts[0] == "runtime" and parts[1].startswith("platform_"):
        return candidate is not None and relative.is_relative_to(candidate)
    default_backend = len(parts) == 2 and parts[0] == "build" and relative.name in {
        "celluniverse", "celluniverse.exe", "standalone_candidate_ledger_audit", "standalone_candidate_ledger_audit.exe"}
    # Windows native targets need their exact app-local OpenCV/TIFF closure.
    # Keep only the staged immediate DLL siblings, not CMake/Release trees or
    # unrelated build artifacts. PyInstaller preserves this relative directory.
    default_native_dll = len(parts) == 2 and parts[0] == "build" and relative.suffix.lower() == ".dll"
    return "build" not in parts or default_backend or default_native_dll


def imports(path: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules, scripts = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(item.name for item in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".py"):
            scripts.add(node.value)
    return modules, scripts


def local_module(module: str, path: Path, root: Path) -> Path | None:
    parts = module.split(".")
    parent = path.parent
    while parent == root or parent.is_relative_to(root):
        for candidate in (parent.joinpath(*parts).with_suffix(".py"), parent.joinpath(*parts, "__init__.py")):
            if candidate.is_file():
                return candidate
        parent = parent.parent
    return None


def runtime_imports(root: Path) -> tuple[set[Path], set[str]]:
    root = root.resolve()
    manifest = json.loads((root / "portable_releases_manifest.json").read_text(encoding="utf-8"))
    pending = {root / relative for relative in manifest["files"] if relative.endswith(".py")}
    pending.update(root / relative for relative in ENTRY_SCRIPTS)
    pending.update(root / TOOL_DIRECTORY / name for name in FINE_SHAPE_SCRIPTS)
    pending = {path for path in pending if path.is_file()}
    selected, external = set(), set()
    while pending:
        path = pending.pop().resolve()
        if path in selected or not path.is_relative_to(root):
            continue
        selected.add(path)
        modules, scripts = imports(path)
        for module in modules:
            local = local_module(module, path, root)
            if local is not None:
                pending.add(local)
            elif module != "__future__":
                external.add(module)
        for relative in scripts:
            for base in (path.parent, root / "scripts", root / TOOL_DIRECTORY):
                candidate = (base / relative).resolve()
                if candidate.is_relative_to(root) and candidate.is_file():
                    pending.add(candidate)
    # The frozen runtime deliberately imports sibling modules such as common
    # after setting sys.path. Keep these as source data, not globally frozen
    # modules where three historical versions with the same name would collide.
    local_names = {path.stem for path in selected}
    return selected, {module for module in external if module.split(".")[0] not in local_names}
