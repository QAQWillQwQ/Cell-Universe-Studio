"""Feature packages retain public entries, resources and frozen Python closure."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/celluniverse_napari_app"
FEATURES = {
    "algorithms", "annotations", "app", "core", "datasets", "diagnostics", "editor",
    "export", "replay", "runtime", "startup", "tracking", "ui", "validation",
}
PUBLIC_ENTRIES = {
    "bootstrap": "app.bootstrap",
    "cli": "app.cli",
    "plugin": "app.plugin",
    "startup_entry": "startup.startup_entry",
    "portable_config": "runtime.portable_config",
    "initial_state_tool": "editor.initial_state_tool",
}


def test_feature_packages_have_one_home_and_the_root_only_keeps_public_entries():
    for feature in FEATURES:
        assert (PACKAGE / feature / "__init__.py").is_file(), feature
    root_modules = {path.stem for path in PACKAGE.glob("*.py")}
    assert root_modules == {"__init__", "_locations", *PUBLIC_ENTRIES}
    assert (PACKAGE / "editor/initial_state_tool.py").is_file()
    assert (PACKAGE / "tracking/lineage_creator.py").is_file()
    assert (PACKAGE / "annotations/gt_save_transaction.py").is_file()


@pytest.mark.parametrize("public,canonical", PUBLIC_ENTRIES.items())
def test_public_entries_share_the_implementation_module_and_patch_namespace(public, canonical):
    # Initializing the editor first redirects Napari caches before another
    # feature imports Napari. No QApplication or visible viewer is created.
    importlib.import_module("celluniverse_napari_app.editor.initial_state_tool")
    implementation = importlib.import_module("celluniverse_napari_app." + canonical)
    compatibility = importlib.import_module("celluniverse_napari_app." + public)
    assert compatibility is implementation
    sentinel = object()
    attribute = "_layout_identity_probe"
    previous = getattr(implementation, attribute, sentinel)
    try:
        setattr(compatibility, attribute, sentinel)
        assert getattr(implementation, attribute) is sentinel
        assert sys.modules["celluniverse_napari_app." + public] is implementation
    finally:
        if previous is sentinel:
            delattr(implementation, attribute)
        else:
            setattr(implementation, attribute, previous)


def test_shared_locations_resolve_resources_and_both_source_layouts(tmp_path):
    from celluniverse_napari_app import _locations as locations

    assert locations.PACKAGE_ROOT == PACKAGE
    assert locations.RESOURCE_ROOT == PACKAGE / "resources"
    assert locations.SOURCE_ROOT == ROOT / "src"
    assert locations.STUDIO_ROOT == ROOT
    for relative in ("CellGenesisStudio.png", "startup_growing/glyph_paths.json",
                     "startup_clear/glass_title.png", "ground_truth/manifest.json"):
        assert (locations.RESOURCE_ROOT / relative).is_file(), relative
    assert (locations.PACKAGE_ROOT / "napari.yaml").is_file()
    for root in (tmp_path / "renamed checkout", tmp_path / "Studio.app/Contents/Resources/app"):
        for relative in ("bootstrap.py", "editor/initial_state_tool.py", "startup/startup_entry.py"):
            module_path = root / "src/celluniverse_napari_app" / relative
            assert locations.repository_root_for(module_path) == root


def test_source_snapshot_includes_nested_packages_and_public_entries():
    spec = importlib.util.spec_from_file_location("layout_source_snapshot", ROOT / "packaging/source_snapshot.py")
    snapshot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(snapshot)
    inputs = {path.relative_to(ROOT) for path in snapshot._inputs(ROOT)}
    expected = {path.relative_to(ROOT) for path in PACKAGE.rglob("*.py")
                if "__pycache__" not in path.parts and not path.name.startswith("._")}
    assert expected <= inputs
    assert Path("src/celluniverse_napari_app/editor/initial_state_tool.py") in inputs
    assert Path("src/celluniverse_napari_app/runtime/portable_config.py") in inputs


def test_all_modules_import_and_roundtrip_through_a_real_pyz(tmp_path):
    pytest.importorskip("PyInstaller")
    # A fresh process catches import order/circular dependency mistakes. This
    # verifies Python collection and PYZ serialization, not native dependency
    # closure, real GPU rendering or execution on a clean computer.
    code = r'''
import importlib, importlib.util, json, sys
from pathlib import Path
root, output = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root / "src"))
importlib.import_module("celluniverse_napari_app.editor.initial_state_tool")
package = root / "src/celluniverse_napari_app"
modules = {}
for source in sorted(package.rglob("*.py")):
    if "__pycache__" in source.parts or source.name.startswith("._"):
        continue
    parts = source.relative_to(root / "src").with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    name = ".".join(parts)
    importlib.import_module(name)
    modules[name] = source
from PyInstaller.utils.hooks import collect_submodules
collected = set(collect_submodules("celluniverse_napari_app"))
assert not set(modules) - collected, sorted(set(modules) - collected)
from PyInstaller.archive.writers import ZlibArchiveWriter
from PyInstaller.loader.pyimod01_archive import ZlibArchiveReader
spec = importlib.util.spec_from_file_location("layout_snapshot", root / "packaging/source_snapshot.py")
snapshot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snapshot)
codes = {name: compile(path.read_bytes(), str(path), "exec", dont_inherit=True, optimize=0)
         for name, path in modules.items()}
destination = output / "layout.pyz"
ZlibArchiveWriter(str(destination), [(name, str(path), "PYMODULE") for name, path in modules.items()], codes)
archive = ZlibArchiveReader(str(destination), check_pymagic=True)
assert set(archive.toc) == set(modules)
for name, expected in codes.items():
    assert snapshot.normalize_code(archive.extract(name)) == snapshot.normalize_code(expected), name
print(json.dumps({"imported": len(modules), "collected": len(collected), "pyz_verified": len(codes)}))
'''
    environment = dict(os.environ)
    environment.update(
        QT_QPA_PLATFORM="offscreen", CELL_GENESIS_USE_TMP_NAPARI_DIRS="1",
        CELL_GENESIS_DISABLE_GLASS="1", PYTHONDONTWRITEBYTECODE="1",
        NUMBA_CACHE_DIR=str(tmp_path / "numba"), XDG_CACHE_HOME=str(tmp_path / "cache"),
        NAPARI_CONFIG=str(tmp_path / "napari.yaml"),
        CELL_GENESIS_RECOVERY_DIR=str(tmp_path / "recovery"),
    )
    result = subprocess.run([sys.executable, "-B", "-c", code, str(ROOT), str(tmp_path)],
                            env=environment, cwd=tmp_path, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, (result.stdout + result.stderr)[-10000:]
    report = json.loads(result.stdout.splitlines()[-1])
    assert report["imported"] == report["pyz_verified"]
    assert report["collected"] >= report["imported"]
