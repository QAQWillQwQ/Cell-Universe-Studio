import importlib.util
from pathlib import Path
import pytest

MODULE = Path(__file__).resolve().parents[1] / "packaging/build_workspace.py"
SPEC = importlib.util.spec_from_file_location("studio_build_workspace", MODULE)
workspace = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workspace)


def test_plan_is_read_only_and_uses_existing_parent(tmp_path):
    output = tmp_path / "external drive" / "new build"
    plan = workspace.workspace_plan(output)
    assert not output.exists()
    assert plan["volume_probe"] == str(tmp_path)
    assert all(Path(path).is_relative_to(output) for path in plan["paths"].values())


def test_caches_and_temp_stay_under_output(tmp_path):
    plan = workspace.workspace_plan(tmp_path / "build")
    plan["space_ok"] = True
    inherited = {"TMPDIR": "/old", "PYINSTALLER_CONFIG_DIR": "/old", "KEEP": "yes"}
    environment = workspace.build_environment(plan, inherited)
    assert environment["KEEP"] == "yes"
    assert inherited["TMPDIR"] == "/old"
    for key in ("TMPDIR", "TMP", "TEMP", "PYINSTALLER_CONFIG_DIR", "XDG_CACHE_HOME", "NUMBA_CACHE_DIR", "MPLCONFIGDIR"):
        path = Path(environment[key])
        assert path.is_relative_to(tmp_path / "build")
        assert path.is_dir()


def test_insufficient_space_does_not_create_workspace(tmp_path):
    output = tmp_path / "build"
    plan = workspace.workspace_plan(output)
    plan.update(space_ok=False, free_bytes=1)
    with pytest.raises(RuntimeError, match="Not enough space"):
        workspace.build_environment(plan)
    assert not output.exists()


def test_prepare_only_needs_less_workspace(tmp_path):
    assert workspace.workspace_plan(tmp_path, prepare_only=True)["required_free_bytes"] < workspace.workspace_plan(tmp_path)["required_free_bytes"]


def test_reused_cache_link_cannot_escape_output(tmp_path):
    output = tmp_path / "build"
    output.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (output / "cache").symlink_to(outside, target_is_directory=True)
    plan = workspace.workspace_plan(output)
    plan["space_ok"] = True
    with pytest.raises(RuntimeError, match="outside output"):
        workspace.build_environment(plan)
    assert list(outside.iterdir()) == []
