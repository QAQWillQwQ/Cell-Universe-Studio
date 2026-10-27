"""Product rename keeps the directory identity used by existing Dock bookmarks."""
import importlib.util
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import patch
import pytest

spec = importlib.util.spec_from_file_location("product_build", Path(__file__).resolve().parents[1] / "scripts/build_studio_macos.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)

@pytest.mark.parametrize("fail_verification", [False, True])
def test_rename_keeps_bookmark_or_restores_original(tmp_path, fail_verification):
    legacy = tmp_path / "Cell Genesis Studio.app"
    target = tmp_path / "Cell Universe Studio.app"
    for app, text in ((legacy, "old"), (target, "new")):
        (app / "Contents").mkdir(parents=True)
        (app / "Contents/payload").write_text(text)
    inode = legacy.stat().st_ino
    def exchange(left, right):
        scratch = left.with_name("swap")
        left.rename(scratch)
        right.rename(left)
        scratch.rename(right)
    installer = SimpleNamespace(require_closed=lambda: None, exchange_bundles=exchange,
        bundle_files=lambda app: (app / "Contents/payload").read_text())
    def verify(app):
        if fail_verification:
            raise ValueError("signature failure")
    with patch.object(build, "verify_signature", side_effect=verify), patch.object(build, "remove_generated", side_effect=shutil.rmtree):
        if fail_verification:
            with pytest.raises(ValueError, match="signature failure"):
                build.finish_product_rename(legacy, target, installer)
            assert legacy.stat().st_ino == inode
            assert (legacy / "Contents/payload").read_text() == "old"
            assert (target / "Contents/payload").read_text() == "new"
        else:
            build.finish_product_rename(legacy, target, installer)
            assert not legacy.exists()
            assert target.stat().st_ino == inode
            assert (target / "Contents/payload").read_text() == "new"
        assert not list(tmp_path.glob(".Studio-local-*"))
