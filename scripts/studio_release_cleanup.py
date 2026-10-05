"""Archive old source once, then remove only the frozen obsolete app entries."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import zipfile

try:
    from .install_verified_macos_app import bundle_files, digest
except ImportError:
    from install_verified_macos_app import bundle_files, digest


_COMPILED_MAGIC = {b"\x7fELF", b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca", b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca"}


def source_files(root: Path):
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or path.is_symlink():
            continue
        if any(part.startswith("._") or part in {"Frameworks", "_CodeSignature", "__pycache__", ".DS_Store"} for part in relative.parts):
            continue
        with path.open("rb") as handle:
            if handle.read(4) in _COMPILED_MAGIC:
                continue
        if path.suffix in {".pyc", ".pyo", ".o", ".a", ".dylib", ".so"}:
            continue
        yield path


def verify_archive(plan: dict) -> None:
    archive = Path(plan["archive"])
    if digest(archive) != plan["archive_sha256"]:
        raise ValueError("Old source archive changed; cleanup is refused.")
    with zipfile.ZipFile(archive) as handle:
        manifest = json.loads(handle.read("manifest.json"))
        if manifest != plan["source_archive_manifest"]:
            raise ValueError("Old source archive manifest differs from the cleanup plan.")
        for value in {item["sha256"] for item in manifest["files"]}:
            if hashlib.sha256(handle.read("blobs/" + value)).hexdigest() != value:
                raise ValueError("An archived old source file failed verification.")


def prepare_cleanup(source: Path, target: Path, obsolete: list[Path], archive: Path, plan_path: Path) -> dict:
    source, target = source.resolve(), target.resolve()
    if any(item.is_symlink() for item in obsolete):
        raise ValueError("Not an exact obsolete Dist directory: symlink")
    obsolete = [item.resolve() for item in obsolete]
    for item in obsolete:
        if item.is_symlink() or item.parent != target.parent or item == target or item.name.startswith(".") or not item.is_dir():
            raise ValueError(f"Not an exact obsolete Dist directory: {item}")
    before = bundle_files(target)
    records = [{"path": str(item), "files": bundle_files(item)} for item in obsolete]
    retained = {digest(path) for path in source_files(source)}
    archived = []
    blobs = {}
    for old in [target, *obsolete]:
        for path in source_files(old):
            value = digest(path)
            if value not in retained:
                archived.append({"path": str(path), "sha256": value, "bytes": path.stat().st_size})
                blobs.setdefault(value, path)
    archive_manifest = {"schema": 1, "new_app": str(source), "files": archived}
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as handle:
        for value, path in blobs.items():
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != value:
                raise ValueError(f"Old source changed while archiving: {path}")
            handle.writestr("blobs/" + value, data)
        handle.writestr("manifest.json", json.dumps(archive_manifest, ensure_ascii=False, indent=2))
    if bundle_files(target) != before or any(bundle_files(Path(record["path"])) != record["files"] for record in records):
        raise ValueError("An old app changed during preparation. No cleanup plan was published.")
    plan = {"schema": 1, "target": str(target), "target_before": before,
            "obsolete": records, "archive": str(archive), "archive_sha256": digest(archive),
            "source_archive_manifest": archive_manifest}
    verify_archive(plan)
    with plan_path.open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, ensure_ascii=False, indent=2)
    return plan


def validate_before_install(plan: dict) -> None:
    verify_archive(plan)
    target = Path(plan["target"])
    if target.is_symlink() or bundle_files(target) != plan["target_before"]:
        raise ValueError("The installed app changed since cleanup preparation; nothing was replaced.")
    for record in plan["obsolete"]:
        path = Path(record["path"])
        if path.is_symlink() or path.parent != target.parent or path == target or not path.is_dir() or bundle_files(path) != record["files"]:
            raise ValueError(f"An obsolete Dist entry changed; cleanup is refused: {path}")


def cleanup_after_install(plan: dict, installed: dict, new_app_files: dict) -> dict:
    verify_archive(plan)
    target = Path(plan["target"])
    if installed.get("status") != "installed" or installed.get("target") != str(target) or bundle_files(target) != new_app_files:
        raise ValueError("The new app is not verified in its normal location; cleanup is refused.")
    backup = Path(installed["backup"]) if installed.get("backup") else None
    if backup is None or backup.is_symlink() or not backup.is_dir() or backup == target or backup.is_relative_to(target) or target.is_relative_to(backup):
        raise ValueError("The previous app backup has an invalid location.")
    if bundle_files(backup) != plan["target_before"]:
        raise ValueError("The previous app backup differs from archived source evidence.")
    # Validate every deletion before deleting any directory. Unknown new files
    # or directories are never swept up by a wildcard.
    for record in plan["obsolete"]:
        path = Path(record["path"])
        if path.is_symlink() or path.parent != target.parent or path == target or not path.is_dir() or bundle_files(path) != record["files"]:
            raise ValueError(f"An obsolete Dist entry changed: {path}")
    removed = []
    for record in [*plan["obsolete"], {"path": str(backup), "files": plan["target_before"]}]:
        path = Path(record["path"])
        if bundle_files(path) != record["files"]:
            raise ValueError(f"An obsolete app changed immediately before removal: {path}")
        shutil.rmtree(path)
        removed.append(str(path))
    return {"status": "cleaned", "removed": removed, "source_archive": plan["archive"], "archive_sha256": plan["archive_sha256"]}
