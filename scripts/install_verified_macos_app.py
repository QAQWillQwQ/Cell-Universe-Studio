#!/usr/bin/env python3
"""Install a pinned Studio build without stopping any running editor.

The build stays separate from installation. macOS exchanges the prepared and
current bundles atomically; the previous app is kept for rollback.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
import uuid

APP_ID = "com.celluniverse.cellgenesisstudio"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def bundle_files(root: Path) -> dict:
    records = {}
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root)
        if any(part.startswith("._") or part == ".DS_Store" for part in relative.parts):
            continue  # Finder metadata differs between APFS and external volumes.
        if item.is_symlink():
            if not item.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Bundle symlink escapes its directory: {relative}")
            records[str(relative)] = {"symlink": os.readlink(item)}
        elif item.is_file():
            records[str(relative)] = {"sha256": digest(item), "bytes": item.stat().st_size}
    return records


def verify_signature(root: Path) -> None:
    metadata = plistlib.loads((root / "Contents/Info.plist").read_bytes())
    if metadata.get("CFBundleIdentifier") != APP_ID:
        raise ValueError("This is not a Cell Universe Studio application bundle.")
    subprocess.run(
        ["/usr/bin/codesign", "--verify", "--deep", "--strict", str(root)],
        check=True, capture_output=True, text=True,
    )


def _darwin_process_commands() -> list[tuple[int, str]]:
    """Read executable and argv through macOS APIs when spawning ps is denied.

    Only Python and shell argv need inspection. Environment strings returned by
    KERN_PROCARGS2 are deliberately not decoded, retained or logged.
    """
    if sys.platform != "darwin":
        raise RuntimeError("Process inspection is unavailable")
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    libc = ctypes.CDLL(None, use_errno=True)
    pids = (ctypes.c_int * 65536)()
    count = lib.proc_listpids(1, 0, pids, ctypes.sizeof(pids))
    if count <= 0:
        raise RuntimeError("Cannot inspect running Studio processes")
    commands = []
    for pid in pids[:count // ctypes.sizeof(ctypes.c_int)]:
        path_buffer = ctypes.create_string_buffer(4096)
        if lib.proc_pidpath(pid, path_buffer, len(path_buffer)) <= 0:
            continue  # Exited or another user's protected system process.
        path = os.fsdecode(path_buffer.value)
        if any(name + ".app/Contents/MacOS/" in path for name in ("Cell Universe Studio", "Cell Genesis Studio")):
            commands.append((pid, path))
            continue
        if not (re.fullmatch(r"[Pp]ython(?:\d+(?:\.\d+)*)?", Path(path).name)
                or Path(path).name in {"zsh", "bash"}):
            continue
        mib = (ctypes.c_int * 3)(1, 49, pid)  # CTL_KERN, KERN_PROCARGS2
        size = ctypes.c_size_t(262144)
        buffer = ctypes.create_string_buffer(size.value)
        if libc.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0) != 0:
            if ctypes.get_errno() == 3:  # ESRCH: process ended between checks.
                continue
            raise RuntimeError(f"Cannot inspect Python or shell PID {pid}; installed app was kept")
        raw = buffer.raw[:size.value]
        argc = int.from_bytes(raw[:4], sys.byteorder)
        cursor = raw.find(b"\0", 4) + 1
        while cursor < len(raw) and raw[cursor] == 0:
            cursor += 1
        argv = []
        for _ in range(argc):
            end = raw.find(b"\0", cursor)
            if end < cursor:
                raise RuntimeError("Incomplete process argv; installed app was kept")
            argv.append(os.fsdecode(raw[cursor:end]))
            cursor = end + 1
        commands.append((pid, " ".join(argv)))
    return commands


def running_studio_processes() -> list[int]:
    # Check all Studio workspaces conservatively. Python's command line does
    # not carry the app path, so checking only the launcher would miss editors.
    try:
        result = subprocess.run(
            ["/bin/ps", "-axww", "-o", "pid=,command="],
            check=True, capture_output=True, text=True,
        )
        if not result.stdout.strip():
            raise RuntimeError("Process inspection returned no data; installation is refused.")
        commands = [(int(fields[0]), fields[1]) for line in result.stdout.splitlines()
                    if len(fields := line.strip().split(None, 1)) == 2]
    except (OSError, subprocess.CalledProcessError):
        commands = _darwin_process_commands()
    running = []
    for pid, command in commands:
        if (
            "-m celluniverse_napari_app." in command
            or "Cell Genesis Studio.app/Contents/MacOS/" in command
            or "Cell Genesis Studio.app/Contents/Resources/local_launcher.py" in command
            or "Cell Universe Studio.app/Contents/MacOS/" in command
            or "Cell Universe Studio.app/Contents/Resources/local_launcher.py" in command
            or "/MacOS/CellGenesisStudio" in command
            or "/Resources/launcher.zsh" in command and any(name in command for name in ("Cell Universe Studio", "Cell Genesis Studio"))
            or re.search(r"(?:^|[\s/])(?:cell-genesis-studio|celluniverse-local-app)(?:\s|$)", command)
        ):
            running.append(int(pid))
    return running


def require_closed() -> None:
    running = running_studio_processes()
    if running:
        raise RuntimeError(
            "Studio is still running (PID " + ", ".join(map(str, running)) + "). "
            "Save your annotations, quit every Studio window, then run this installer again. "
            "No process was stopped and no installed app was changed."
        )


def exchange_bundles(left: Path, right: Path) -> None:
    if sys.platform != "darwin":
        raise RuntimeError("Atomic application exchange requires macOS.")
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renamex_np
    rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(os.fsencode(left), os.fsencode(right), 2):  # RENAME_SWAP
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def register_bundle(target: Path) -> bool:
    register = Path("/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister")
    if not register.is_file():
        return False
    subprocess.run([str(register), "-f", str(target)], check=True, capture_output=True, text=True)
    return True


def freeze(source: Path, manifest: Path) -> dict:
    verify_signature(source)
    evidence = dict(schema=1, source=str(source), files=bundle_files(source))
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # Never silently replace the evidence for a previously prepared installer.
    with manifest.open("x", encoding="utf-8") as handle:
        json.dump(evidence, handle, ensure_ascii=False, indent=2)
    return evidence


def install(source: Path, target: Path, manifest: Path, manifest_sha256: str,
            backup_dir: Path, receipt: Path) -> dict:
    if source == target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("Source and destination must be separate application bundles.")
    if digest(manifest) != manifest_sha256:
        raise ValueError("The frozen build manifest changed; installation is refused.")
    evidence = json.loads(manifest.read_text(encoding="utf-8"))
    if evidence.get("schema") != 1 or evidence.get("source") != str(source):
        raise ValueError("The frozen manifest names a different source build.")
    if receipt.exists():
        raise ValueError("An install receipt already exists. Preserve it and choose a new receipt path.")
    verify_signature(source)
    if bundle_files(source) != evidence["files"]:
        raise ValueError("The source build changed after validation.")
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.parent / ".cell_genesis_install.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_closed()
        if target.exists():
            # Older local builds may be unsigned after edits. Preserve them;
            # still require the correct application identity before replacing.
            metadata = plistlib.loads((target / "Contents/Info.plist").read_bytes())
            if metadata.get("CFBundleIdentifier") != APP_ID:
                raise ValueError("The destination is not a Studio app.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        token = uuid.uuid4().hex[:8]
        staging = target.parent / f".Studio-install-{token}.app"
        backup = backup_dir / f"Cell Universe Studio-before-{stamp}-{token}.app"
        backup_dir.mkdir(parents=True, exist_ok=True)
        receipt.parent.mkdir(parents=True, exist_ok=True)
        # Do not turn exFAT attribute companions into extra signed resources
        # when staging on APFS. Payload hashes still verify every real file.
        shutil.copytree(source, staging, symlinks=True, ignore=shutil.ignore_patterns("._*"))
        try:
            verify_signature(staging)
            if bundle_files(staging) != evidence["files"]:
                raise ValueError("The prepared app differs from the verified build.")
            require_closed()  # Check again after the copy, immediately before exchange.
        except BaseException:
            shutil.rmtree(staging)
            raise
        old_files = bundle_files(target) if target.exists() else None
        if target.exists():
            exchange_bundles(staging, target)
        else:
            os.replace(staging, target)
        result = dict(schema=1, status="installed", installed_at_utc=stamp,
                      source=str(source), target=str(target),
                      manifest=str(manifest), manifest_sha256=manifest_sha256,
                      backup=None, app_launched=False)
        try:
            verify_signature(target)
            if bundle_files(target) != evidence["files"]:
                raise ValueError("Installed bundle verification failed.")
        except BaseException:
            if old_files is not None:
                exchange_bundles(staging, target)
            else:
                os.replace(target, staging)
            raise
        if old_files is not None:
            # After atomic exchange staging contains the complete old app.
            # If backup storage fails, it remains there; never delete it.
            try:
                shutil.copytree(staging, backup, symlinks=True, ignore=shutil.ignore_patterns("._*"))
                if bundle_files(backup) != old_files:
                    raise ValueError("Backup verification failed.")
            except Exception as exc:
                result["backup"] = str(staging)
                result["backup_warning"] = str(exc)
            else:
                # Once verified, this is the complete rollback copy even if
                # cleaning its temporary duplicate later fails halfway.
                result["backup"] = str(backup)
                try:
                    shutil.rmtree(staging)
                except Exception as exc:
                    result["cleanup_warning"] = str(exc)
                    result["cleanup_residue"] = str(staging)
        try:
            result["launch_services_registered"] = register_bundle(target)
        except Exception as exc:
            result["launch_services_registered"] = False
            result["registration_warning"] = str(exc)
        with receipt.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--freeze-manifest", action="store_true")
    parser.add_argument("--target", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    try:
        if args.freeze_manifest:
            freeze(args.source.resolve(), args.manifest.resolve())
            print("Build frozen. Manifest SHA256: " + digest(args.manifest))
        else:
            if not all((args.target, args.manifest_sha256, args.backup_dir, args.receipt)):
                parser.error("Installation requires target, manifest SHA256, backup directory and receipt.")
            result = install(args.source.resolve(), args.target.resolve(), args.manifest.resolve(),
                             args.manifest_sha256, args.backup_dir.resolve(), args.receipt.resolve())
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print("Studio installation stopped: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
