#!/usr/bin/env python3
"""Copy and relink the native libraries used by a macOS executable.

The bundler deliberately works on an already compiled executable.  It does not
build or modify the C++ source tree.  Every non-system dependency discovered by
``otool`` is copied into one Frameworks directory and changed to an ``@rpath``
reference.  The verification command checks the finished dependency graph and
fails if any link or run path still points outside the application bundle.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence


SYSTEM_LIBRARY_ROOTS = (
    Path("/System/Library"),
    Path("/usr/lib"),
    Path("/Library/Apple/System/Library"),
    Path("/System/Cryptexes/OS/usr/lib"),
    Path("/System/Volumes/Preboot/Cryptexes/OS/usr/lib"),
)

_DEPENDENCY_PATTERN = re.compile(
    r"^\s*(.+?)\s+\((?:compatibility|current) version\b.*\)\s*$"
)


class BundleError(RuntimeError):
    """Raised when a safe, self-contained native bundle cannot be produced."""


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def parse_otool_dependencies(output: str) -> tuple[str, ...]:
    """Return dependency or install-name entries from ``otool -L`` output."""

    dependencies: list[str] = []
    for line in output.splitlines():
        match = _DEPENDENCY_PATTERN.match(line)
        if match:
            dependencies.append(match.group(1))
    return _unique(dependencies)


def parse_otool_install_ids(output: str) -> tuple[str, ...]:
    """Return install IDs from ``otool -D`` output, including fat binaries."""

    install_ids: list[str] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.endswith(":"):
            continue
        # Universal binaries add an architecture heading before each ID.
        if "(architecture " in line and line.endswith(")"):
            continue
        install_ids.append(line)
    return _unique(install_ids)


def parse_otool_rpaths(output: str) -> tuple[str, ...]:
    """Return LC_RPATH values from ``otool -l`` output."""

    rpaths: list[str] = []
    awaiting_path = False
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line == "cmd LC_RPATH":
            awaiting_path = True
            continue
        if awaiting_path and line.startswith("path "):
            value = line[5:]
            marker = value.rfind(" (offset ")
            if marker >= 0:
                value = value[:marker]
            value = value.strip()
            if value:
                rpaths.append(value)
            awaiting_path = False
        elif awaiting_path and line.startswith("Load command "):
            awaiting_path = False
    return _unique(rpaths)


def _normal_path(path: Path) -> Path:
    return Path(os.path.abspath(os.path.normpath(os.fspath(path))))


def _is_within(path: Path, root: Path) -> bool:
    path = _normal_path(path)
    root = _normal_path(root)
    try:
        return os.path.commonpath((os.fspath(path), os.fspath(root))) == os.fspath(root)
    except ValueError:
        return False


def is_system_path(path: str | Path) -> bool:
    """Return whether an absolute path is provided by macOS itself."""

    candidate = Path(path)
    if not candidate.is_absolute():
        return False
    return any(_is_within(candidate, root) for root in SYSTEM_LIBRARY_ROOTS)


def is_system_reference(reference: str) -> bool:
    return reference.startswith("/") and is_system_path(reference)


def _token_path(token: str, relative: str) -> str:
    relative = relative.replace(os.sep, "/")
    return token if relative in ("", ".") else f"{token}/{relative}"


def expand_run_path(
    value: str,
    *,
    owner_path: Path,
    executable_path: Path,
) -> Path | None:
    """Expand one LC_RPATH value using the image which owns that command."""

    if value == "@loader_path":
        return _normal_path(owner_path.parent)
    if value.startswith("@loader_path/"):
        return _normal_path(owner_path.parent / value[len("@loader_path/") :])
    if value == "@executable_path":
        return _normal_path(executable_path.parent)
    if value.startswith("@executable_path/"):
        return _normal_path(executable_path.parent / value[len("@executable_path/") :])
    if value.startswith("@"):
        return None
    path = Path(value)
    if not path.is_absolute():
        path = owner_path.parent / path
    return _normal_path(path)


@dataclass(frozen=True)
class RunPath:
    value: str
    owner_path: Path


def dependency_candidates(
    reference: str,
    *,
    loader_path: Path,
    executable_path: Path,
    run_paths: Sequence[RunPath],
) -> tuple[Path, ...]:
    """Build dyld-style candidate paths for one dependency reference."""

    if reference == "@loader_path":
        return (_normal_path(loader_path.parent),)
    if reference.startswith("@loader_path/"):
        return (_normal_path(loader_path.parent / reference[len("@loader_path/") :]),)
    if reference == "@executable_path":
        return (_normal_path(executable_path.parent),)
    if reference.startswith("@executable_path/"):
        return (
            _normal_path(executable_path.parent / reference[len("@executable_path/") :]),
        )
    if reference.startswith("@rpath/"):
        suffix = reference[len("@rpath/") :]
        candidates = []
        for run_path in run_paths:
            expanded = expand_run_path(
                run_path.value,
                owner_path=run_path.owner_path,
                executable_path=executable_path,
            )
            if expanded is not None:
                candidates.append(_normal_path(expanded / suffix))
        return tuple(dict.fromkeys(candidates))
    if reference.startswith("@"):
        return ()
    path = Path(reference)
    if not path.is_absolute():
        path = loader_path.parent / path
    return (_normal_path(path),)


def resolve_dependency_reference(
    reference: str,
    *,
    loader_path: Path,
    executable_path: Path,
    run_paths: Sequence[RunPath],
) -> Path:
    """Resolve a dependency and explain all attempted paths on failure."""

    candidates = dependency_candidates(
        reference,
        loader_path=loader_path,
        executable_path=executable_path,
        run_paths=run_paths,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    attempted = ", ".join(os.fspath(path) for path in candidates) or "no usable path"
    raise BundleError(
        f"Could not resolve dependency {reference!r} used by {loader_path}. "
        f"Tried: {attempted}"
    )


@dataclass(frozen=True)
class MachOInfo:
    dependencies: tuple[str, ...]
    rpaths: tuple[str, ...] = ()
    install_ids: tuple[str, ...] = ()

    @property
    def linked_dependencies(self) -> tuple[str, ...]:
        install_ids = set(self.install_ids)
        return tuple(item for item in self.dependencies if item not in install_ids)


class MachOTools:
    """Small checked wrapper around Apple's Mach-O command line tools."""

    def __init__(self) -> None:
        self.otool = self._find_tool("otool")
        self.install_name_tool = self._find_tool("install_name_tool")

    @staticmethod
    def _find_tool(name: str) -> str:
        candidate = shutil.which(name)
        if candidate:
            return candidate
        standard = Path("/usr/bin") / name
        if standard.is_file():
            return os.fspath(standard)
        raise BundleError(
            f"Required macOS tool {name!r} was not found. Run this helper on macOS "
            "with the Xcode command line tools installed."
        )

    @staticmethod
    def _run(command: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        try:
            completed = subprocess.run(
                list(command),
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as exc:
            raise BundleError(f"Could not run {command[0]!r}: {exc}") from exc
        if check and completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "unknown error"
            raise BundleError(f"Command failed: {' '.join(command)}\n{detail}")
        return completed

    def inspect(self, image_path: Path) -> MachOInfo:
        dependency_result = self._run((self.otool, "-L", os.fspath(image_path)))
        rpath_result = self._run((self.otool, "-l", os.fspath(image_path)))
        install_id_result = self._run(
            (self.otool, "-D", os.fspath(image_path)),
            check=False,
        )
        install_ids = (
            parse_otool_install_ids(install_id_result.stdout)
            if install_id_result.returncode == 0
            else ()
        )
        return MachOInfo(
            dependencies=parse_otool_dependencies(dependency_result.stdout),
            rpaths=parse_otool_rpaths(rpath_result.stdout),
            install_ids=install_ids,
        )

    def rewrite(
        self,
        image_path: Path,
        *,
        changes: Sequence[tuple[str, str]],
        install_id: str | None,
        delete_rpaths: Sequence[str],
        add_rpath: str | None,
    ) -> None:
        command = [self.install_name_tool]
        if install_id is not None:
            command.extend(("-id", install_id))
        for old_reference, new_reference in changes:
            if old_reference != new_reference:
                command.extend(("-change", old_reference, new_reference))
        for run_path in _unique(delete_rpaths):
            command.extend(("-delete_rpath", run_path))
        if add_rpath is not None:
            command.extend(("-add_rpath", add_rpath))
        if len(command) == 1:
            return

        mode = image_path.stat().st_mode
        if not mode & stat.S_IWUSR:
            image_path.chmod(mode | stat.S_IWUSR)
        command.append(os.fspath(image_path))
        self._run(command)


@dataclass
class ImagePlan:
    source: Path
    destination: Path
    info: MachOInfo
    is_executable: bool = False
    inherited_run_paths: tuple[RunPath, ...] = ()
    changes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BundleResult:
    copied_libraries: tuple[Path, ...]
    verified_images: int


class NativeDependencyBundler:
    """Discover, copy, relink, and verify one native executable."""

    def __init__(
        self,
        executable_path: Path,
        frameworks_dir: Path,
        *,
        tools: MachOTools | None = None,
    ) -> None:
        self.executable_path = _normal_path(executable_path.expanduser())
        self.frameworks_dir = _normal_path(frameworks_dir.expanduser())
        self.tools = tools or MachOTools()

    def _validate_inputs(self) -> None:
        if not self.executable_path.is_file():
            raise BundleError(f"Mach-O executable does not exist: {self.executable_path}")
        if self.frameworks_dir == self.executable_path or _is_within(
            self.executable_path, self.frameworks_dir
        ):
            raise BundleError("The executable cannot be inside the Frameworks directory")

    def discover(self) -> tuple[ImagePlan, ...]:
        """Create the complete copy and rewrite plan without changing any files."""

        self._validate_inputs()
        executable_info = self.tools.inspect(self.executable_path)
        executable_key = self.executable_path.resolve(strict=True)
        root = ImagePlan(
            source=self.executable_path,
            destination=self.executable_path,
            info=executable_info,
            is_executable=True,
        )
        plans: dict[Path, ImagePlan] = {executable_key: root}
        destination_sources: dict[str, Path] = {}
        pending = [executable_key]

        while pending:
            image_key = pending.pop(0)
            image = plans[image_key]
            own_run_paths = tuple(
                RunPath(value, image.source) for value in image.info.rpaths
            )
            effective_run_paths = tuple(
                dict.fromkeys((*own_run_paths, *image.inherited_run_paths))
            )

            for reference in image.info.linked_dependencies:
                if is_system_reference(reference):
                    continue
                resolved = resolve_dependency_reference(
                    reference,
                    loader_path=image.source,
                    executable_path=self.executable_path,
                    run_paths=effective_run_paths,
                )
                if is_system_path(resolved):
                    continue

                source_key = resolved.resolve(strict=True)
                if source_key == executable_key:
                    raise BundleError(
                        f"Executable dependency {reference!r} unexpectedly resolves back "
                        f"to the executable itself: {self.executable_path}"
                    )

                dependency_plan = plans.get(source_key)
                if dependency_plan is None:
                    basename = resolved.name
                    previous_source = destination_sources.get(basename)
                    if previous_source is not None and previous_source != source_key:
                        raise BundleError(
                            "Cannot safely flatten native libraries because two different "
                            f"files have the basename {basename!r}:\n"
                            f"  {previous_source}\n  {source_key}"
                        )
                    destination_sources[basename] = source_key
                    destination = self.frameworks_dir / basename
                    dependency_plan = ImagePlan(
                        source=resolved,
                        destination=destination,
                        info=self.tools.inspect(resolved),
                        inherited_run_paths=effective_run_paths,
                    )
                    plans[source_key] = dependency_plan
                    pending.append(source_key)
                else:
                    merged = tuple(
                        dict.fromkeys(
                            (*dependency_plan.inherited_run_paths, *effective_run_paths)
                        )
                    )
                    if merged != dependency_plan.inherited_run_paths:
                        dependency_plan.inherited_run_paths = merged
                        pending.append(source_key)

                image.changes[reference] = f"@rpath/{dependency_plan.destination.name}"

        return tuple(plans.values())

    def _desired_rpath(self, image: ImagePlan) -> str:
        if image.is_executable:
            relative = os.path.relpath(self.frameworks_dir, self.executable_path.parent)
            return _token_path("@executable_path", relative)
        # All native libraries are intentionally flattened into one directory.
        return "@loader_path"

    def _rpaths_to_delete(self, image: ImagePlan, desired_rpath: str) -> tuple[str, ...]:
        unwanted = []
        for value in image.info.rpaths:
            if value == desired_rpath:
                continue
            expanded = expand_run_path(
                value,
                owner_path=image.destination,
                executable_path=self.executable_path,
            )
            if expanded is None or not (
                is_system_path(expanded) or _is_within(expanded, self.frameworks_dir)
            ):
                unwanted.append(value)
        return _unique(unwanted)

    def bundle(self, *, verify: bool = True) -> BundleResult:
        plans = self.discover()
        library_plans = [plan for plan in plans if not plan.is_executable]

        self.frameworks_dir.mkdir(parents=True, exist_ok=True)
        for image in library_plans:
            if image.destination.exists() and image.destination.is_dir():
                raise BundleError(
                    f"Cannot replace directory with native library: {image.destination}"
                )
            if image.destination.exists() and image.source.samefile(image.destination):
                # This makes a second bundle pass safe after the executable has
                # already been changed to load its Frameworks copy.
                continue
            shutil.copy2(image.source, image.destination, follow_symlinks=True)

        # Relink only after every copy succeeds.  A name collision or missing
        # dependency therefore cannot leave the executable half modified.
        for image in plans:
            desired_rpath = self._desired_rpath(image)
            add_rpath = desired_rpath if desired_rpath not in image.info.rpaths else None
            install_id = None
            if not image.is_executable:
                install_id = f"@rpath/{image.destination.name}"
            self.tools.rewrite(
                image.destination,
                changes=tuple(image.changes.items()),
                install_id=install_id,
                delete_rpaths=self._rpaths_to_delete(image, desired_rpath),
                add_rpath=add_rpath,
            )

        verified_images = 0
        if verify:
            verified_images = verify_native_bundle(
                self.executable_path,
                self.frameworks_dir,
                tools=self.tools,
            )
        return BundleResult(
            copied_libraries=tuple(plan.destination for plan in library_plans),
            verified_images=verified_images,
        )


def verify_native_bundle(
    executable_path: Path,
    frameworks_dir: Path,
    *,
    tools: MachOTools | None = None,
) -> int:
    """Fail if the reachable Mach-O graph uses any non-system external path."""

    executable_path = _normal_path(executable_path.expanduser())
    frameworks_dir = _normal_path(frameworks_dir.expanduser())
    if not executable_path.is_file():
        raise BundleError(f"Mach-O executable does not exist: {executable_path}")
    if not frameworks_dir.is_dir():
        raise BundleError(f"Frameworks directory does not exist: {frameworks_dir}")
    macho_tools = tools or MachOTools()

    pending: list[tuple[Path, tuple[RunPath, ...]]] = [(executable_path, ())]
    visited_images: set[Path] = set()
    problems: list[str] = []

    while pending:
        image_path, inherited_run_paths = pending.pop(0)
        image_path = _normal_path(image_path)
        if image_path in visited_images:
            continue
        visited_images.add(image_path)
        info = macho_tools.inspect(image_path)
        own_run_paths = tuple(RunPath(value, image_path) for value in info.rpaths)
        effective_run_paths = tuple(
            dict.fromkeys((*own_run_paths, *inherited_run_paths))
        )

        for value in info.rpaths:
            expanded = expand_run_path(
                value,
                owner_path=image_path,
                executable_path=executable_path,
            )
            if expanded is None:
                problems.append(f"{image_path}: unsupported run path {value!r}")
            elif not (is_system_path(expanded) or _is_within(expanded, frameworks_dir)):
                problems.append(
                    f"{image_path}: run path {value!r} points outside Frameworks "
                    f"({expanded})"
                )

        for reference in info.linked_dependencies:
            if is_system_reference(reference):
                continue
            # A correctly bundled image resolves every @rpath link through its
            # own @loader_path first.  Only use inherited dyld run paths as a
            # fallback.  Processing each image once keeps verification linear
            # even for dense graphs such as a full OpenCV installation.
            own_candidates = dependency_candidates(
                reference,
                loader_path=image_path,
                executable_path=executable_path,
                run_paths=own_run_paths,
            )
            resolved = next((path for path in own_candidates if path.is_file()), None)
            candidates = own_candidates
            if resolved is None and inherited_run_paths:
                candidates = dependency_candidates(
                    reference,
                    loader_path=image_path,
                    executable_path=executable_path,
                    run_paths=effective_run_paths,
                )
                resolved = next((path for path in candidates if path.is_file()), None)
            if resolved is None:
                attempted = ", ".join(os.fspath(path) for path in candidates) or "none"
                problems.append(
                    f"{image_path}: dependency {reference!r} is unresolved; tried {attempted}"
                )
                continue
            if is_system_path(resolved):
                continue
            if not _is_within(resolved, frameworks_dir):
                problems.append(
                    f"{image_path}: dependency {reference!r} resolves outside Frameworks "
                    f"({resolved})"
                )
                continue
            pending.append((resolved, effective_run_paths))

    if problems:
        formatted = "\n".join(f"  {problem}" for problem in problems)
        raise BundleError(
            "Native bundle verification found external or unresolved dependencies:\n"
            f"{formatted}"
        )
    return len(visited_images)


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--executable",
        required=True,
        type=Path,
        help="Mach-O executable already placed in the application bundle",
    )
    parser.add_argument(
        "--frameworks-dir",
        required=True,
        type=Path,
        help="Contents/Frameworks directory which will contain native libraries",
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bundle non-system Mach-O dependencies without changing C++ source files."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    bundle_parser = commands.add_parser("bundle", help="Copy, relink, and verify dependencies")
    _add_common_arguments(bundle_parser)
    bundle_parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip the final dependency scan (intended only for diagnostics)",
    )

    verify_parser = commands.add_parser("verify", help="Check an existing native bundle")
    _add_common_arguments(verify_parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "bundle":
            bundler = NativeDependencyBundler(args.executable, args.frameworks_dir)
            result = bundler.bundle(verify=not args.skip_verify)
            print(
                f"Copied {len(result.copied_libraries)} native libraries into "
                f"{bundler.frameworks_dir}"
            )
            if not args.skip_verify:
                print(f"Verified {result.verified_images} Mach-O images")
        else:
            count = verify_native_bundle(args.executable, args.frameworks_dir)
            print(f"Verified {count} Mach-O images")
    except BundleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
