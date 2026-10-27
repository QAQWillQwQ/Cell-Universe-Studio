#!/usr/bin/env python3
"""Publish matching source to the fixed Dock path, then keep one app bundle."""
from pathlib import Path
import sys
import uuid
import zipfile
import shutil
import copy
import plistlib
import subprocess
import fcntl
import json
from datetime import datetime, timezone

import install_verified_macos_app as installer

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'Dist' / 'Cell Universe Studio.app'
SOURCE_SUFFIXES = {'.py', '.pyx', '.c', '.cpp', '.h', '.m', '.mm', '.sh', '.zsh',
                   '.yaml', '.yml', '.json', '.toml', '.txt', '.md', '.qml'}


def source_matches(bundle, root=ROOT):
    local = root / 'src' / 'celluniverse_napari_app'
    packaged = bundle / 'Contents/Resources/app/src/celluniverse_napari_app'
    def records(folder):
        return {str(p.relative_to(folder)): installer.digest(p)
                for p in folder.rglob('*.py') if p.is_file()}
    expected = records(local)
    return bool(expected) and records(packaged) == expected


def select_build(root=ROOT):
    builds = list((root / 'output/builds').glob('*.app'))
    for bundle in sorted(builds, key=lambda p: p.stat().st_mtime, reverse=True):
        if source_matches(bundle, root):
            installer.verify_signature(bundle)
            return bundle.resolve()
    if builds:
        raise RuntimeError('The prepared app is older than current source changes. Studio being closed is not the issue. Finish the current code changes and build a new verified app before installing.')
    raise RuntimeError('No prepared app was found in output/builds. The currently installed app was kept. Prepare a verified build before installing.')


def cleanup_candidates(root, target):
    result = []
    for folder in (root / 'Dist', root / 'output/builds', root / 'output/install-backups'):
        for bundle in folder.glob('*.app'):
            if bundle.resolve() == target.resolve() or bundle.is_symlink():
                continue
            # Only Studio bundles, not other applications or embedded helpers.
            import plistlib
            try:
                metadata = plistlib.loads((bundle / 'Contents/Info.plist').read_bytes())
            except (OSError, ValueError):
                continue
            if metadata.get('CFBundleIdentifier') == installer.APP_ID:
                result.append(bundle)
    # An interrupted rmtree can remove Info.plist before the remaining files.
    # Recognize such residue only when every remaining file is already kept
    # in a complete Studio backup, including its original relative path.
    backups = [p for p in result if p.parent == root / 'output/install-backups']
    backup_records = [installer.bundle_files(p) for p in backups]
    for partial in (root / 'Dist').glob('.Studio-install-*.app'):
        if partial in result or partial.is_symlink() or not partial.is_dir():
            continue
        records = installer.bundle_files(partial)
        if any(all(saved.get(k) == v for k, v in records.items()) for saved in backup_records):
            result.append(partial)
    return result


def dock_tiles(tiles, target):
    result = []
    found = False
    for tile in copy.deepcopy(tiles):
        data = tile.get('tile-data', {})
        if data.get('bundle-identifier') == installer.APP_ID:
            if found:
                continue
            found = True
            # Atomic app replacement changes inode. Drop the old bookmark so
            # Dock cannot follow it to the retired bundle instead of Dist.
            data.pop('book', None)
            data.pop('file-mod-date', None)
            data.pop('parent-mod-date', None)
            data['file-data'] = {'_CFURLString': target.as_uri() + '/', '_CFURLStringType': 15}
            data['file-label'] = 'Cell Universe Studio'
        result.append(tile)
    if not found:
        result.append({'tile-type': 'file-tile', 'tile-data': {
            'bundle-identifier': installer.APP_ID, 'file-label': 'Cell Universe Studio',
            'file-data': {'_CFURLString': target.as_uri() + '/', '_CFURLStringType': 15}}})
    return result


def refresh_dock(target, backup):
    exported = subprocess.run(['/usr/bin/defaults', 'export', 'com.apple.dock', '-'],
                              check=True, capture_output=True).stdout
    backup.write_bytes(exported)
    preferences = plistlib.loads(exported)
    preferences['persistent-apps'] = dock_tiles(preferences.get('persistent-apps', []), target)
    subprocess.run(['/usr/bin/defaults', 'import', 'com.apple.dock', '-'],
                   input=plistlib.dumps(preferences), check=True, capture_output=True)
    reread = subprocess.run(['/usr/bin/defaults', 'export', 'com.apple.dock', '-'],
                            check=True, capture_output=True).stdout
    entries = plistlib.loads(reread).get('persistent-apps', [])
    matches = [t['tile-data'] for t in entries if t.get('tile-data', {}).get('bundle-identifier') == installer.APP_ID]
    if len(matches) != 1 or matches[0].get('file-data', {}).get('_CFURLString') != target.as_uri() + '/':
        raise RuntimeError('Dock verification failed. Old app copies are kept; Dock backup is available.')
    subprocess.run(['/usr/bin/killall', 'Dock'], check=False, capture_output=True)


def preserve_sources(bundles, target, archive):
    """Keep unique historical source, never a second executable app bundle."""
    target_records = {str(p.relative_to(target)): installer.digest(p)
                      for p in target.rglob('*') if p.is_file() and p.suffix.lower() in SOURCE_SUFFIXES}
    written = 0
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as output:
        for index, bundle in enumerate(bundles):
            for path in bundle.rglob('*'):
                if not path.is_file() or path.is_symlink() or path.suffix.lower() not in SOURCE_SUFFIXES:
                    continue
                relative = str(path.relative_to(bundle))
                if installer.digest(path) == target_records.get(relative):
                    continue
                output.write(path, f'{index}_{bundle.stem}/{relative}')
                written += 1
    with zipfile.ZipFile(archive) as saved:
        if saved.testzip() is not None or len(saved.namelist()) != written:
            raise RuntimeError('Historical source archive failed verification; old apps are kept.')


def finish_publication(root, target, stamp):
    """Resume publication after a successful exchange, including interrupted cleanup."""
    installer.require_closed()
    installer.verify_signature(target)
    evidence_dir = root / 'output/install-records'
    evidence_dir.mkdir(parents=True, exist_ok=True)
    refresh_dock(target, evidence_dir / f'{stamp}-dock-before.plist')
    candidates = cleanup_candidates(root, target)
    archive = evidence_dir / f'{stamp}-historical-source.zip'
    preserve_sources(candidates, target, archive)
    for bundle in candidates:
        shutil.rmtree(bundle)
    result = {'status': 'publication_complete', 'target': str(target),
              'removed_app_copies': [str(p) for p in candidates],
              'historical_source': str(archive)}
    with (evidence_dir / f'{stamp}-publication.json').open('x') as handle:
        json.dump(result, handle, indent=2)
    print('Removed old Studio app copies:', len(candidates))
    print('Unique historical source kept at:', archive)
    return result


def publish(root=ROOT):
    target = root / 'Dist' / 'Cell Universe Studio.app'
    if (target / 'Contents/MacOS/CellGenesisWorker').is_file():
        raise RuntimeError(
            'Dist contains the self contained Studio app. This legacy launcher publisher '
            'cannot replace it with a build needing external Python. Prepare a standalone '
            'candidate with scripts/package_studio.py and verify it before replacing Dist.'
        )
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    # Repeated clicks after successful installation should not require the
    # staging copy that cleanup intentionally removed.
    if target.is_dir() and source_matches(target, root):
        with (target.parent / '.cell_genesis_install.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            installer.verify_signature(target)
            if cleanup_candidates(root, target):
                print('Latest Studio is installed. Finishing remaining backup cleanup...')
                return finish_publication(root, target, stamp)
            print('Already up to date. Installed Studio matches current source:', target)
            return {'status': 'already_current', 'target': str(target)}
    source = select_build(root)
    evidence_dir = root / 'output/install-records'
    manifest = evidence_dir / f'{stamp}-manifest.json'
    receipt = evidence_dir / f'{stamp}-receipt.json'
    installer.freeze(source, manifest)
    result = installer.install(source, target, manifest, installer.digest(manifest),
                               root / 'output/install-backups', receipt)
    # No cleanup until installation and a second full signature check succeed.
    with (target.parent / '.cell_genesis_install.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finish_publication(root, target, stamp)
    print('Installed latest source at:', target)
    print('Dock can keep its existing Dist shortcut. No Studio process was stopped.')
    return result


if __name__ == '__main__':
    try:
        publish()
    except Exception as error:
        print('Update stopped safely:', error, file=sys.stderr)
        sys.exit(1)
