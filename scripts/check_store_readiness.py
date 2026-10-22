#!/usr/bin/env python3
"""Read-only Store preflight, not a certificate of Apple/Microsoft approval.

Never signs a package, enables sandboxing, changes file access, submits an app,
or treats a development signature as distribution approval.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import plistlib
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile


def common_checks(report: dict) -> list[str]:
    failures = []
    if report.get('status') != 'completed':
        failures.append('Complete standalone package report required')
    if not report.get('source_inputs', {}).get('unchanged') or not report.get('frozen_python_source', {}).get('passed'):
        failures.append('Frozen source identity not verified')
    if report.get('native_dependencies', {}).get('errors') or 'native_dependencies' not in report:
        failures.append('Native dependency closure not verified')
    if not report.get('self_test', {}).get('codecs', {}).get('passed'):
        failures.append('Packaged codec decode tests not passed')
    if report.get('gui_self_test', {}).get('status') != 'passed':
        failures.append('Packaged GUI diagnostic not passed')
    reads = report.get('dataset_reads') or {}
    if reads.get('status') != 'passed' or not reads.get('frozen') or not reads.get('cases'):
        failures.append('Explicit real dataset reads in the frozen app required')
    return failures


def macos_checks(bundle: Path) -> list[str]:
    if sys.platform != 'darwin':
        return ['Inspect Mac signatures and sandbox on native macOS']
    failures = []
    metadata = bundle / 'Contents/Info.plist'
    if not metadata.is_file():
        return ['Complete Mac app bundle required']
    signature = subprocess.run(['/usr/bin/codesign', '-dv', '--verbose=4', str(bundle)],
                               text=True, capture_output=True)
    text = signature.stdout + signature.stderr
    if signature.returncode or 'Signature=adhoc' in text or 'TeamIdentifier=not set' in text or 'Authority=' not in text:
        failures.append('Real Mac App Store distribution signature and team identity required')
    for target in (bundle, bundle / 'Contents/MacOS/CellGenesisWorker'):
        result = subprocess.run(['/usr/bin/codesign', '--display', '--entitlements', '-', str(target)],
                                capture_output=True)
        try:
            rights = plistlib.loads(result.stdout)
        except (ValueError, plistlib.InvalidFileException):
            rights = {}
        if not rights.get('com.apple.security.app-sandbox'):
            failures.append(f'App Sandbox entitlement absent: {target.name}')
        if target != bundle and not rights.get('com.apple.security.inherit'):
            failures.append('Worker must inherit the sandbox; test all helper processes too')
    failures.extend([
        'Security scoped access to TIFF folders, external disks and every CSV save root needs real sandbox tests',
        'QtWebEngine, Python, native backend and FFmpeg helper execution needs signed sandbox acceptance',
        'Final Xcode tool based submission validation and clean Mac acceptance are still required',
    ])
    return failures


def msix_checks(package: Path | None) -> list[str]:
    if package is None:
        return ['Build the final MSIX with actual Partner Center identity on Windows']
    try:
        with zipfile.ZipFile(package) as archive:
            tree = ET.fromstring(archive.read('AppxManifest.xml'))
        identity = tree.find('{*}Identity')
        if identity is None or not identity.get('Name') or not identity.get('Publisher'):
            return ['MSIX identity or publisher is missing']
        if any(value in json.dumps(identity.attrib).upper() for value in ('YOUR_', 'PLACEHOLDER', 'RESERVED_IDENTITY')):
            return ['Replace MSIX placeholder identity with the real Partner Center identity']
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, ET.ParseError) as exc:
        return ['Cannot inspect final MSIX: ' + str(exc)]
    return ['Run WACK and installation, update, uninstall, offline and real dataset tests on clean Windows 10/11',
            'Partner Center identity, capability declarations and final Store submission still need validation']


def inspect(platform: str, bundle: Path, report: dict, msix: Path | None = None) -> dict:
    blockers = common_checks(report)
    blockers.extend(macos_checks(bundle) if platform == 'macos' else msix_checks(msix))
    return {'schema': 'studio_store_preflight_v1', 'platform': platform,
            'submission_ready': False, 'automated_blockers': blockers,
            'manual_requirements': [
                'Developer account, actual publisher identity and complete Store listing',
                'Public support and privacy policy, accurate data declarations and required SDK privacy manifests',
                'Distribution rights for Qt, Python libraries, FFmpeg, models, datasets, GT examples and UI assets',
                'Age rating, honest hardware and OS requirements, sample data and reviewer instructions',
                'Review payment rules if digital features are sold; do not invent prices or purchase flows',
            ], 'note': 'A preflight is not Store approval. No account, signature, rights or platform test is fabricated.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform', choices=('macos', 'windows'), required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--package-report', type=Path, required=True)
    parser.add_argument('--msix', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    result = inspect(args.platform, args.bundle, json.loads(args.package_report.read_text()), args.msix)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    return 1  # A human Store review and the pending evidence cannot be skipped.


if __name__ == '__main__':
    raise SystemExit(main())
