#!/usr/bin/env python3
"""Import the complete monitored algorithm without rewriting scientific code.

The manifest records current working bytes, including uncommitted source changes.
Import closure follows Python imports, all provenance-hashed helper packages,
and celluniverse:// resource references. It never follows dataset or GT paths.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import yaml

STUDIO = Path(__file__).resolve().parents[1]
PROFILE = 'config/experimental/Cell_illuminate_TemporalOwnershipReview_20261207.1939.yaml'
ENTRY_POINTS = ('assisted_pipeline.py', 'assisted_pipeline_scene.py',
                'run_cell_universe_pipeline.py', 'hayes_native_brightness_retry.py',
                'acquisition_native_detector.py')
PACKAGES = ('hayes_joint', 'hayes_tracking')
SHARED_READERS = {'run_layout.py': 'assisted_run_layout.py',
                  'tiff_sequence_inputs.py': 'tiff_sequence_inputs.py'}
EXTRA_RESOURCES = ('config/native_pipeline/StudioSchema.csv',
                   'scripts/validation/volume_review_20261118/calibration_policy.json',
                   'runtime/cell_lumen_g2_expanded108_s300r300/native/celluniverse',
                   'runtime/cell_lumen_g2_expanded108_s300r300/native/standalone_candidate_ledger_audit')
# This unused historical search directory appears in the unchanged G2 preset.
# brightness_config() explicitly disables neuralController for this pipeline.
DORMANT_DIRECTORIES = frozenset({'python/ml'})
PURPOSES = {
 'assisted_pipeline.py': 'Frame barriers, human review, acceptance and resumable sessions',
 'assisted_pipeline_scene.py': 'Connect accepted past frames to scene inference',
 'assisted_pipeline_timing.py': 'Collect per frame and per stage runtime measurements',
 'run_cell_universe_pipeline.py': 'Freeze inputs and execute all complete algorithm stages',
 'hayes_native_brightness_retry.py': 'Launch pinned C++ Cell Lumen; audit empty route retries',
 'hayes_hierarchy_runtime.py': 'Detection, candidate generation, perturbation and assignment',
 'hayes_scene_review_runtime.py': 'Compare competing scenes using six image models and history',
 'hayes_temporal_runtime.py': 'Review events across neighboring frames',
 'hayes_joint_runtime.py': 'Refine linked bodies jointly',
 'hayes_texture_runtime.py': 'Check image texture and refine centers',
 'hayes_family_pose_runtime.py': 'Refine related bodies and family geometry',
 'hayes_transient_runtime.py': 'Review transient branches and artifact candidates',
 'hayes_supported_center_runtime.py': 'Recover supported continuing objects',
 'hayes_ownership_runtime.py': 'Resolve body ownership across identities',
 'hayes_evidence_runtime.py': 'Consolidate image evidence and final connections',
 'final_volume_review.py': 'Audit unusual final volumes without reading GT',
 'full_pipeline_quality.py': 'Prevent incomplete computation from being delivered',
 'full_pipeline_review.py': 'Separate initialization, posthoc GT evaluation and inference',
 'tiff_sequence_inputs.py': 'Select sequence originals and record excluded crop variants',
 'prepare_reviewed_boundary.py': 'Create initial identities from an explicitly reviewed frame',
 'hayes_reviewed_boundary_runtime.py': 'Preserve accepted prefix and remap predicted identities',
 'export_hayes_studio_review.py': 'Export geometry, lineage and warnings to Studio CSV',
 'export_reviewed_extension.py': 'Append predictions while preserving the accepted CSV prefix',
}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def git(cpp, *args):
    result = subprocess.run(['git', '-C', str(cpp), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ''

def purpose(relative, path):
    if path.name in PURPOSES:
        return PURPOSES[path.name]
    if path.suffix == '.py':
        doc = ast.get_docstring(ast.parse(path.read_text(encoding='utf-8')))
        if doc:
            return doc.splitlines()[0].strip()
        return path.stem.replace('_', ' ').capitalize()
    if relative.startswith('config/'):
        return 'Unchanged scientific configuration or CSV schema'
    if relative.endswith('calibration_policy.json'):
        return 'Volume review thresholds and calibration provenance; GT files are not loaded'
    return 'Pinned resource referenced by the unchanged scientific configuration'

def python_dependencies(scripts, relative):
    tree = ast.parse((scripts / relative).read_text(encoding='utf-8'))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.replace('.', '/') for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = Path(relative).parent
                for _ in range(node.level - 1):
                    base = base.parent
                stem = base / (node.module or '').replace('.', '/')
            else:
                stem = Path((node.module or '').replace('.', '/'))
            names.add(stem.as_posix())
            names.update((stem / alias.name).as_posix() for alias in node.names)
    for name in sorted(names):
        for candidate in (name + '.py', name + '/__init__.py'):
            if (scripts / candidate).is_file():
                yield candidate
        # Include package initializers even for `from package.module import X`.
        for parent in Path(name).parents:
            candidate = (parent / '__init__.py').as_posix()
            if (scripts / candidate).is_file():
                yield candidate

def uri_values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from uri_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from uri_values(item)
    elif isinstance(value, str) and value.startswith('celluniverse://'):
        yield value[len('celluniverse://'):]

def collect(cpp):
    scripts = cpp / 'scripts'
    modules = set()
    queue = list(ENTRY_POINTS)
    for package in PACKAGES:
        queue.extend(p.relative_to(scripts).as_posix() for p in (scripts / package).glob('*.py')
                     if not p.name.startswith('._'))
    while queue:
        relative = queue.pop()
        if relative in modules:
            continue
        modules.add(relative)
        queue.extend(python_dependencies(scripts, relative))
    files = {'scripts/' + name for name in modules}
    queue = [PROFILE, 'config/experimental/Cell_illuminate_ReviewedBoundaryRuns_20261119.2117.yaml', *EXTRA_RESOURCES]
    dormant = []
    while queue:
        relative = queue.pop()
        if relative in files:
            continue
        path = cpp / relative
        if relative in DORMANT_DIRECTORIES:
            dormant.append(relative)
            continue
        if not path.is_file() or not path.resolve().is_relative_to(cpp.resolve()):
            raise ValueError('Missing or unsafe referenced resource: ' + relative)
        files.add(relative)
        if path.suffix in ('.yaml', '.json'):
            queue.extend(uri_values(yaml.safe_load(path.read_text(encoding='utf-8'))))
    return sorted(files), sorted(set(dormant))

def validate(engine):
    # Check executable bindings separately from dormant historical comparison
    # presets. Historical presets retain their original bytes and old pins.
    sys.path.insert(0, str(engine / 'scripts'))
    from hayes_hierarchy_runtime import load_config
    from run_cell_universe_pipeline import resolve, sha
    config = yaml.safe_load((engine / PROFILE).read_text())
    load_config(resolve(config['baseline_profile'], engine), engine)
    # Read the original chain without generating or changing any profile.
    final = resolve(config['final_profile'], engine)
    seen = set()
    while True:
        if final in seen:
            raise ValueError('Cyclic scientific profile chain')
        seen.add(final)
        doc = yaml.safe_load(final.read_text())
        if doc.get('schema') == 'cell_lumen_joint_body_v1':
            break
        if isinstance(doc.get('upstream'), dict):
            uri, expected = doc['upstream']['path'], doc['upstream']['sha256']
        else:
            pairs = [(key, key + '_sha256') for key in ('family_profile', 'texture_profile') if key in doc]
            if len(pairs) != 1:
                raise ValueError('Unknown scientific profile linkage: ' + str(final))
            key, hash_key = pairs[0]
            uri, expected = doc[key], doc[hash_key]
        final = resolve(uri, engine)
        if sha(final) != expected:
            raise ValueError('Scientific profile hash mismatch: ' + str(final))
    return {'active_baseline_pins': 'passed', 'upstream_yaml_pins': 'passed', 'profile_count': len(seen)}

def verify_inventory(engine, records):
    actual = {p.relative_to(engine).as_posix() for p in engine.rglob('*') if p.is_file()
              and '__pycache__' not in p.parts and not p.name.startswith('._')}
    expected = set(records)
    if actual != expected:
        raise ValueError('Preserve and review missing or extra Studio engine files before refresh: '
                         + str(sorted(actual ^ expected)))
    for relative, record in records.items():
        if digest(engine / relative) != record['sha256']:
            raise ValueError('Preserve edited Studio algorithm before refreshing: ' + relative)


def validate_refresh(engine, records, incoming):
    verify_inventory(engine, records)
    removed = set(records) - set(incoming)
    if removed:
        raise ValueError('Dependency removals require manual review; no files were changed: '
                         + str(sorted(removed)))


def validate_source(root):
    # A fresh process avoids mixing imported old and new scientific modules
    # during refresh. All source configuration validation happens before writes.
    result = subprocess.run([sys.executable, '-B', str(Path(__file__).absolute()),
                             '--validate-root', str(root)],
                            capture_output=True, text=True)
    if result.returncode:
        raise ValueError('Source validation failed before import; package kept: '
                         + (result.stderr or result.stdout).strip())
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpp-root', type=Path, default=STUDIO.parent / 'C++')
    parser.add_argument('--destination', type=Path, default=STUDIO / 'algorithms/FullPipeline')
    parser.add_argument('--check', action='store_true', help='Verify imported bytes without refreshing them')
    parser.add_argument('--validate-root', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.validate_root is not None:
        print(json.dumps(validate(args.validate_root.absolute())))
        return
    cpp = args.cpp_root.absolute(); destination = args.destination.absolute(); engine = destination / 'engine'
    manifest_path = destination / 'SOURCE_IMPORT.json'
    if args.check:
        manifest = json.loads(manifest_path.read_text())
        verify_inventory(engine, manifest['files'])
        for reader, script in SHARED_READERS.items():
            if digest(STUDIO / 'src/celluniverse_napari_app/runtime' / reader) != digest(engine / 'scripts' / script):
                raise ValueError('Studio and the algorithm use different versions of ' + script)
        checks = validate(engine)
        print(json.dumps(dict(status='passed', files=len(manifest['files']), checks=checks)))
        return
    files, dormant = collect(cpp)
    # Never erase an unlisted file. A refresh refuses locally edited imported
    # source, allowing maintainers to preserve and review edits explicitly.
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        validate_refresh(engine, old['files'], files)
    elif engine.exists() and any(engine.iterdir()):
        raise ValueError('Existing engine has no import manifest; preserve it before importing')
    # Read and validate the complete incoming closure before changing any file.
    # Holding these small sources in memory avoids half-old, half-new copies if
    # a developer edits upstream while the import is writing its destination.
    contents = {relative: (cpp / relative).read_bytes() for relative in files}
    checks = validate_source(cpp)
    for relative, data in contents.items():
        if digest(cpp / relative) != hashlib.sha256(data).hexdigest():
            raise ValueError('Source changed during preflight; package kept: ' + relative)
    records = {}
    for relative in files:
        source = cpp / relative; target = engine / relative
        data = contents[relative]
        before = hashlib.sha256(data).hexdigest()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(source.stat().st_mode & 0o777)
        if digest(target) != before:
            raise ValueError('Written source differs from verified import: ' + relative)
        records[relative] = dict(sha256=before, bytes=target.stat().st_size,
                                 source_path=relative, purpose=purpose(relative, source))
    if destination == STUDIO / 'algorithms/FullPipeline':
        for reader, script in SHARED_READERS.items():
            (STUDIO / 'src/celluniverse_napari_app/runtime' / reader).write_bytes(contents['scripts/' + script])
    verify_inventory(engine, records)
    native = 'runtime/cell_lumen_g2_expanded108_s300r300/native/celluniverse'
    manifest = dict(schema='studio_full_pipeline_source_import_v1',
        source_repository='CellUniverse', source_commit=git(cpp, 'rev-parse', 'HEAD'),
        source_worktree_changes=git(cpp, 'status', '--porcelain', '--', 'scripts',
                                   'config/experimental', 'config/native_pipeline',
                                   'config/Algorithm_Yaml', 'config/Yaml_Cell_Illuminate'),
        source_root_at_import=str(cpp), scientific_default_profile=PROFILE, files=records,
        checks=checks, dormant_unresolved_directories=dormant,
        native=dict(binary_sha256=records[native]['sha256'], architecture='Apple Silicon macOS',
                    existing_studio_binary_identical=digest(STUDIO/'algorithms/CellLumen'/native)==records[native]['sha256'],
                    source_tree='../CellLumen', source_import='../CellLumen/SOURCE_IMPORT.json',
                    rebuild_equivalence_verified=False,
                    note='Existing CellLumen source and build entry are retained. Platform adapted source is not asserted to reproduce the historical binary bit for bit.'),
        portability=dict(python_packages=['numpy','scipy','scikit-image','tifffile','PyYAML'],
                         native_libraries='Historical macOS executable uses Homebrew OpenCV libraries. Standalone packaging must collect and validate these dependencies.',
                         storage='Monitor sessions use the selected run folder. Research CLI experiments use T9.',
                         no_gt_or_tiff_data_copied=True),
        policy='Scientific implementation and profile bytes are unchanged. Imported working tree changes are explicitly recorded; this is not a new GT accuracy certification.')
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    lines=['# Algorithm source file map','',
           'The imported files retain their historical names and bytes so YAML hashes and scientific behavior remain unchanged.',
           'Use the public Studio adapter for application integration. Edit upstream or review a Studio engine change explicitly before refreshing this import.', '',
           '| File | Responsibility |','| --- | --- |']
    for relative, record in records.items():
        lines.append('| [`'+relative+'`](engine/'+relative+') | '+record['purpose'].replace('|','/')+' |')
    (destination/'FILE_MAP.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status='imported', files=len(records), bytes=sum(x['bytes'] for x in records.values()),checks=checks)))

if __name__ == '__main__':
    main()
