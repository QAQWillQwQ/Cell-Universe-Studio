"""Locate Studio's complete algorithm and its real Python interpreter.

The Qt controller owns presentation; algorithms/FullPipeline owns inference.
An explicitly selected external YAML remains supported for research. Default
sessions never search another repository or silently substitute a detector.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

from .._locations import STUDIO_ROOT

ENGINE_SCRIPT = 'scripts/assisted_pipeline.py'
ENGINE_PROFILE = 'config/experimental/Cell_illuminate_TemporalOwnershipReview_20261207.1939.yaml'


def _workflow_document(path: Path) -> dict:
    import yaml
    if path.suffix.lower() not in {'.yaml', '.yml', '.json'} or not path.is_file():
        raise ValueError(f'Algorithm YAML is unavailable: {path}')
    try:
        document = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    except (UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f'Cannot read Algorithm YAML {path.name}: {exc}') from exc
    if not isinstance(document, dict):
        raise ValueError(f'Algorithm YAML must contain a configuration mapping: {path.name}')
    return document


def _workflow_resource(value, root: Path, key: str) -> Path:
    prefix = 'celluniverse://'
    if not isinstance(value, str) or not value.startswith(prefix):
        raise ValueError(f'Algorithm YAML requires a celluniverse:// resource for {key}.')
    relative = Path(value[len(prefix):])
    target = (root / relative).resolve()
    if relative.is_absolute() or '..' in relative.parts or not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f'Unavailable algorithm resource for {key}: {value}')
    return target


def validate_detached_workflow(path: Path, root: Path) -> None:
    """A copied full workflow selects resources within an installed engine."""
    document = _workflow_document(path)
    if (document.get('schema') != 'cell_universe_full_pipeline_v1'
            or document.get('session_inputs_required') is not True):
        raise ValueError('Choose a portable full workflow or a YAML from its algorithm installation.')
    for key in ('runner', 'baseline_runner', 'baseline_profile', 'final_profile'):
        _workflow_resource(document.get(key), root, key)


def validate_run_workflow(root: Path, selected: str) -> None:
    """Check editable workflow bindings before creating the run or choosing its worker."""
    root = root.resolve()
    path = (_workflow_resource(selected, root, 'engine_yaml') if selected.startswith('celluniverse://')
            else Path(selected).expanduser().resolve())
    seen = set()
    while path not in seen:
        seen.add(path)
        document = _workflow_document(path)
        schema = document.get('schema')
        if schema == 'cell_universe_full_pipeline_v1':
            for key in ('runner', 'baseline_runner', 'baseline_profile', 'final_profile'):
                resource = _workflow_resource(document.get(key), root, key)
                if key == 'runner' and resource.name != 'run_cell_universe_pipeline.py':
                    raise ValueError(f'Algorithm YAML selects an incompatible pipeline runner: {resource}')
            for key in ('execution', 'export'):
                if not isinstance(document.get(key), dict):
                    raise ValueError(f'Algorithm YAML {path.name} needs a {key} settings section.')
            return
        if schema != 'cell_universe_assisted_v1':
            raise ValueError(f'{path.name} is not a full Algorithm Monitor workflow. '
                             'Select a full pipeline or an assisted workflow YAML.')
        value = document.get('engine_yaml')
        if isinstance(value, str) and Path(value).is_absolute():
            path = Path(value).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f'The assisted workflow refers outside the algorithm installation: {path}')
        else:
            path = _workflow_resource(value, root, 'engine_yaml')
    raise ValueError(f'Cyclic Algorithm YAML reference: {path}')


def bundled_engine_root() -> Path:
    """Same resource layout in source, the local app and frozen packaging."""
    bases = [Path(sys._MEIPASS)] if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS') else [STUDIO_ROOT]
    for base in bases:
        root = base / 'algorithms/FullPipeline/engine'
        if (root / ENGINE_SCRIPT).is_file() and (root / ENGINE_PROFILE).is_file():
            return root.resolve()
    raise FileNotFoundError('Studio complete algorithm resources are missing. Restore algorithms/FullPipeline or reinstall Studio.')


def resolve_engine_root(engine_yaml: str = '') -> Path:
    if getattr(sys, 'frozen', False):
        root = bundled_engine_root()
        if engine_yaml and not engine_yaml.startswith('celluniverse://'):
            selected = Path(engine_yaml).expanduser()
            if selected.suffix.lower() not in {'.yaml', '.yml', '.json'} or not selected.is_file():
                raise ValueError('Select an existing algorithm YAML or JSON configuration.')
        return root
    explicit = os.environ.get('CELL_GENESIS_PIPELINE_ROOT', '').strip()
    if explicit:
        root = Path(explicit).expanduser().absolute()
        if not (root / ENGINE_SCRIPT).is_file():
            raise FileNotFoundError('Configured algorithm engine is unavailable: ' + str(root))
        return root.resolve()
    if engine_yaml and not engine_yaml.startswith('celluniverse://'):
        path = Path(engine_yaml).expanduser().absolute()
        for root in path.parents:
            if (root / ENGINE_SCRIPT).is_file() and (root / 'scripts/run_cell_universe_pipeline.py').is_file():
                return root.resolve()
        root = bundled_engine_root()
        validate_detached_workflow(path, root)
        return root
    return bundled_engine_root()


def runtime_python(root: Path, yaml_path: str) -> str:
    """Follow preset wrappers to the configured interpreter; never use a GUI as Python."""
    import yaml
    root = root.resolve()
    if getattr(sys, 'frozen', False):
        if not hasattr(sys, '_MEIPASS') or root != bundled_engine_root():
            raise ValueError('The standalone worker requires its bundled pipeline.')
        worker = Path(sys.executable).with_name('CellGenesisWorker' + ('.exe' if os.name == 'nt' else ''))
        if not worker.is_file() or not os.access(worker, os.X_OK):
            raise FileNotFoundError('The bundled algorithm worker is unavailable: ' + str(worker))
        return str(worker)
    current = yaml_path
    seen = set()
    while current:
        path = (root / current[len('celluniverse://'):]) if current.startswith('celluniverse://') else Path(current)
        path = path.expanduser().resolve()
        if not path.is_relative_to(root) and not seen and not current.startswith('celluniverse://'):
            validate_detached_workflow(path, root)
            return sys.executable
        if not path.is_relative_to(root) or path in seen:
            raise ValueError('Invalid or cyclic algorithm configuration: ' + str(path))
        seen.add(path)
        config = yaml.safe_load(path.read_text(encoding='utf-8'))
        if not isinstance(config, dict):
            raise ValueError('Algorithm YAML must contain a mapping')
        candidate = config.get('python')
        if candidate:
            candidate = Path(candidate).expanduser().absolute()
            if not candidate.is_file():
                raise FileNotFoundError('The algorithm Python runtime is unavailable: ' + str(candidate))
            return str(candidate)
        current = config.get('engine_yaml')
    return sys.executable


def studio_source_root() -> Path:
    """On-disk Studio reader source for the separate algorithm interpreter.

    Frozen PYZ modules cannot be imported by that interpreter. Packaging also
    ships the exact Python sources needed by CSV geometry and lineage checks.
    """
    if getattr(sys, 'frozen', False):
        frozen = getattr(sys, '_MEIPASS', None)
        if frozen is None:
            raise FileNotFoundError('Frozen Studio resource directory is unavailable')
        root = Path(frozen) / 'pipeline_studio_source'
    else:
        root = STUDIO_ROOT / 'src'
    if not (root / 'celluniverse_napari_app/tracking/auto_lineage_io.py').is_file():
        raise FileNotFoundError('Studio CSV validation source is missing: ' + str(root))
    return root.resolve()
