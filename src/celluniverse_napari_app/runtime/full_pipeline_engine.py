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
ENGINE_PROFILE = 'config/experimental/Cell_illuminate_ReviewedBoundaryRuns_20261119.2117.yaml'


def bundled_engine_root() -> Path:
    """Same resource layout in source, the local app and frozen packaging."""
    bases = [Path(sys._MEIPASS)] if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS') else []
    bases.append(STUDIO_ROOT)
    for base in bases:
        root = base / 'algorithms/FullPipeline/engine'
        if (root / ENGINE_SCRIPT).is_file() and (root / ENGINE_PROFILE).is_file():
            return root.resolve()
    raise FileNotFoundError('Studio complete algorithm resources are missing. Restore algorithms/FullPipeline or reinstall Studio.')


def resolve_engine_root(engine_yaml: str = '') -> Path:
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
        raise FileNotFoundError('Choose a YAML from a complete algorithm installation: ' + str(path))
    return bundled_engine_root()


def runtime_python(root: Path, yaml_path: str) -> str:
    """Follow preset wrappers to the configured interpreter; never use a GUI as Python."""
    import yaml
    root = root.resolve()
    current = yaml_path
    seen = set()
    while current:
        path = (root / current[len('celluniverse://'):]) if current.startswith('celluniverse://') else Path(current)
        path = path.expanduser().resolve()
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
            if getattr(sys, 'frozen', False) and candidate.resolve() == Path(sys.executable).resolve():
                raise ValueError('The full pipeline requires a Python interpreter, not the frozen Studio executable.')
            return str(candidate)
        current = config.get('engine_yaml')
    if getattr(sys, 'frozen', False):
        raise RuntimeError('This pipeline preset must specify a Python interpreter for the frozen app.')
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
