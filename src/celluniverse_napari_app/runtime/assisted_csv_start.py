"""Resolve a continuation CSV using known acquisitions, without loading pixels."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
from types import SimpleNamespace

from ..tracking.lineage_selection import inspect_csv_selection, resolve_tiffs, assert_selection_unchanged
from ..editor.csv_open import recent_csv_entries, _manual_tiff_match as explicit_tiff_match
from .run_layout import LEGACY_SETUP, SETUP_NAME
from .dataset_settings import SettingsSnapshot
from .assisted_run_controller import default_output_root, discover_engine_root, session_path


def marked_review_end(source):
    """Read Studio's saved review boundary, including older f1~N filenames."""
    name = Path(source).stem
    matches = re.findall(r'(\d+)\s*✅', name)
    if len(matches) == 1:
        return int(matches[0])
    if len(matches) > 1:
        raise ValueError('Start CSV has multiple reviewed frame markers. Choose a CSV with one reviewed endpoint.')
    if '⚠' in name:
        raise ValueError('This CSV marks frames for review without a trusted endpoint. Save the reviewed range before starting.')
    return None


def continuation_start(selection):
    end = marked_review_end(selection.paths[0])
    if end is None:
        end = selection.frames[-1]
    if end not in selection.frames:
        raise ValueError(f'The filename marks frame {end} as reviewed, but the CSV has no records for that frame.')
    gaps = [frame for frame in selection.gaps if frame <= end]
    if gaps:
        raise ValueError('Start CSV has missing frames: ' + ', '.join(map(str, gaps)))
    return end


def _previous_folder(source, settings, history):
    # Only explicit associations to this exact CSV count, never another Pos0 run.
    for entry in recent_csv_entries(settings):
        if entry['path'] == str(source) and entry['tiff_source']:
            return Path(entry['tiff_source'])
    entries = sorted((p for name in (LEGACY_SETUP, SETUP_NAME) for p in Path(history).glob('*/' + name)),
                     key=lambda p: p.stat().st_mtime, reverse=True)[:100]
    for path in entries:
        try:
            config = json.loads(path.read_text(encoding='utf-8'))
            if config.get('reviewed_csv') and Path(config['reviewed_csv']).resolve() == source:
                if config.get('input_dir'):
                    return Path(config['input_dir'])
        except (OSError, ValueError, TypeError):
            continue
    return None


def _check_stack(path):
    """Check TIFF geometry and stored pixel ranges without decoding the volume."""
    import tifffile

    size = path.stat().st_size
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        if len(series.shape) != 3 or min(series.shape) < 2:
            raise ValueError(f'expected a 3D TIFF stack, found shape {series.shape}')
        if series.dataoffset is not None:
            if series.dataoffset + series.nbytes > size:
                raise ValueError('the pixel stack extends past the end of the file')
            return
        for page in series.pages:
            if page is None or any(offset + length > size for offset, length
                                   in zip(page.dataoffsets, page.databytecounts)):
                raise ValueError('a TIFF page is missing or extends past the end of the file')


def _continuous_stack_end(frames, start, end):
    from tifffile import TiffFileError

    for frame in range(start, end + 1):
        path = frames[frame]
        try:
            _check_stack(path)
        except (TiffFileError, ValueError, IndexError, EOFError) as exc:
            problem = f'Frame {frame} ({path.name}): {exc}.'
            if frame <= start + 1:
                raise ValueError(f'{problem} Restore this TIFF to continue the CSV.') from exc
            notice = (f'{problem} This run ends at frame {frame - 1}. '
                      f'Restore frame {frame} before continuing beyond it.')
            return frame - 1, notice
    return end, None


def _sequence_frames(directory, engine_yaml):
    engine = discover_engine_root(engine_yaml)
    if not engine_yaml or not Path(engine_yaml).is_file():
        raise ValueError('The full algorithm preset is unavailable: ' + str(engine_yaml))
    # Use exactly the engine's crop exclusion and duplicate-frame rules.
    spec = importlib.util.spec_from_file_location('_studio_tiff_sequence_inputs', engine / 'scripts/tiff_sequence_inputs.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    frames, _ = module.select_frames(directory)
    return frames


def resolve_monitor_dataset(source, engine_yaml):
    """Prepare the Run form from a TIFF or acquisition folder without reading pixels."""
    from ..datasets.dataset_ground_truth import direct_tiff_files, discover_local_datasets
    from ..editor.frame_information import frame_dataset_name

    path = Path(source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"The selected TIFF or folder is unavailable: {path}")
    directory = path if path.is_dir() else path.parent
    if not direct_tiff_files(directory):
        sequences = discover_local_datasets(directory)
        if len(sequences) != 1:
            raise ValueError("This folder contains several TIFF sequences. Drop the folder for one acquisition.")
        directory = sequences[0].tiff_directory
    frames = _sequence_frames(directory, engine_yaml)
    if not frames:
        raise ValueError("No numbered TIFF frames were found in this folder.")
    if path.is_file() and path not in frames.values():
        raise ValueError("Choose an original acquisition TIFF, or drop its folder.")
    start = min(frames)
    end = max(frames)
    if start < 1:
        raise ValueError(f"The main algorithm expects frame numbers starting at 1 or later. "
                         f"This sequence starts at {frames[start].name}. Number a copy of the sequence "
                         "from 1 to include every TIFF.")
    if len(frames) != end - start + 1:
        raise ValueError("The selected acquisition has missing numbered TIFF frames.")
    dataset = frame_dataset_name(None, frames[start])
    if path.is_dir() and path != directory and dataset == directory.name:
        dataset = path.name
    return dict(dataset=dataset, input_dir=str(directory), start=start, end=end,
                reviewed_csv='', engine_yaml=engine_yaml)


def resolve_continuation(source, settings, engine_yaml, *, mode='automatic', folder=None, history=None, output_parent=None,
                         selection=None, progress=None):
    """Return selection, candidate matches and config (None when choice is needed).

    Use the checked prefix in a Studio filename. Unmarked legacy CSVs use
    their last saved frame. The run is prepared only after the user clicks Run.
    """
    if selection is None:
        selection = inspect_csv_selection([source], for_generation=False)
    elif selection.paths != (Path(source).expanduser().resolve(),):
        raise ValueError('The selected CSV changed. Drop it again.')
    start = continuation_start(selection)
    if selection.frames[0] < 1:
        raise ValueError('Continuation requires frame numbers starting at 1 or later.')
    history = Path(history or default_output_root())
    if progress:
        progress(f'Matching TIFFs for {len(selection.frames)} saved frames…')
    if folder:
        matches = (explicit_tiff_match(selection, Path(folder)),)
    elif selection.tiff_folder is not None:
        matches = resolve_tiffs(selection, settings)
    else:
        known = []
        previous = _previous_folder(selection.paths[0], settings, history)
        if previous is not None:
            if not previous.exists():
                raise ValueError('The TIFF source previously chosen for this CSV is unavailable. Reconnect its drive: ' + str(previous))
            match = explicit_tiff_match(selection, previous)
            known.append(SimpleNamespace(volume_paths=match.volume_paths, volume_source_path=match.source_path,
                                         _gallery_csv_sources=selection.paths))
        # An exact previous choice outranks every gallery match. Competing
        # image paths embedded in the CSV still need the normal disambiguation.
        if known and all(not path.is_file() or path.parent.resolve() == match.source_path
                         for path in selection.image_paths):
            matches = (match,)
        else:
            matches = resolve_tiffs(selection, settings, known_editors=known)
    if len(matches) != 1:
        return selection, matches, None
    match = matches[0]
    if progress:
        progress('Checking the TIFF sequence and saved starting frame…')
    frames = _sequence_frames(match.source_path, engine_yaml)
    end = max(frames, default=0)
    if end <= start:
        raise ValueError(f'This CSV already reaches frame {start}; there are no later TIFF frames to compute.')
    missing = set(range(selection.frames[0], end + 1)) - frames.keys()
    if missing:
        raise ValueError('TIFF frames are missing: ' + ', '.join(map(str, sorted(missing))))
    end, input_notice = _continuous_stack_end(frames, start, end)
    dataset = selection.dataset_name
    output = session_path(output_parent or history, dataset)
    assert_selection_unchanged(selection)
    config = dict(mode=mode, dataset=dataset, input_dir=str(match.source_path),
                  engine_yaml=engine_yaml, output_root=str(output), start=start, end=end,
                  reviewed_csv=str(selection.paths[0]), reviewed_csv_sha256=selection.source_hashes[selection.paths[0]])
    if selection.review_source_csv:
        config["review_source_csv"] = selection.review_source_csv
    if input_notice:
        config['input_notice'] = input_notice
    return selection, matches, config
