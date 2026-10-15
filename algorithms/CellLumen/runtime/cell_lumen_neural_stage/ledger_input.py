"""Read the exact data path emitted by standalone_candidate_ledger_audit."""
from pathlib import Path
import csv

REQUIRED_COLUMNS = frozenset(('seed_x', 'seed_y', 'seed_z_raw', 'local_noise_sigma',
                              'best_sigma_xy', 'support_voxels', 'local_background'))


def read_ledger_entries(summary_path):
    # The C++ emitter applies replace_extension(".entries.csv") to argv[4].
    # Directory scans can accidentally parse macOS AppleDouble ._ sidecars.
    entries_path = Path(summary_path).with_suffix('.entries.csv')
    with entries_path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns) or not REQUIRED_COLUMNS.issubset(columns):
            raise ValueError('ledger_entries_header_invalid: ' + str(entries_path))
        entries = list(reader)
    return entries_path, entries
