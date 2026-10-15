"""Publish a schema 2 response only after its CSV is safely written."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from cell_lumen_neural_stage.shape_fit import SHAPE_FIELDS


def atomic_write(path, content):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def publish(out, selected, rejected, fitted, audit, baseline_count,
            checkpoint_sha256, internal_z_scale, physical_z_scale):
    import io
    out = Path(out)
    if not (len(selected) == len(fitted) == len(audit)) or not selected:
        raise ValueError('Output and provenance counts differ')
    rows = []
    for group, shape, log in zip(selected, fitted, audit):
        if any(group[k] != shape[k] for k in ('name', 'x', 'y', 'z')):
            raise ValueError('Fitted output differs from selected instance')
        values = {k: float(shape[k]) for k in SHAPE_FIELDS}
        if not all(math.isfinite(v) for v in values.values()) or any(values[k] <= 0 for k in SHAPE_FIELDS[:3]):
            raise ValueError('Invalid fitted geometry')
        rows.append(dict(group, **values, shape_fitted=log['status'] == 'fitted'))
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(fitted[0]))
    writer.writeheader()
    writer.writerows(fitted)
    csv_path = out / 'corrected.csv'
    atomic_write(csv_path, buffer.getvalue())
    response = dict(schema=2, status='completed', baseline_count=baseline_count,
                    internal_z_scale=internal_z_scale, physical_z_scale=physical_z_scale,
                    model_checkpoint_sha256=checkpoint_sha256, rows=rows,
                    rejected_originals=rejected, output_csv=str(csv_path.resolve()),
                    output_csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest())
    atomic_write(out / 'response.json', json.dumps(response, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    return response
