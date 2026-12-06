from __future__ import annotations

import csv
import re
from pathlib import Path
from stat import S_ISREG

import numpy as np

from .models import CellRecord, GtRecord


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _radius(row: dict[str, str], primary: str, legacy: str, default: float) -> float:
    value = _float(row, primary, float("nan"))
    if np.isfinite(value) and value > 0:
        return value
    value = _float(row, legacy, float("nan"))
    if np.isfinite(value) and value > 0:
        return value
    return default


def _cell_from_row(row: dict[str, str]) -> CellRecord:
    a = _radius(row, "aRadius", "majorRadius", 10.0)
    b = _radius(row, "bRadius", "bRadius", a)
    c = _radius(row, "cRadius", "minorRadius", b)
    return CellRecord(file=row.get("file", ""), name=row.get("name", ""),
                      x=_float(row, "x"), y=_float(row, "y"), z=_float(row, "z"),
                      a=a, b=b, c=c, theta_x=_float(row, "theta_x"),
                      theta_y=_float(row, "theta_y"), theta_z=_float(row, "theta_z"), raw=dict(row))


def read_cells(cells_csv: Path, frame: int) -> list[CellRecord]:
    rows: list[CellRecord] = []
    expected = f"t{frame:03d}.tif"
    with cells_csv.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("file") != expected:
                continue
            if row.get("isTrash", "0").strip().lower() in {"1", "true", "yes"}:
                continue
            rows.append(_cell_from_row(row))
    return rows


def read_cells_sequence(cells_csv: Path) -> dict[int, list[CellRecord]]:
    """Read every available tracker observation once, without loading images."""
    frames: dict[int, list[CellRecord]] = {}
    with Path(cells_csv).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, strict=True)
        required = ("file", "name", "x", "y", "z")
        if not reader.fieldnames or not set(required).issubset(reader.fieldnames):
            raise ValueError("Cell history CSV needs file, name and XYZ columns")
        for row in reader:
            if (row.get("isTrash") or "0").strip().lower() in {"1", "true", "yes"}:
                continue
            # DictReader accepts short unquoted rows and fills missing fields
            # with None. A live writer must not turn those into phantom cells
            # at zero via the legacy single-frame parser's numeric defaults.
            if any(row.get(key) is None or not str(row[key]).strip() for key in required):
                raise ValueError("Cell history CSV contains an incomplete observation")
            if not all(np.isfinite(float(row[key])) for key in ("x", "y", "z")):
                raise ValueError("Cell history CSV contains a nonfinite center")
            match = re.fullmatch(r"t0*(\d+)\.tiff?", row["file"], re.IGNORECASE)
            if match is None:
                continue
            frames.setdefault(int(match.group(1)), []).append(_cell_from_row(row))
    return frames


class CellSequenceReader:
    """A view owns one stable CSV snapshot; file revisions invalidate it."""
    def __init__(self):
        self._key = None
        self._frames = {}

    @staticmethod
    def signature(path):
        stat = path.stat()
        if not S_ISREG(stat.st_mode):
            raise OSError(f"Expected a CSV file: {path}")
        return (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)

    def read(self, cells_csv: Path):
        path = Path(cells_csv).resolve()
        try:
            key = (path, self.signature(path))
            if key == self._key:
                return self._frames
            frames = read_cells_sequence(path)
            if self.signature(path) != key[1]:
                # A live writer changed the file: retry on the next refresh,
                # never attach a partly read frame to the previous identity.
                self._key, self._frames = None, {}
                return {}
            self._key, self._frames = key, frames
        except (OSError, ValueError, csv.Error):
            self._key, self._frames = None, {}
        return self._frames


def read_gt(gt_csv: Path, frame: int) -> list[GtRecord]:
    rows: list[GtRecord] = []
    with gt_csv.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            try:
                row_frame = int(float(row["frame"]))
            except (KeyError, ValueError):
                continue
            if row_frame != frame:
                continue
            rows.append(
                GtRecord(
                    frame=row_frame,
                    label_id=row.get("label_id", ""),
                    parent_label=row.get("parent_label", ""),
                    x=_float(row, "x"),
                    y=_float(row, "y"),
                    z=_float(row, "z_interp", _float(row, "z")),
                    raw=dict(row),
                )
            )
    return rows


def resolve_frame_tif(run_dir: Path, frame: int, kind: str) -> Path | None:
    candidates = [
        run_dir / f"{frame}_{kind}.tif",
        run_dir / "tiff" / kind / f"{frame}.tif",
        run_dir / kind / f"{frame}.tif",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_tif(path: Path) -> np.ndarray:
    import tifffile
    return np.asarray(tifffile.imread(path))


def write_tif(path: Path, stack: np.ndarray) -> None:
    import tifffile
    path.parent.mkdir(parents=True, exist_ok=True)
    if stack.ndim == 4 and stack.shape[-1] in (3, 4):
        tifffile.imwrite(path, stack, photometric="rgb")
    else:
        tifffile.imwrite(path, stack)
