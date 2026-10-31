"""Portable four panel GT video renderer. Input CSVs and TIFFs are read only.

Image and ellipsoid projections share physical coordinates. Temporal edges
come only from saved node and parent identities, never from spatial guesses.
Frames stream into the packaged encoder; failed or cancelled jobs cannot
replace an existing movie. No GUI or separate C++ checkout is required.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import cv2
import numpy as np

from ..core.geometry import make_cell_rings
from .movie_pipeline import resolve_ffmpeg
from .video_source import source_from_job


def cell_color(cell):
    rgb = cell.lineage_color_rgb
    if rgb is None:
        return (174, 184, 192)  # Unknown family stays neutral, as in the editor.
    return tuple(int(round(np.clip(v, 0, 1) * 255)) for v in rgb[::-1])


def saved_lineage_state(cell, row):
    """Manual trust and saved algorithm proposals are distinct from detections."""
    values = {str(k).replace("_", "").lower(): str(v).strip() for k, v in row.items()}
    flag = values.get("manuallineagelinked", "").lower()
    if flag in {"1", "true", "yes"}:
        return "saved"
    # Same provenance rule as the editor's family display. A zero manual flag
    # does not discard an explicitly saved automatic lineage candidate.
    if (cell.lineage_color_mode == "family" and values.get("autolineagestatus")
            and values.get("autolineagesource")):
        return "candidate"
    if flag:
        return ""
    if not row:
        return "saved" if cell.source_node_id else ""
    explicit = any(values.get(k) for k in ("nodeid", "trackid", "cellid", "id")) and bool(
        values.get("lineageroot") or values.get("parentid") or values.get("parenttrackid"))
    return "saved" if explicit else ""


def observation_graph(cells_by_frame, rows_by_frame=None):
    """Return saved observations and adjacent edges, never infer by proximity."""

    observations, edges, linked = {}, [], {}
    for frame, cells in sorted(cells_by_frame.items()):
        for index, cell in enumerate(cells):
            node = cell.source_node_id or f"unlinked:{frame}:{index}"
            key = (frame, node)
            if key in observations:
                raise ValueError(f"Duplicate cell ID {node} in frame {frame}; repair the GT before exporting.")
            observations[key] = cell
            row = rows_by_frame[frame][index].values if rows_by_frame is not None else {}
            linked[key] = saved_lineage_state(cell, row)
            if not cell.source_node_id or not linked[key]:
                continue
            previous = (frame - 1, node)
            parent = (frame - 1, cell.source_parent_id)
            if previous in observations and linked[previous]:
                edges.append((previous, key))
            elif cell.source_parent_id and parent in observations and linked[parent]:
                edges.append((parent, key))
    return observations, edges


class LineagePlot:
    def __init__(self, cells_by_frame, rows_by_frame=None):
        self.observations, self.edges = observation_graph(cells_by_frame, rows_by_frame)
        children, incoming = defaultdict(list), set()
        for parent, child in self.edges:
            children[parent].append(child)
            incoming.add(child)
        connected = {key for edge in self.edges for key in edge}
        self.unlinked = set(self.observations) - connected
        self.candidates = set()
        for frame, cells in cells_by_frame.items():
            for index, cell in enumerate(cells):
                row = rows_by_frame[frame][index].values if rows_by_frame is not None else {}
                if saved_lineage_state(cell, row) == "candidate":
                    self.candidates.add((frame, cell.source_node_id))
        roots = sorted(connected - incoming,
                       key=lambda k: (k[0], self.observations[k].x, k[1]))
        self.lanes = {}
        leaf = 0
        # Iterative postorder avoids recursion limits on long acquisitions.
        for root in roots:
            stack = [(root, False)]
            while stack:
                key, visited = stack.pop()
                descendants = children[key]
                if visited or not descendants:
                    if descendants:
                        self.lanes[key] = sum(self.lanes[c] for c in descendants) / len(descendants)
                    else:
                        self.lanes[key] = leaf
                        leaf += 1
                else:
                    stack.append((key, True))
                    stack.extend((child, False) for child in reversed(descendants))
            leaf += .7
        self.lane_count = max(1, leaf)
        frames = sorted(cells_by_frame)
        self.first, self.last = frames[0], frames[-1]
        self._bounds = {}

    def bounds(self, scale):
        """One stable view of all annotated geometry, including future frames."""
        key = tuple(scale)
        if key not in self._bounds:
            points = np.concatenate([
                ring[:, ::-1] for cell in self.observations.values()
                for ring in make_cell_rings(cell, segments=32, rings_per_axis=1, layer_scale_zyx=scale)
            ])
            self._bounds[key] = (points.min(axis=0), points.max(axis=0))
        return self._bounds[key]

    def render(self, frame, width, height):
        canvas = np.full((height, width, 3), (23, 20, 19), np.uint8)
        unit = width / 900
        left, right, top, bottom = int(55 * unit), width - int(25 * unit), int(25 * unit), height - int(65 * unit)
        def point(key):
            x = left + (right - left) * (self.lanes[key] + .5) / (self.lane_count + .5)
            y = top + (bottom - top) * (key[0] - self.first) / max(1, self.last - self.first)
            return round(x), round(y)
        for f in sorted({self.first, self.last, frame}):
            y = round(top + (bottom - top) * (f - self.first) / max(1, self.last - self.first))
            cv2.line(canvas, (left, y), (right, y), (49, 45, 43), 1)
            cv2.putText(canvas, str(f), (int(10 * unit), y + int(5 * unit)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5 * unit, (160, 164, 172), max(1, round(unit)), cv2.LINE_AA)
        for parent, child in self.edges:
            if child[0] > frame:
                continue
            color = cell_color(self.observations[child])
            a, b = np.asarray(point(parent)), np.asarray(point(child))
            thickness = max(1, round(1.7 * unit))
            if child in self.candidates:
                steps = max(2, math.ceil(np.linalg.norm(b - a) / max(2, 3 * unit)))
                for index in range(0, steps, 2):
                    start = tuple(np.round(a + (b - a) * index / steps).astype(int))
                    end = tuple(np.round(a + (b - a) * (index + 1) / steps).astype(int))
                    cv2.line(canvas, start, end, color, thickness, cv2.LINE_AA)
            else:
                cv2.line(canvas, tuple(a), tuple(b), color, thickness, cv2.LINE_AA)
        for key, cell in self.observations.items():
            if key[0] == frame and key in self.lanes:
                cv2.circle(canvas, point(key), max(2, round(3 * unit)), cell_color(cell), -1, cv2.LINE_AA)
        standalone = sorted(k for k in self.unlinked if k[0] == frame)
        if standalone:
            y = height - int(38 * unit)
            cv2.putText(canvas, f"Unlinked: {len(standalone)}", (left, y),
                        cv2.FONT_HERSHEY_SIMPLEX, .42 * unit, (160, 164, 172), max(1, round(unit)), cv2.LINE_AA)
            start = left + int(130 * unit)
            for index, key in enumerate(standalone):
                x = round(start + (right - start) * (index + .5) / len(standalone))
                cv2.circle(canvas, (x, y - int(4 * unit)), max(2, round(2 * unit)),
                           cell_color(self.observations[key]), -1, cv2.LINE_AA)
        if self.candidates:
            cv2.putText(canvas, "Dashed = saved candidate, review required", (left, height - int(12 * unit)),
                        cv2.FONT_HERSHEY_SIMPLEX, .42 * unit, (160, 164, 172), max(1, round(unit)), cv2.LINE_AA)
        if not self.edges:
            cv2.putText(canvas, "No temporal links in this CSV", (left, height // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, .65 * unit, (180, 185, 195), max(1, round(unit)), cv2.LINE_AA)
        return canvas


class FrameProjection:
    def __init__(self, shape, scale_zyx, size, yaw=0., pitch=0., bounds=None):
        self.scale = np.asarray(scale_zyx[::-1], float)
        self.size = size
        low, high = bounds if bounds is not None else (np.zeros(3), np.asarray(shape[::-1]) - 1)
        self.center = (np.asarray(low) + high) * .5 * self.scale
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        self.rotation = np.asarray([[cy, -sy, 0], [cp * sy, cp * cy, -sp], [sp * sy, sp * cy, cp]])
        # Stable scale for every camera angle: no frame-dependent auto zoom.
        extent = (np.asarray(high) - low) * self.scale
        # Enclose the entire advertised +/-12 degree rotation, without zooming
        # or recentering as individual cells appear, move, or divide.
        ex = extent[0] + math.sin(math.radians(12)) * extent[1]
        ey = extent[1] + math.sin(math.radians(12)) * extent[0] + math.sin(math.radians(16)) * extent[2]
        self.zoom = min(size[0] / max(1, ex), size[1] / max(1, ey)) * .88

    def points(self, xyz):
        xyz = np.asarray(xyz, float)
        return ((xyz * self.scale - self.center) @ self.rotation[:2].T * self.zoom
                + np.asarray(self.size) * .5)

    def volume(self, stack, limits):
        low, high = limits
        gray = np.clip((stack.astype(np.float32) - low) / max(1., high - low), 0, 1)
        gray = (gray ** .65 * 255).astype(np.uint8)
        width, height = self.size
        output = np.zeros((height, width), np.uint8)
        matrix = np.empty((2, 3), float)
        matrix[:, :2] = self.rotation[:2, :2] * self.scale[:2] * self.zoom
        for z, plane in enumerate(gray):
            matrix[:, 2] = ((np.array([0., 0., z * self.scale[2]]) - self.center)
                           @ self.rotation[:2].T * self.zoom + np.asarray(self.size) * .5)
            warped = cv2.warpAffine(plane, matrix, (width, height), flags=cv2.INTER_LINEAR)
            np.maximum(output, warped, out=output)
        return output


def draw_cells(base, cells, projection, scale_zyx, *, filled=False):
    canvas = base.copy()
    unit = canvas.shape[1] / 900
    for cell in cells:
        color = cell_color(cell)
        rings = make_cell_rings(cell, segments=96, rings_per_axis=1, layer_scale_zyx=scale_zyx)
        outlines = [np.round(projection.points(r[:, ::-1])).astype(np.int32) for r in rings]
        if filled:
            hull = cv2.convexHull(np.concatenate(outlines))
            overlay = canvas.copy()
            cv2.fillConvexPoly(overlay, hull, color, cv2.LINE_AA)
            canvas = cv2.addWeighted(canvas, .84, overlay, .16, 0)
        for outline in outlines:
            cv2.polylines(canvas, [outline], True, color, max(1, round(unit)), cv2.LINE_AA)
        x, y = np.round(projection.points([[cell.x, cell.y, cell.z]])[0]).astype(int)
        cv2.circle(canvas, (x, y), max(2, round(3.5 * unit)), color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), max(2, round(3.5 * unit)), (230, 235, 240), max(1, round(unit)), cv2.LINE_AA)
    return canvas


def compose_frame(stack, cells, tree, frame, frames, scale, width, height, phase, rotate, needs_review, dataset, limits):
    unit = width / 1920
    margin, gap = round(28 * unit), round(16 * unit)
    header, footer, caption = round(80 * unit), round(38 * unit), round(40 * unit)
    pw = (width - 2 * margin - gap) // 2
    ph = (height - header - footer - gap) // 2
    size = (pw, ph - caption)
    yaw = math.radians(-12 + 24 * phase) if rotate else 0.
    pitch = math.radians(16) if rotate else 0.
    projection = FrameProjection(stack.shape, scale, size, yaw, pitch, tree.bounds(scale))
    raw = projection.volume(stack, limits)
    raw_rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    color_raw = cv2.applyColorMap(raw, cv2.COLORMAP_VIRIDIS)
    color_raw[raw == 0] = 0
    geometry = draw_cells(np.full_like(raw_rgb, (23, 20, 19)), cells, projection, scale, filled=True)
    overlay = draw_cells(color_raw, cells, projection, scale)
    panels = (raw_rgb, geometry, overlay, tree.render(frame, *size))
    titles = ("01   ORIGINAL TIFF  /  3D projection", "02   GT ELLIPSOIDS  /  family colors",
              "03   IMAGE + GT  /  alignment review", "04   LINEAGE  /  saved connections")
    canvas = np.full((height, width, 3), (16, 13, 12), np.uint8)
    def text(value, xy, size=.7, color=(220, 225, 235), bold=False):
        cv2.putText(canvas, value, xy, cv2.FONT_HERSHEY_SIMPLEX, size * unit,
                    color, max(1, round(unit * (2 if bold else 1))), cv2.LINE_AA)
    text(f"{dataset}  |  Cell lineage", (margin, round(43 * unit)), 1., bold=True)
    text(f"FRAME {frame:02d} / {frames[-1]:02d}     {len(cells)} cells",
         (width - round(420 * unit), round(43 * unit)), .7)
    for index, (panel, title) in enumerate(zip(panels, titles)):
        x = margin + (index % 2) * (pw + gap)
        y = header + (index // 2) * (ph + gap)
        canvas[y:y + ph, x:x + pw] = (23, 20, 19)
        canvas[y + caption:y + ph, x:x + pw] = panel
        text(title, (x + round(14 * unit), y + round(26 * unit)), .57)
    status = "Candidate lineage - human review required" if needs_review else "GT visualization - source annotations preserved"
    text(status, (margin, height - round(13 * unit)), .48, (140, 177, 218) if needs_review else (150, 160, 175))
    text("Cell Universe Studio", (width - round(230 * unit), height - round(13 * unit)), .48)
    return canvas


def validate_movie(path, expected, width, height):
    capture = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if image.shape[:2] != (height, width):
                raise RuntimeError("Encoded video has an unexpected size.")
            count += 1
    finally:
        capture.release()
    if count != expected:
        raise RuntimeError(f"Encoded video is incomplete: {count} of {expected} frames.")
    return count


def export_video(job, emit=print):
    from ..editor.initial_state_tool import read_volume
    started = time.monotonic()
    def check_cancelled():
        if job.get("cancel_file") and Path(job["cancel_file"]).exists():
            raise InterruptedError("Video export cancelled")
    check_cancelled()
    source, prepared = source_from_job(job)
    width, height = int(job.get("width", 1920)), int(job.get("height", 1080))
    rate = float(job.get("data_fps", 4))
    if (width, height) not in {(1920, 1080), (3840, 2160), (640, 360)} or not math.isfinite(rate) or not 1 <= rate <= 24:
        raise ValueError("Choose 1080p or 4K and 1 to 24 dataset frames per second.")
    frames = tuple(f for f in prepared.frames if int(job.get("first_frame", prepared.frames[0])) <= f <= int(job.get("last_frame", prepared.frames[-1])))
    if not frames:
        raise ValueError("The selected frame range is empty.")
    output = Path(job["output"]).expanduser().resolve()
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output filename must end with .mp4")
    if output.exists() and not job.get("overwrite", False):
        raise FileExistsError("Output already exists. Choose a new filename or confirm replacement.")
    output.parent.mkdir(parents=True, exist_ok=True)
    subframes = max(1, round(24 / rate))
    fps = rate * subframes
    total = len(frames) * subframes
    tree = LineagePlot({f: prepared.cells_by_frame[f] for f in frames}, prepared.rows_by_frame)
    temporary = None
    process = None
    with tempfile.TemporaryFile() as errors:
        try:
            fd, name = tempfile.mkstemp(prefix="." + output.stem + "-", suffix=".partial.mp4", dir=output.parent)
            os.close(fd)
            temporary = Path(name)
            command = [resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                       "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
                       "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                       "-threads", "2", "-movflags", "+faststart", str(temporary)]
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            limits = None
            frame_receipt = []
            preview = None
            for index, frame in enumerate(frames):
                check_cancelled()
                path = prepared.volume_paths[prepared.frame_indices[frame]]
                stack = read_volume(path)
                if stack.ndim != 3 or not np.isfinite(stack).all():
                    raise ValueError(f"Expected a finite 3D TIFF: {path.name}")
                if limits is None:
                    low, high = np.percentile(stack, [1, 99.95])
                    limits = (float(low), max(float(high), float(low) + 1))
                cells = prepared.cells_by_frame[frame]
                still = None
                for sub in range(subframes):
                    check_cancelled()
                    if still is None or job.get("rotate", True):
                        phase = (index * subframes + sub) / max(1, total - 1)
                        still = compose_frame(stack, cells, tree, frame, frames, prepared.scale_zyx,
                                              width, height, phase, bool(job.get("rotate", True)),
                                              source.needs_review, prepared.dataset_name, limits)
                    if preview is None:
                        preview = still.copy()
                    process.stdin.write(still.tobytes())
                frame_receipt.append(dict(frame=frame, tiff=str(path), cells=len(cells)))
                emit(json.dumps(dict(event="progress", frame=frame, completed=index + 1, total=len(frames),
                                     elapsed=round(time.monotonic() - started, 2))), flush=True)
            process.stdin.close()
            if process.wait(timeout=120) != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode("utf-8", "replace")[-4000:])
            prepared.revalidate_sources()
            validate_movie(temporary, total, width, height)
            check_cancelled()
            if output.exists() and not job.get("overwrite", False):
                raise FileExistsError("A movie appeared at the destination during export; it was kept.")
            os.replace(temporary, output)
            temporary = None
            receipt = dict(csv=str(source.selection.paths[0]), csv_sha256=job["csv_sha256"],
                           output=str(output), width=width, height=height, fps=fps,
                           video_frames=total, dataset_frames=frame_receipt, needs_review=source.needs_review,
                           scale_zyx=prepared.scale_zyx, intensity_limits=limits,
                           elapsed_seconds=round(time.monotonic() - started, 3))
            output.with_suffix(".json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
            if preview is not None:
                cv2.imwrite(str(output.with_suffix(".preview.jpg")), preview)
            emit(json.dumps(dict(event="complete", output=str(output), elapsed=receipt["elapsed_seconds"])), flush=True)
            return receipt
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process is not None and process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    def cancel(_signum, _frame):
        raise InterruptedError("Video export cancelled")
    signal.signal(signal.SIGTERM, cancel)
    try:
        export_video(json.loads(args.job.read_text(encoding="utf-8")))
    except Exception as error:
        print(json.dumps(dict(event="error", message=str(error))), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
