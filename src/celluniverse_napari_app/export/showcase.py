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
from .video_source import QUALITY_PRESETS, RESOLUTIONS, source_from_job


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
        # Keep a family's first saved color stable across all its descendants and frames.
        self.family_colors = {}
        for cell in self.observations.values():
            if cell.lineage_root_id and cell.lineage_color_rgb is not None:
                self.family_colors.setdefault(cell.lineage_root_id, cell_color(cell))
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
        # Allow about four degrees of separation even for large families.
        # Cap the total spacing for datasets with many independent roots.
        tips = len(connected - children.keys())
        gap = max(.7, tips / max(90, 8 * len(roots)))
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
            leaf += gap
        self.lane_count = max(1, leaf)
        frames = sorted(cells_by_frame)
        self.first, self.last = frames[0], frames[-1]
        self._bounds = {}
        self.angles = {key: -math.pi / 2 + math.tau * (lane + .5) / self.lane_count
                       for key, lane in self.lanes.items()}
        self.branches = []
        # Edges are chronological. Collapse uninterrupted radial runs, retaining
        # the exact junction, color and review state at each change.
        ending_at = {}
        for parent, child in self.edges:
            style = (self.family_color(self.observations[child]), child in self.candidates)
            index = ending_at.pop(parent, None)
            if len(children[parent]) == 1 and index is not None and self.branches[index][2] == style:
                self.branches[index] = (self.branches[index][0], child, style)
            else:
                index = len(self.branches)
                self.branches.append((parent, child, style))
            ending_at[child] = index

    def family_color(self, cell):
        if cell.lineage_root_id in self.family_colors:
            return self.family_colors[cell.lineage_root_id]
        return cell_color(cell)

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
        cache_key = (frame, width, height)
        if getattr(self, "_render_key", None) == cache_key:
            return self._rendered
        # Supersample only the tree. Use fractional coordinates even on
        # the working surface so slow zooms do not snap to a pixel grid.
        ss = 2 if width >= 1200 else 3
        canvas = np.full((height * ss, width * ss, 3), 7, np.uint8)
        unit = width / 760
        stroke = max(1, round(unit * ss * .85))
        center = ((width * ss - 1) / 2, height * ss * .49 - .5)
        outer = min(width * .45, height * .44) * ss
        first, span = self.first, max(1, self.last - self.first)

        def time_fraction(f):
            return .06 + .94 * (f - first) / span

        zoom = max(1., min(18., .66 / time_fraction(frame)))

        def radius(f):
            return outer * time_fraction(f) * zoom

        def point(r, angle):
            return (center[0] + r * math.cos(angle), center[1] + r * math.sin(angle))

        def fixed(xy):
            return (round(xy[0] * 256), round(xy[1] * 256))

        def line(a, b, color, dashed):
            length = math.dist(a, b)
            dash = max(2, 4 * unit) * ss
            if not dashed or length < dash * 1.5:
                cv2.line(canvas, fixed(a), fixed(b), color, stroke, cv2.LINE_AA, shift=8)
                return
            # Anchor the pattern at the start, even while the tip advances.
            for i in range(math.ceil(length / (2 * dash))):
                start = 2 * i * dash / length
                end = min(1., start + dash / length)
                p = tuple(x + (y - x) * start for x, y in zip(a, b))
                q = tuple(x + (y - x) * end for x, y in zip(a, b))
                cv2.line(canvas, fixed(p), fixed(q), color, stroke, cv2.LINE_AA, shift=8)

        for tick in sorted({first, frame, self.last, *range(first, self.last + 1, max(1, span // 12))}):
            if radius(tick) > outer + .5:
                continue
            color = 62 if tick == frame else 30
            cv2.circle(canvas, fixed(center), round(radius(tick) * 256), (color,) * 3,
                       max(1, stroke // 2), cv2.LINE_AA, shift=8)
        for parent, child, (color, dashed) in self.branches:
            if parent[0] >= frame:
                break
            start, end = self.angles[parent], self.angles[child]
            r = radius(parent[0])
            # At a division follow the time ring, never a diagonal chord
            # through earlier generations. Then grow on one fixed ray.
            if start != end:
                distance = abs(end - start) * r
                if dashed:
                    steps = math.ceil(distance / (max(2, 4 * unit) * ss)) | 1
                    for i in range(0, steps, 2):
                        line(point(r, start + (end - start) * i / steps),
                             point(r, start + (end - start) * (i + 1) / steps), color, False)
                else:
                    steps = max(2, math.ceil(distance / 4))
                    arc = np.array([fixed(point(r, start + (end - start) * i / steps))
                                    for i in range(steps + 1)], np.int32)
                    cv2.polylines(canvas, [arc], False, color, stroke, cv2.LINE_AA, shift=8)
            line(point(r, end), point(radius(min(frame, child[0])), end), color, dashed)

        active = [key for key in self.observations if key[0] == frame]
        tip = max(.85 * ss, min(2.6 * unit * ss, math.pi * radius(frame) * .72 / self.lane_count))
        for key in active:
            if key in self.lanes:
                cv2.circle(canvas, fixed(point(radius(frame), self.angles[key])), round(tip * 256),
                           self.family_color(self.observations[key]), -1, cv2.LINE_AA, shift=8)
        canvas = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)

        def label(value, x, y):
            cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        max(.24, .48 * unit), (211, 216, 219), max(1, round(unit)), cv2.LINE_AA)
        live = f"Live cells  {len(active)}"
        label_width = cv2.getTextSize(live, cv2.FONT_HERSHEY_SIMPLEX,
                                      max(.24, .48 * unit), max(1, round(unit)))[0][0]
        label(live, width - label_width - round(width * .025), max(10, round(19 * unit)))
        unlinked = sum(k in self.unlinked for k in active)
        y = height - max(4, round(8 * unit))
        if self.candidates:
            label("Saved candidates - needs review", round(width * .025), y)
            y -= max(11, round(19 * unit))
        if unlinked:
            label(f"Unlinked observations  {unlinked}", round(width * .025), y)
        self._render_key, self._rendered = cache_key, canvas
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
        gray = (gray ** .80 * 255).astype(np.uint8)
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


def showcase_rectangles(width, height):
    """Scaled geometry from the original 16:9 embryo showcase."""
    unit = width / 1920
    margin, gap = round(24 * unit), round(18 * unit)
    inner_w, inner_h = width - 2 * margin - gap, height - 2 * margin
    left = round(inner_w * .41)
    top = round(inner_h * .30)
    small = (left - gap) // 2
    return {
        "real": (margin, margin, small, top),
        "synth": (margin + small + gap, margin, left - small - gap, top),
        "tree": (margin, margin + top + gap, left, inner_h - top - gap),
        "review": (margin + left + gap, margin, inner_w - left, inner_h),
    }


def compose_frame(stack, cells, tree, frame, frames, scale, width, height, phase, rotate, needs_review, dataset, limits):
    unit = width / 1920
    rects = showcase_rectangles(width, height)
    caption = max(12, round(32 * unit))
    pad = max(2, round(7 * unit))
    rw, rh = rects["review"][2:]
    size = (rw - 2 * pad, rh - caption - 2 * pad)
    yaw = math.radians(-12 + 24 * phase) if rotate else 0.
    pitch = math.radians(16) if rotate else 0.
    projection = FrameProjection(stack.shape, scale, size, yaw, pitch, tree.bounds(scale))
    raw = cv2.cvtColor(projection.volume(stack, limits), cv2.COLOR_GRAY2BGR)
    synth = np.full_like(raw, (84, 1, 68))
    rings_image = raw.copy()
    centers = []
    for cell in cells:
        rings = make_cell_rings(cell, segments=72, rings_per_axis=2, layer_scale_zyx=scale)
        outlines = [np.rint(projection.points(r[:, ::-1])).astype(np.int32) for r in rings]
        hull = cv2.convexHull(np.concatenate(outlines))
        color = tree.family_color(cell)
        cv2.fillConvexPoly(synth, hull, color, cv2.LINE_AA)
        cv2.polylines(rings_image, outlines, True, color, max(1, round(unit)), cv2.LINE_AA)
        xy = tuple(np.rint(projection.points([[cell.x, cell.y, cell.z]])[0]).astype(int))
        centers.append((xy, color))
    review = cv2.addWeighted(raw, .34, rings_image, .66, 0)
    marker = max(2, round(2.5 * unit))
    for xy, color in centers:
        cv2.circle(review, xy, marker + 1, (18, 18, 18), -1, cv2.LINE_AA)
        cv2.circle(review, xy, marker, color, -1, cv2.LINE_AA)
    canvas = np.full((height, width, 3), 3, np.uint8)
    def panel(which, title, image):
        x, y, w, h = rects[which]
        area = canvas[y:y+h, x:x+w]
        area[:] = 7
        cv2.rectangle(area, (0, 0), (w - 1, h - 1), (70,) * 3, max(1, round(unit)), cv2.LINE_AA)
        # A narrow cool highlight is confined to the header and border.
        header = np.linspace((41, 35, 31), (18, 16, 15), caption - 1, dtype=np.uint8)
        area[1:caption, 1:-1] = header[:, None, :]
        cv2.line(area, (1, 0), (w - 2, 0), (96, 84, 77), 1)
        count = f"{frame:03d} / {frames[-1]:03d}"
        if width < 960:
            title = {"synth": "Family", "real": "Real"}.get(which, title)
            if which == "review":
                title = "Overlay" + (" | Needs review" if needs_review else "")
            count = f"{frame}/{frames[-1]}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        weight = max(1, round(unit))
        full_width = cv2.getTextSize(title + "  " + count, font, 1., weight)[0][0]
        label_scale = min(max(.25, .58 * unit), (w - 2 * pad - weight) / full_width)
        baseline = round(caption * .72)
        cv2.putText(area, title, (pad, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    label_scale, (230,) * 3, max(1, round(unit)), cv2.LINE_AA)
        text_w = cv2.getTextSize(count, font, label_scale, weight)[0][0]
        cv2.putText(area, count, (w - pad - text_w, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    label_scale, (185,) * 3, max(1, round(unit)), cv2.LINE_AA)
        cw, ch = w - 2 * pad, h - caption - 2 * pad
        fit = min(cw / image.shape[1], ch / image.shape[0])
        iw, ih = max(1, round(image.shape[1] * fit)), max(1, round(image.shape[0] * fit))
        dx, dy = pad + (cw - iw) // 2, caption + pad + (ch - ih) // 2
        area[dy:dy+ih, dx:dx+iw] = cv2.resize(image, (iw, ih), interpolation=cv2.INTER_AREA)
    panel("real", "Real Image", raw)
    panel("synth", "Family ellipsoids", synth)
    tw, th = rects["tree"][2:]
    panel("tree", "Lineage Tree", tree.render(frame, tw - 2*pad, th - caption - 2*pad))
    panel("review", "Review over Real   rings + centers" + ("   |   Needs review" if needs_review else ""), review)
    return canvas


def validate_movie(path, expected, width, height):
    if Path(path).suffix.lower() == ".gif":
        from PIL import Image
        with Image.open(path) as animation:
            if animation.size != (width, height) or animation.n_frames != expected:
                raise RuntimeError("Encoded GIF has an unexpected size or frame count.")
            for index in range(expected):
                animation.seek(index)
                animation.load()
        return expected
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
    default_width, default_height = next(iter(RESOLUTIONS))
    width, height = int(job.get("width", default_width)), int(job.get("height", default_height))
    quality = job.get("quality", next(iter(QUALITY_PRESETS)))
    if quality not in QUALITY_PRESETS:
        raise ValueError("Choose a supported encoding quality.")
    crf, colors = QUALITY_PRESETS[quality]
    rate = float(job.get("data_fps", 4))
    if (width, height) not in RESOLUTIONS or not math.isfinite(rate) or not 1 <= rate <= 24:
        raise ValueError("Choose a supported export resolution and 1 to 24 dataset frames per second.")
    frames = tuple(f for f in prepared.frames if int(job.get("first_frame", prepared.frames[0])) <= f <= int(job.get("last_frame", prepared.frames[-1])))
    if not frames:
        raise ValueError("The selected frame range is empty.")
    output = Path(job["output"]).expanduser().resolve()
    is_gif = output.suffix.lower() == ".gif"
    if output.suffix.lower() not in (".mp4", ".gif"):
        raise ValueError("Output filename must end with .mp4 or .gif")
    if output.exists() and not job.get("overwrite", False):
        raise FileExistsError("Output already exists. Choose a new filename or confirm replacement.")
    output.parent.mkdir(parents=True, exist_ok=True)
    subframes = 1 if is_gif else max(1, round(24 / rate))
    fps = rate * subframes
    total = len(frames) * subframes
    tree = LineagePlot({f: prepared.cells_by_frame[f] for f in frames}, prepared.rows_by_frame)
    temporary = None
    process = None
    with tempfile.TemporaryFile() as errors:
        try:
            fd, name = tempfile.mkstemp(prefix="." + output.stem + "-", suffix=".partial" + output.suffix.lower(), dir=output.parent)
            os.close(fd)
            temporary = Path(name)
            command = [resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                       "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an"]
            if is_gif:
                # A palette per frame keeps microscopy detail without buffering the whole movie.
                command += ["-filter_complex_threads", "1", "-filter_complex",
                            f"split[a][b];[a]palettegen=stats_mode=single:max_colors={colors}:reserve_transparent=0[p];"
                            "[b][p]paletteuse=new=1:dither=sierra2_4a",
                            "-loop", "0"]
            else:
                command += ["-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p",
                       "-threads", "2", "-movflags", "+faststart"]
            command.append(str(temporary))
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
                    low, high = np.percentile(stack.max(axis=0), [2, 99.78])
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
                           quality=quality, encoding={"max_colors": colors} if is_gif else {"crf": crf},
                           video_frames=total, dataset_frames=frame_receipt, needs_review=source.needs_review,
                           scale_zyx=prepared.scale_zyx, intensity_limits=limits,
                           elapsed_seconds=round(time.monotonic() - started, 3))
            output.with_suffix(".gif.json" if is_gif else ".json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
            if preview is not None:
                cv2.imwrite(str(output.with_suffix(".gif.preview.jpg" if is_gif else ".preview.jpg")), preview)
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
