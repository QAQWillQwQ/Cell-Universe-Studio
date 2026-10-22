#!/usr/bin/env python3
"""CPU reconstruction of the supplied loader, not a browser screenshot.

The original HTML remains the visual specification. Polygon points, transform
origins, rotation directions, negative delays, keyframe times and the CSS hue
rotation matrix are preserved. Pillow Gaussian kernels, SVG mask edge handling
and Qt image scaling can differ slightly from a browser's raster pipeline.

Only this offline builder uses Pillow/NumPy. The installed app plays transparent
PNG frames with Qt and never imports Chromium or performs these filters live.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src/celluniverse_napari_app/resources/loader"

# The first source polygon is the static black backdrop; the following six
# white polygons form the moving blurred mask, in the same paint order.
POLYGONS = (
    ((0, 0), (100, 0), (100, 100), (0, 100)),
    ((25, 25), (75, 25), (50, 75)),
    ((50, 25), (75, 75), (25, 75)),
    ((35, 35), (65, 35), (50, 65)),
    ((35, 35), (65, 35), (50, 65)),
    ((35, 35), (65, 35), (50, 65)),
    ((35, 35), (65, 35), (50, 65)),
)
ORIGINS = ((75, 25), (50, 50), (50, 60), (40, 40), (40, 40), (60, 40), (60, 40))
DELAYS = (0, 0, -2 / 3, 0, -1, 0, -2 / 1.5)
REVERSE = (False, True, False, True, True, False, False)


def ease_in_out(value):
    """CSS ease-in-out: cubic-bezier(.42,0,.58,1), per keyframe interval."""
    low, high = 0.0, 1.0
    for _ in range(18):
        parameter = (low + high) / 2
        x = 3 * (1 - parameter) ** 2 * parameter * .42 + 3 * (1 - parameter) * parameter ** 2 * .58 + parameter ** 3
        if x < value:
            low = parameter
        else:
            high = parameter
    parameter = (low + high) / 2
    return 3 * (1 - parameter) * parameter ** 2 + parameter ** 3


def contrast_at(seconds):
    phase = seconds % 1.0
    times, values = (0, .2, .4, .6, 1), (15, 3, 3, 15, 15)
    for start, end, first, second in zip(times, times[1:], values, values[1:]):
        if phase <= end:
            return first + (second - first) * (phase - start) / (end - start)
    return 15


def hue_at(seconds):
    phase = seconds % 6.0 / 1.2
    interval = min(4, int(phase))
    values = (0, -30, -60, -90, -45, 0)
    return values[interval] + (values[interval + 1] - values[interval]) * ease_in_out(phase - interval)


def hue_matrix(degrees):
    cosine, sine = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array((
        (.213 + .787 * cosine - .213 * sine, .715 - .715 * cosine - .715 * sine, .072 - .072 * cosine + .928 * sine),
        (.213 - .213 * cosine + .143 * sine, .715 + .285 * cosine + .140 * sine, .072 - .072 * cosine - .283 * sine),
        (.213 - .213 * cosine - .787 * sine, .715 - .715 * cosine + .715 * sine, .072 + .928 * cosine + .072 * sine),
    ), dtype=np.float32)


def over(destination, color, alpha):
    """Source-over in premultiplied RGBA, with float arrays kept unclipped."""
    if np.ndim(alpha) == 0:
        alpha = np.full(destination.shape[:2], alpha, dtype=np.float32)
    alpha = np.asarray(alpha, dtype=np.float32)[..., None]
    destination[..., :3] *= 1 - alpha
    destination[..., :3] += np.asarray(color, dtype=np.float32) * alpha
    destination[..., 3:] = alpha + destination[..., 3:] * (1 - alpha)


class OrbRaster:
    def __init__(self, pixels=400, css_size=200):
        self.pixels, self.css_size = pixels, css_size
        self.scale = pixels / css_size
        self.offset = (css_size - 100) / 2
        self.empty = np.zeros((pixels, pixels, 4), dtype=np.float32)
        self.ellipse = self.ellipse_mask(0, 0, 100, 102)
        self.sphere = self.ellipse_mask(0, 0, 100, 100)
        self.top_color = np.array((255, 191, 72), dtype=np.float32) / 255
        self.bottom_color = np.array((190, 74, 29), dtype=np.float32) / 255
        y = np.arange(pixels, dtype=np.float32)[:, None] / self.scale - self.offset
        self.vertical = np.clip(y / 102, 0, 1)
        factor = np.clip((y / 100 - .3) / .4, 0, 1)[..., None]
        self.bright_gradient = self.top_color * (1 - factor) + self.bottom_color * factor
        self.base = self.empty.copy()
        # CSS box shadows paint back-to-front: the farther second shadow first.
        for dx, dy, blur, rgba in ((0, 20, 50, (191, 74, 29, 128)), (0, 0, 25, (255, 191, 71, 128))):
            mask = self.ellipse_mask(dx, dy, 100, 100)
            alpha = self.blur(mask, blur / 2) * rgba[3] / 255
            over(self.base, np.array(rgba[:3], dtype=np.float32) / 255, alpha)
        # The positioned ::before element paints a translucent glass-like
        # surface above the masked normal-flow .box element.
        top = np.array((255, 191, 71), dtype=np.float32) / 255
        bottom = np.array((191, 74, 29), dtype=np.float32) / 255
        self.glass_rgb = top * (1 - self.vertical[..., None]) + bottom * self.vertical[..., None]
        self.glass_alpha = (64 / 255 * (1 - self.vertical) + 128 / 255 * self.vertical) * self.ellipse
        self.insets = []
        for dy, rgb in ((10, top), (-10, bottom)):
            interior = self.ellipse_mask(0, dy, 100, 102)
            alpha = self.blur(1 - interior, 5) * self.ellipse * 128 / 255
            self.insets.append((rgb, alpha))
        inner = self.ellipse_mask(0, 1, 100, 100)
        border = np.clip(self.ellipse - inner, 0, 1)
        self.top_border = border * (y < 51)
        self.bottom_border = border * (y >= 51)

    def ellipse_mask(self, x, y, width, height):
        # A modest extra supersampling pass keeps the 1 CSS px border smooth.
        extra = 2
        image = Image.new("L", (self.pixels * extra, self.pixels * extra))
        draw = ImageDraw.Draw(image)
        factor = self.scale * extra
        rectangle = ((self.offset + x) * factor, (self.offset + y) * factor,
                     (self.offset + x + width) * factor, (self.offset + y + height) * factor)
        draw.ellipse(rectangle, fill=255)
        image = image.resize((self.pixels, self.pixels), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32) / 255

    def blur(self, mask, radius):
        image = Image.fromarray(np.rint(np.clip(mask, 0, 1) * 255).astype(np.uint8), "L")
        return np.asarray(image.filter(ImageFilter.GaussianBlur(radius * self.scale)), dtype=np.float32) / 255

    def polygon_mask(self, index, seconds):
        phase = (seconds - DELAYS[index]) % 2 / 2
        angle = 90 if index == 0 else 360 * (-phase if REVERSE[index] else phase)
        cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        ox, oy = ORIGINS[index]
        points = []
        for x, y in POLYGONS[index]:
            px, py = x - ox, y - oy
            points.append(((self.offset + ox + px * cosine - py * sine) * self.scale,
                           (self.offset + oy + px * sine + py * cosine) * self.scale))
        image = Image.new("L", (self.pixels, self.pixels))
        ImageDraw.Draw(image).polygon(points, fill=255)
        return np.asarray(image.filter(ImageFilter.GaussianBlur(7 * self.scale)), dtype=np.float32) / 255

    def frame(self, seconds):
        # The black polygon is the mask backdrop, not another white blob.
        self.polygon_mask(0, seconds)
        mask = np.zeros((self.pixels, self.pixels), dtype=np.float32)
        for index in range(1, 7):
            component = self.polygon_mask(index, seconds)
            mask = component + mask * (1 - component)
        mask = np.clip((mask - .5) * contrast_at(seconds) + .5, 0, 1)
        # A CSS mask applies only to the 100x100 .box, not the outer glow.
        y, x = np.ogrid[:self.pixels, :self.pixels]
        left, right = self.offset * self.scale, (self.offset + 100) * self.scale
        mask *= (x >= left) & (x < right) & (y >= left) & (y < right)
        result = self.base.copy()
        over(result, self.bright_gradient, mask)
        over(result, self.glass_rgb, self.glass_alpha)
        for rgb, alpha in self.insets:
            over(result, rgb, alpha)
        over(result, self.top_color, self.top_border)
        over(result, self.bottom_color, self.bottom_border)
        alpha = result[..., 3:]
        rgb = np.divide(result[..., :3], alpha, out=np.zeros_like(result[..., :3]), where=alpha > 1e-8)
        rgb = np.clip(rgb @ hue_matrix(hue_at(seconds)).T, 0, 1)
        rgba = np.concatenate((rgb, alpha), axis=-1)
        return Image.fromarray(np.rint(rgba * 255).astype(np.uint8), "RGBA")


def save_previews(raster, destination):
    destination.mkdir(parents=True, exist_ok=True)
    samples = (0.0, .3, .6, 1.3)
    for name, background in (("dark", "#18151f"), ("light", "#e9e9ed")):
        canvas = Image.new("RGBA", (raster.pixels * len(samples), raster.pixels), background)
        for column, seconds in enumerate(samples):
            canvas.alpha_composite(raster.frame(seconds), (column * raster.pixels, 0))
        path = destination / f"studio_orb_native_{name}.png"
        canvas.convert("RGB").save(path)
        print(f"Preview: {path}", flush=True)
    raster.frame(.3).save(destination / "studio_orb_native_alpha.png")


def render(args):
    started = time.monotonic()
    raster = OrbRaster(args.pixels, args.css_size)
    if args.preview_dir:
        save_previews(raster, args.preview_dir)
    if args.preview_only:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records, unique = [], set()
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_STORED) as archive:
        for index in range(args.frames):
            image = raster.frame(index / args.fps)
            output = io.BytesIO()
            image.save(output, format="PNG", optimize=False, compress_level=6)
            data = output.getvalue()
            digest = hashlib.sha256(data).hexdigest()
            unique.add(digest)
            name = f"frame_{index:03d}.png"
            entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_STORED
            archive.writestr(entry, data)
            records.append({"name": name, "sha256": digest, "bytes": len(data)})
            if index % 30 == 0 or index == args.frames - 1:
                print(f"Native frame {index + 1}/{args.frames}, elapsed={time.monotonic()-started:.1f}s", flush=True)
    html = ASSETS / "orb.html"
    metadata = {
        "schema": "studio_orb_loader_v1", "source": "orb.html",
        "source_sha256": hashlib.sha256(html.read_bytes()).hexdigest(),
        "archive": args.output.name, "archive_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "frame_count": args.frames, "fps": args.fps, "duration_seconds": args.frames / args.fps,
        "width": args.pixels, "height": args.pixels,
        "css_width": args.css_size, "css_height": args.css_size,
        "device_scale_factor": args.pixels / args.css_size, "transparent": True,
        "renderer": "native_css_reconstruction", "browser_rendered": False,
        "limitations": "Pillow Gaussian kernels, SVG mask edge blending, and image scaling can differ from browser pixels.",
        "source_timing": {"rotation_seconds": 2, "roundness_seconds": 1, "hue_seconds": 6,
                          "negative_delays_seconds": list(DELAYS)},
        "attribution": "Uiverse.io by andrew-manzyk; source supplied by Studio user",
        "unique_frames": len(unique), "frames": records,
    }
    args.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Ready: {args.output}, {args.output.stat().st_size} bytes; unique frames={len(unique)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=360)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--pixels", type=int, default=400)
    parser.add_argument("--css-size", type=int, default=200)
    parser.add_argument("--output", type=Path, default=ASSETS / "orb_frames.zip")
    parser.add_argument("--metadata", type=Path, default=ASSETS / "orb_metadata.json")
    parser.add_argument("--preview-dir", type=Path, default=Path(tempfile.gettempdir()) / "studio_orb_native_preview")
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    if min(args.frames, args.fps, args.pixels, args.css_size) <= 0:
        parser.error("Capture dimensions, frame count and fps must be positive")
    render(args)


if __name__ == "__main__":
    main()
