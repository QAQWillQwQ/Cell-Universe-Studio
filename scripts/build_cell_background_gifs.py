#!/usr/bin/env python3
"""Build smooth Gallery loops and the shared six dataset background."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter


DATA_ROOT = Path("/Volumes/T9/🦠Cell Universe/💿Data")
OUTPUT_SIZE = (576, 324)
FRAME_MS = 30
BLENDS_PER_SOURCE_FRAME = 6


def preview(path: str) -> Path:
    return DATA_ROOT / path / ".cell_genesis_studio/gallery/preview.gif"


DATASETS: tuple[tuple[str, tuple[Path, ...]], ...] = (
    ("pavak", (preview("PAVAK_2026/original_data 5.57G"),)),
    (
        "c_elegans",
        (preview("C.elegans_developing embryo_Fluo-N3DH-CE_Training 1.54G/01"),),
    ),
    (
        "hl60",
        (
            preview("Simulated_nuclei_HL60 cells_stained_with_Hoechst 3.19G/01"),
            preview("Simulated_nuclei_HL60 cells_stained_with_Hoechst 3.19G/02"),
        ),
    ),
    (
        "drosophila",
        (
            preview("Developing Drosophila Melanogaster embryo 7.08G/01"),
            preview("Developing Drosophila Melanogaster embryo 7.08G/02"),
        ),
    ),
    (
        "zebrafish",
        (
            preview(
                "Zebrafish Embryo_Biohub - Cell Tracking During Development/"
                "TIF/train/6bba_0c7fa718"
            ),
        ),
    ),
    (
        "a549",
        (
            preview("A549 Lung Cancer cells embedded in a Matrigel matrix/01"),
            preview("A549 Lung Cancer cells embedded in a Matrigel matrix/02"),
        ),
    ),
)

GALLERY_SEQUENCES: tuple[tuple[str, Path], ...] = (
    ("pavak", preview("PAVAK_2026/original_data 5.57G")),
    ("c_elegans", preview("C.elegans_developing embryo_Fluo-N3DH-CE_Training 1.54G/01")),
    ("hl60_01", preview("Simulated_nuclei_HL60 cells_stained_with_Hoechst 3.19G/01")),
    ("hl60_02", preview("Simulated_nuclei_HL60 cells_stained_with_Hoechst 3.19G/02")),
    ("drosophila_01", preview("Developing Drosophila Melanogaster embryo 7.08G/01")),
    ("drosophila_02", preview("Developing Drosophila Melanogaster embryo 7.08G/02")),
    (
        "zebrafish",
        preview(
            "Zebrafish Embryo_Biohub - Cell Tracking During Development/"
            "TIF/train/6bba_0c7fa718"
        ),
    ),
    ("a549_01", preview("A549 Lung Cancer cells embedded in a Matrigel matrix/01")),
    ("a549_02", preview("A549 Lung Cancer cells embedded in a Matrigel matrix/02")),
    (
        "mda231_01",
        preview(
            "Cell_Tracking_Challenge/MDA231 human breast carcinoma cells infected with a pMSCV "
            "vector including the GFP sequence, embedded in a collagen matrix/"
            "Fluo-C3DL-MDA231_Training_DataSet/01"
        ),
    ),
    (
        "mda231_02",
        preview(
            "Cell_Tracking_Challenge/MDA231 human breast carcinoma cells infected with a pMSCV "
            "vector including the GFP sequence, embedded in a collagen matrix/"
            "Fluo-C3DL-MDA231_Training_DataSet/02"
        ),
    ),
)


def read_frames(path: Path) -> list[Image.Image]:
    if not path.is_file():
        raise FileNotFoundError(f"Gallery preview missing: {path}")
    frames: list[Image.Image] = []
    with Image.open(path) as movie:
        for index in range(int(getattr(movie, "n_frames", 1))):
            movie.seek(index)
            frames.append(movie.convert("RGB"))
    return frames


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    result = image.copy()
    result.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (2, 3, 8))
    canvas.paste(result, ((size[0] - result.width) // 2, (size[1] - result.height) // 2))
    return canvas


def cover(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    luminance = image.convert("L")
    visible = luminance.point(lambda value: 255 if value > 12 else 0)
    bounds = visible.getbbox()
    if bounds is not None:
        content_width = bounds[2] - bounds[0]
        content_height = bounds[3] - bounds[1]
        if content_width > image.width * 0.18 and content_height > image.height * 0.18:
            image = image.crop(bounds)
    scale = max(size[0] / image.width, size[1] / image.height)
    resized = image.resize(
        (max(size[0], round(image.width * scale)), max(size[1], round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    left = max(0, (resized.width - size[0]) // 2)
    top = max(0, (resized.height - size[1]) // 2)
    return resized.crop((left, top, left + size[0], top + size[1]))


def dataset_source_frames(
    paths: tuple[Path, ...], *, fill_canvas: bool = False
) -> list[Image.Image]:
    movies = [read_frames(path) for path in paths]
    frame_count = min(len(movie) for movie in movies)
    if len(movies) == 1:
        transform = cover if fill_canvas else fit
        return [transform(frame, OUTPUT_SIZE) for frame in movies[0][:frame_count]]
    tile_width = (OUTPUT_SIZE[0] - 6) // len(movies)
    result: list[Image.Image] = []
    for index in range(frame_count):
        canvas = Image.new("RGB", OUTPUT_SIZE, (2, 3, 8))
        x = 0
        for movie in movies:
            transform = cover if fill_canvas else fit
            tile = transform(movie[index], (tile_width, OUTPUT_SIZE[1]))
            canvas.paste(tile, (x, 0))
            x += tile_width + 6
        result.append(canvas)
    return result


def smooth_loop(frames: list[Image.Image]) -> list[Image.Image]:
    result: list[Image.Image] = []
    for index, current in enumerate(frames):
        following = frames[(index + 1) % len(frames)]
        for blend_index in range(BLENDS_PER_SOURCE_FRAME):
            amount = blend_index / BLENDS_PER_SOURCE_FRAME
            result.append(Image.blend(current, following, amount))
    return result


def shared_palette(frames: list[Image.Image]) -> Image.Image:
    samples = frames[:: max(1, len(frames) // 20)][:20]
    strip = Image.new("RGB", (192, 108 * len(samples)))
    for index, frame in enumerate(samples):
        strip.paste(frame.resize((192, 108), Image.Resampling.LANCZOS), (0, index * 108))
    return strip.quantize(colors=128, method=Image.Quantize.MEDIANCUT)


def save_gif(frames: list[Image.Image], path: Path) -> None:
    palette = shared_palette(frames)
    indexed = [
        frame.quantize(palette=palette, dither=Image.Dither.NONE)
        for frame in frames
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    indexed[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=indexed[1:],
        duration=FRAME_MS,
        loop=0,
        optimize=True,
        disposal=1,
    )


def combined_loop(dataset_loops: list[list[Image.Image]]) -> list[Image.Image]:
    result: list[Image.Image] = []
    transition_frames = 10
    for index, frames in enumerate(dataset_loops):
        result.extend(frames)
        following = dataset_loops[(index + 1) % len(dataset_loops)][0]
        current = frames[-1]
        result.extend(
            Image.blend(current, following, step / transition_frames)
            for step in range(1, transition_frames + 1)
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "src/celluniverse_napari_app/resources/cell_background",
    )
    args = parser.parse_args()
    loops: list[list[Image.Image]] = []
    for name, paths in DATASETS:
        frames = smooth_loop(dataset_source_frames(paths))
        save_gif(frames, args.output / f"{name}.gif")
        loops.append(smooth_loop(dataset_source_frames(paths, fill_canvas=True)))
        print(f"built {name}: {len(frames)} frames")
    for name, path in GALLERY_SEQUENCES:
        frames = smooth_loop(dataset_source_frames((path,)))
        save_gif(frames, args.output / "gallery" / f"{name}.gif")
        print(f"built gallery/{name}: {len(frames)} frames")
    combined = [
        ImageEnhance.Brightness(frame.filter(ImageFilter.GaussianBlur(4.0))).enhance(0.72)
        for frame in combined_loop(loops)
    ]
    combined_gif = args.output / "all_cells.gif"
    save_gif(combined, combined_gif)
    print(f"built all_cells: {len(combined)} frames")
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if Path(ffmpeg).is_file():
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(combined_gif),
                "-vf",
                "fps=30,format=yuv420p",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                str(args.output / "all_cells.mp4"),
            ],
            check=True,
        )
        print("built all_cells.mp4 hardware playback proxy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
