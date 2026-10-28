from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets

from celluniverse_napari_app.datasets.dataset_gallery import DatasetGlassTitle
from celluniverse_napari_app.ui.native_glass import GLASS_DISABLE_ENV, glass_effects_enabled


def _max_rss_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def _render_frames(
    app: QtWidgets.QApplication,
    source: QtWidgets.QLabel,
    title: DatasetGlassTitle,
    canvas: QtGui.QPixmap,
    output: QtGui.QPixmap,
    frames: int,
) -> dict[str, float]:
    process_start = time.process_time()
    wall_start = time.perf_counter()
    for frame in range(frames):
        canvas.fill(QtGui.QColor(77, 0, 91))
        painter = QtGui.QPainter(canvas)
        painter.setPen(QtCore.Qt.NoPen)
        for index in range(9):
            x = 45 + ((frame * (index + 2) + index * 83) % 820)
            y = 80 + ((frame * (index + 1) + index * 47) % 360)
            painter.setBrush(QtGui.QColor(0, 215, 153, 230))
            painter.drawEllipse(x, y, 52, 38)
        painter.end()
        source.setPixmap(canvas)
        title.refresh_backdrop()
        output.fill(QtCore.Qt.transparent)
        title.render(output)
    app.processEvents()
    return {
        "wall_ms_per_frame": (time.perf_counter() - wall_start) * 1000.0 / frames,
        "cpu_ms_per_frame": (time.process_time() - process_start) * 1000.0 / frames,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure deterministic CPU cost of live Gallery title glass."
    )
    parser.add_argument("--frames", type=int, default=360)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run glass off and on in same process and report measured overhead.",
    )
    args = parser.parse_args()
    frames = max(30, int(args.frames))

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    host = QtWidgets.QWidget()
    host.resize(960, 540)
    source = QtWidgets.QLabel(host)
    source.setGeometry(0, 0, 960, 540)
    title = DatasetGlassTitle("Simulated nuclei HL60 cells stained with Hoechst", host)
    title.setGeometry(28, 28, 560, 64)
    title.bind_backdrop(source)
    host.show()
    app.processEvents()

    canvas = QtGui.QPixmap(960, 540)
    output = QtGui.QPixmap(title.size())
    if args.compare:
        original_disable = os.environ.get(GLASS_DISABLE_ENV)
        results: dict[str, dict[str, float]] = {}
        for name, disabled in (("off", True), ("on", False)):
            if disabled:
                os.environ[GLASS_DISABLE_ENV] = "1"
            else:
                os.environ.pop(GLASS_DISABLE_ENV, None)
            _render_frames(app, source, title, canvas, output, 30)
            results[name] = _render_frames(
                app, source, title, canvas, output, frames
            )
            results[name]["max_rss_mb"] = _max_rss_mb()
        if original_disable is None:
            os.environ.pop(GLASS_DISABLE_ENV, None)
        else:
            os.environ[GLASS_DISABLE_ENV] = original_disable
        print(
            json.dumps(
                {
                    "frames_per_mode": frames,
                    "glass_off": results["off"],
                    "glass_on": results["on"],
                    "overhead": {
                        key: results["on"][key] - results["off"][key]
                        for key in results["on"]
                    },
                },
                sort_keys=True,
            )
        )
        host.close()
        return 0

    result = _render_frames(app, source, title, canvas, output, frames)
    print(
        json.dumps(
            {
                "glass_enabled": glass_effects_enabled(),
                "frames": frames,
                **result,
                "max_rss_mb": _max_rss_mb(),
            },
            sort_keys=True,
        )
    )
    host.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
