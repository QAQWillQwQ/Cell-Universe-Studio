from __future__ import annotations

from pathlib import Path

import numpy as np

from .colors import ERROR_COLOR, GT_COLOR, frame_color_plan
from .geometry import cell_center_zyx, make_all_rings
from .io import CellSequenceReader, load_tif, read_cells, read_gt, resolve_frame_tif


def install_review_cell_tools(viewer, sequence, cells_csv, frame, colors):
    """Attach the shared actions to a standalone viewer's canvas and lifetime."""
    from qtpy import QtCore, QtWidgets
    from ..ui.cell_view_tools import CellViewTools
    from ..tracking.cell_identity import node_id, root_id
    from ..tracking.lineage import color_for_key

    qt_viewer = viewer.window.qt_viewer
    host = qt_viewer.canvas.native

    def state():
        centers = viewer.layers["prediction centers"] if "prediction centers" in viewer.layers else None
        size = float(np.max(centers.size)) if centers is not None and len(centers.data) else 3.0
        return {"frames": sequence.read(cells_csv), "current_frame": frame,
                "scale": tuple(centers.scale[-3:]) if centers is not None else (1., 1., 1.),
                "center_size": size, "centers_visible": centers is not None and centers.visible,
                "color_for_cell": lambda cell: colors.get(cell.name,
                    color_for_key(root_id(cell) or node_id(cell) or cell.name)),
                "source_key": str(Path(cells_csv).resolve())}

    tools = CellViewTools(host, state)
    row = QtWidgets.QWidget(host)
    layout = QtWidgets.QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    layout.addWidget(tools.numbers_button)
    layout.addWidget(tools.history_button)
    row.adjustSize()

    class OverlayLifetime(QtCore.QObject):
        def __init__(self):
            super().__init__(host)
            self.connections = []
            self.closed = False
            host.installEventFilter(self)
            qt_viewer.window().installEventFilter(self)
            if "prediction centers" in viewer.layers:
                events = viewer.layers["prediction centers"].events
                for field in ("visible", "size", "scale"):
                    emitter = getattr(events, field, None)
                    if emitter is not None:
                        callback = lambda event: tools.refresh()
                        emitter.connect(callback)
                        self.connections.append((emitter, callback))

        def position(self):
            row.move(max(8, host.width() - row.width() - 10), 10)
            row.raise_()

        def close(self):
            if self.closed:
                return
            self.closed = True
            for emitter, callback in self.connections:
                emitter.disconnect(callback)
            self.connections.clear()
            tools.close()

        def eventFilter(self, watched, event):
            if event.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Show):
                self.position()
            elif event.type() == QtCore.QEvent.Close:
                self.close()
            return False

    lifetime = OverlayLifetime()
    # Viewer retention keeps callbacks alive until its Qt window closes.
    viewer._cell_view_tools = tools
    viewer._cell_view_lifetime = lifetime
    viewer._cell_view_toolbar = row
    row.show()
    lifetime.position()
    tools.refresh(viewer)
    return tools


def open_review_viewer(
    frame: int,
    cells_csv: Path,
    gt_csv: Path | None = None,
    run_dir: Path | None = None,
    real_tif: Path | None = None,
    synth_tif: Path | None = None,
):
    import napari

    if run_dir is not None:
        real_tif = real_tif or resolve_frame_tif(run_dir, frame, "real")
        synth_tif = synth_tif or resolve_frame_tif(run_dir, frame, "synth")

    sequence = CellSequenceReader()
    # Auxiliary history validation must not change the original scene's CSV
    # handling (including its missing-file error and per-frame filtering).
    cells = read_cells(cells_csv, frame)
    gt = read_gt(gt_csv, frame) if gt_csv is not None else []
    colors, missing_labels, _, extra_names = frame_color_plan(cells, gt, frame)

    viewer = napari.Viewer(title=f"f{frame} CellUniverse review", ndisplay=3)
    from ..ui.camera_gesture import install_camera_gesture_guard
    install_camera_gesture_guard(viewer.window.qt_viewer.canvas)
    if real_tif is not None and real_tif.is_file():
        viewer.add_image(load_tif(real_tif), name=f"{frame}_real", colormap="gray", opacity=1.0)
    if synth_tif is not None and synth_tif.is_file():
        viewer.add_image(load_tif(synth_tif), name=f"{frame}_synth", colormap="cyan", opacity=0.22)

    rings, owners = make_all_rings(cells, segments=72, rings_per_axis=2, radius_scale=1.0)
    if rings:
        viewer.add_shapes(
            rings,
            shape_type="path",
            name="prediction ellipsoid outlines",
            edge_color=[colors.get(owner, (0.0, 0.9, 0.2, 0.70)) for owner in owners],
            edge_width=0.16,
            opacity=1.0,
        )

    pred_points = np.asarray([cell_center_zyx(cell) for cell in cells], dtype=float)
    if len(pred_points):
        viewer.add_points(
            pred_points,
            name="prediction centers",
            size=3.0,
            face_color=[colors.get(cell.name, (0.0, 0.9, 0.2, 0.70)) for cell in cells],
            border_color=[ERROR_COLOR if cell.name in extra_names else (0.05, 0.05, 0.05, 0.65) for cell in cells],
            border_width=0.15,
            out_of_slice_display=True,
        )

    gt_points = np.asarray([[row.z, row.y, row.x] for row in gt], dtype=float)
    if len(gt_points):
        viewer.add_points(
            gt_points,
            name="fixed GT centers",
            size=3.2,
            symbol="square",
            face_color=[ERROR_COLOR if row.label_id in missing_labels else GT_COLOR for row in gt],
            border_color=(0.0, 0.0, 0.0, 0.35),
            border_width=0.2,
            out_of_slice_display=True,
        )

    install_review_cell_tools(viewer, sequence, cells_csv, frame, colors)
    return viewer
