"""A derived TIFF must not create a second timepoint or shift restored GT."""
import copy
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CELL_GENESIS_USE_TMP_NAPARI_DIRS", "1")

import numpy as np
import pytest
import tifffile
from qtpy import QtCore, QtTest, QtWidgets
from celluniverse_napari_app.editor.initial_state_tool import (
    InitialStateBuilder, discover_tiff_sequence, select_tiff_sequence_paths,
    result_cells_from_csv_for_sequence,
)
from napari.components import ViewerModel
from celluniverse_napari_app.editor.sequence_recovery import remap_recovery_sequence


def test_original_wins_over_its_crop_and_numbering_is_not_compacted():
    files = list(map(Path, ["SPIMA_t001_left_half.tif", "SPIMA_t003.tif", "SPIMA_t001.tif"]))
    assert select_tiff_sequence_paths(files) == [Path("SPIMA_t001.tif"), Path("SPIMA_t003.tif")]
    assert select_tiff_sequence_paths(files[:1]) == files[:1]  # Explicit crop only is usable.


@pytest.mark.parametrize("names", [
    ["sample_t001_ch1.tif", "sample_t001_ch2.tif"],
    ["SPIMA_t001.tif", "other_t001.tif"],
    ["t001.tif", "t001.tiff"],
])
def test_ambiguous_channels_or_acquisitions_are_not_silently_chosen(names):
    with pytest.raises(ValueError, match="Multiple TIFF files represent frame 1"):
        select_tiff_sequence_paths(list(map(Path, names)))


def test_recovery_remaps_by_source_path_without_mutating_the_saved_draft():
    old = list(map(Path, ["t001.tif", "t001_left_half.tif", "t002.tif", "t003.tif"]))
    chosen = select_tiff_sequence_paths(old)
    cell = {"name": "edited", "x": 8.25}
    payload = {"volume_paths": list(map(str, old)), "current_volume_index": 2,
        "cells": [cell], "working_cells_by_index": {"1": [], "2": [cell]},
        "sequence_cells_by_index": {"0": [{"name": "mother"}], "3": [{"name": "daughter"}]},
        "working_saved_fingerprints": {"2": "[]"}, "sequence_selected_by_index": {"3": -1},
        "gt_link_edges": [[2, 3]], "promoted_working_indices": [2],
        "empty_gt_source_frames": {"empty.csv": 3}}
    before = copy.deepcopy(payload)
    fixed = remap_recovery_sequence(payload, old, chosen)
    assert payload == before
    assert fixed["current_volume_index"] == 1
    assert fixed["working_cells_by_index"]["1"] == [cell]
    assert fixed["sequence_cells_by_index"]["2"] == [{"name": "daughter"}]
    assert fixed["gt_link_edges"] == [[1, 2]]
    assert fixed["empty_gt_source_frames"] == {"empty.csv": 2}
    assert fixed["promoted_working_indices"] == [1]


def test_crop_edits_are_preserved_instead_of_transferred_to_original():
    paths = list(map(Path, ["t001.tif", "t001_left_half.tif"]))
    payload = {"current_volume_index": 0, "working_cells_by_index": {"1": [{"x": 2}]}}
    before = copy.deepcopy(payload)
    with pytest.raises(ValueError, match="original recovery copy is preserved"):
        remap_recovery_sequence(payload, paths, select_tiff_sequence_paths(paths))
    assert payload == before


def test_right_arrow_advances_to_next_real_frame_with_its_gt():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for name, value in [("SPIMA_t001.tif", 11), ("SPIMA_t001_left_half.tif", 99),
                            ("SPIMA_t002.tif", 22), ("SPIMA_t003.tif", 33)]:
            tifffile.imwrite(root / name, np.full((3, 8, 9), value, dtype=np.uint16), photometric="minisblack")
        paths = discover_tiff_sequence(root)
        assert [p.name for p in paths] == [f"SPIMA_t00{i}.tif" for i in (1, 2, 3)]
        csv = root / "gt.csv"
        csv.write_text("file,name,x,y,z,aRadius,bRadius,cRadius,lineageColor\n" + "".join(
            f"SPIMA_t00{i}.tif,cell{i},4,4,1,2,2,1,#00FF00\n" for i in (1, 2, 3)))
        with patch.dict(os.environ, {"CELL_GENESIS_RECOVERY_DIR": str(root / "recovery")}):
            e = InitialStateBuilder(settings=QtCore.QSettings(str(root / "settings.ini"), QtCore.QSettings.IniFormat))
            e._recovery_prompt_handled = True
            e.open_napari_adjuster = lambda: None
            try:
                # The prepared Gallery path must be guarded just like folder discovery.
                e.load_tiff_paths(list(root.glob("*.tif")), source_path=root, paths_prevalidated=True)
                e.napari_viewer = ViewerModel(ndisplay=3)
                e._sync_napari_volume(force=True)
                e.load_gallery_result_cells_csv(csv)
                for index, (frame, value) in enumerate([(1, 11), (2, 22), (3, 33)]):
                    if index:
                        QtTest.QTest.keyClick(e.sequence_slider, QtCore.Qt.Key_Right)
                    deadline = time.monotonic() + 3
                    while e._loaded_volume_index != index and time.monotonic() < deadline:
                        app.processEvents()
                    assert e.current_volume_index == index
                    assert e.sequence_slider.displayed_frame_number() == frame
                    assert e.napari_viewer.dims.current_step[0] == index
                    assert [cell.name for cell in e.cells] == [f"cell{frame}"]
                    assert e.cells[0].lineage_color_rgb == (0., 1., 0.)
                    assert np.all(e.volume == value)
                csv.write_text("file,name,x,y,z,aRadius,bRadius,cRadius\nSPIMA_t001_left_half.tif,crop,4,4,1,2,2,1\n")
                with pytest.raises(ValueError, match="derived TIFF variant"):
                    result_cells_from_csv_for_sequence(csv, paths, 1.)
            finally:
                e._close_approved = True
                e.close()
                e.deleteLater()
                app.processEvents()
