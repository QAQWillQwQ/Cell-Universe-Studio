# Cell Initializer and synchronized 3D review

This directory owns the editable 3D workspace. Start with
[`InitialStateBuilder` in `initial_state_tool.py`](initial_state_tool.py) for
Cell Initializer behavior, or
[`SynchronizedReviewWindow` in `synced_review.py`](synced_review.py) for the
two-view review UI. Lineage Creator reuses this editor through
`tracking/lineage_creator.py::LineageWorkspaceEditor`.

## Find an operation

`initial_state_tool.py` is still large. These symbol names are stable search
targets; the table is not a recommendation to copy their logic elsewhere.

| What you need to change | Starting symbol in `initial_state_tool.py` | Related implementation or tests |
| --- | --- | --- |
| Open a TIFF folder or a Gallery dataset | `load_tiff_folder`, `open_gallery_dataset`, `load_tiff_paths` | `datasets/dataset_gallery.py`; `test_gallery_sync_entry.py` |
| Sort TIFF frames, reject derived crops, map displayed frame numbers | `select_tiff_sequence_paths`, `infer_tiff_frame_number` | `ui/sequence_controls.py::SequenceTimelineSlider`; `sequence_recovery.py`; `test_sequence_identity.py` |
| Read calibration or interpret CSV coordinates | `resolve_tiff_voxel_size`, `result_cells_from_csv_for_sequence` | `test_annotation_coordinates.py`, `test_ellipsoid_calibration.py` |
| Cache a volume or preview, move to another frame, play a sequence | `TiffSequenceStore`, `set_sequence_index`, `_accept_loaded_sequence_frame`, `toggle_sequence_playback` | `test_tiff_sequence.py`, `test_replay_responsiveness.py` |
| Import GT and keep edits separate from algorithm results | `load_gallery_result_cells_csv`, `_switch_editing_source`, `_store_sequence_editable_cells` | `test_annotation_working_separation.py`, `test_gt_working_provenance.py` |
| Select a cell, clear selection or handle editor keys | `selected_cell`, `_handle_edit_key` | `test_initializer_explicit_selection.py`, `test_initializer_shortcuts.py` |
| Drag a selected center, resize or rotate an ellipsoid | `axis_handle_drag.py::AxisHandleDrag`, `handle_gesture.py::HandleGesture`; editor `_on_control_layer_drag` | `test_axis_handle_drag.py`, `test_axis_handle_release.py`, `test_handle_gesture.py`, `test_3d_edit_performance.py` |
| Change shell/face/edge/center display and defaults | `_configure_display_value_default`, `_save_display_value_default`, `update_napari_edit_layers` | `test_display_value_defaults.py`, `test_overlay_rendering_controls.py` |
| Repair lineage from two views | `synced_review_link`, `_apply_review_lineage_edit`, `undo_synced_review_link` | `tracking/manual_lineage.py`; `test_imported_lineage_repair.py`, `test_manual_lineage.py` |
| Persist and restore unsaved work | `_initializer_recovery_payload`, `_flush_initializer_recovery_draft`, `_restore_initializer_recovery` | `sequence_recovery.py`; `test_sequence_identity.py`, `test_lineage_creator.py` |
| Save a frame, save connected lineage, overwrite and rename | `save_multi_frame_gt`, `save_synced_review_csv`, `_save_independent_gt_frame`, `_overwrite_multi_frame_source` | `annotations/gt_save_transaction.py`; `test_independent_frame_save.py`, `test_lineage_component_save.py`, `test_synced_lineage_save.py` |
| Show the save dialog or handle Command/Ctrl+S | `show_save_confirmation`, `save_csv` | `annotations/csv_save_confirmation.py`; `test_csv_save_confirmation.py`, `test_initializer_shortcuts.py` |
| Application close and pending algorithm results | `prepare_for_application_close`, `_confirm_workspace_replacement` | `app/local_app.py`; preserve recovery and user confirmation semantics |

Test filenames are relative to the repository's `tests/` directory. The package
paths in the last column are relative to `src/celluniverse_napari_app/`.

Round ellipsoid contours are built by `core/contour_tubes.py`. The editor owns
the shared Line Width value; synchronized and comparison viewers use the same
physical-space tube construction. Keep selected and background rings identical
in count and thickness.

## State that must stay consistent

- **Dataset index and displayed frame are different values.** Index `0` means
  the first selected TIFF; its filename may say frame `1`, `0` or another
  number. Match GT to the actual TIFF identity. Do not repair a mismatch by
  adding one to every frame.
- **Working cells and imported GT are distinct editable sources.** Switching
  their view must preserve both sets of edits. Source CSV row information is
  needed to preserve metadata on export.
- **One visible frame is not the whole lineage.** A link edit can change later
  descendants. Use the existing lineage operation and validation; do not alter
  only the two panes or only their colors.
- **Saving and recovery serve different purposes.** A recovery checkpoint
  protects unfinished edits; it does not make an output CSV verified GT.
  Save through the existing file transaction, then mark the corresponding
  editor state saved. Do not clear a recovery draft before a successful write.
- **Asynchronous frames may arrive out of order.** The generation/index checks
  around frame acceptance prevent an older request from replacing a newer
  view. Preserve those checks when separating frame loading from the widget.
- **A drag keeps its input owner until release.** If Napari receives the press,
  it must also receive the moves and release so its Points mover can finish.
  `AxisHandleDrag.observe_event` handles interruption before modal filters and
  clears suspended movers only on the internal handle layer. Normal native
  release lets Napari remove its own generators. Test both Qt and Napari in the
  same event chain, including ordinary mouse motion after release.
- **Axis rotation follows the current camera plane.** Read screen right/up from
  the rendered camera transform, then turn about their normal by the pointer's
  angle around the projected cell center. Do not reconstruct tip depth from a
  virtual sphere; that tilts cells into the screen and limits long drags. Apply
  the change to the press snapshot in calibrated XYZ, retaining center/radii.
  `test_camera_plane_rotation.py` checks pointer direction and rigid geometry;
  `test_camera_render_basis.py` checks the real rendered camera, roll and flips.

## Files and boundaries

- [Shared UI controls](../ui/README.md) own display sliders, playback buttons,
  timeline painting, collapsible sections and viewer action buttons. The editor
  connects their signals to operations. Change a widget in its `ui` module;
  existing imports through `initial_state_tool.py` remain compatibility exports.
- [`synced_review.py`](synced_review.py) owns two-view composition, synchronized
  cameras, review picking and view caches. It delegates changes and saving to
  its editor. `ReviewPane` is the individual 3D pane.
- [`sequence_recovery.py`](sequence_recovery.py) remaps stored draft positions
  to exact TIFF paths when a selected sequence changes. It refuses to discard
  edits attached to an excluded TIFF.
- [`initial_state_tool.py`](initial_state_tool.py) currently owns the central
  widget and several reusable helpers. See the extraction order in
  [ARCHITECTURE.md](../../../ARCHITECTURE.md) before splitting it. New
  independent controls or calculations should have a named module rather than
  expanding this file by default.

The root package's `initial_state_tool.py` is only a compatibility import. Edit
the implementation here, not that wrapper.
