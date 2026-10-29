# Lineage creation and correction

This feature links already described cells across frames. It is separate from
Cell Lumen, which detects 3D cells in an image. A generated lineage remains a
proposal for human review; it is not automatically verified ground truth.

## Follow the visible workflow

| User operation | Owner and useful symbols | Related tests in `tests/` |
| --- | --- | --- |
| Choose GT CSVs and check contiguous frames | [`lineage_selection.py`](lineage_selection.py): `inspect_csv_selection`, `assert_selection_unchanged` | `test_lineage_selection.py` |
| Find the corresponding TIFF sequence | [`lineage_selection.py`](lineage_selection.py): `resolve_tiffs` | `test_lineage_selection.py`, `test_lineage_creator_workflow.py` |
| Generate from the independent page | [`lineage_creator.py`](lineage_creator.py): `LineageCreatorPage.generate_lineage`, `_prepare_generation` | `test_lineage_creator.py`, `test_lineage_creator_workflow.py` |
| Run generation in a worker and report progress | [`auto_lineage_dialog.py`](auto_lineage_dialog.py): `_LineageJob`; `lineage_creator.py`: `_BuildProgress` | `test_auto_lineage_dialog.py` |
| Score connections while retaining supplied geometry | [`fixed_geometry_lineage.py`](fixed_geometry_lineage.py): `FixedLineageOptions`, `propose_lineage` | `test_fixed_geometry_lineage.py` |
| Understand motion and appearance evidence | [`_lineage_predictive.py`](_lineage_predictive.py); [`auto_lineage_evidence.py`](auto_lineage_evidence.py): `measure_bridge_valley` | `test_auto_lineage_evidence.py`, `test_fixed_geometry_lineage.py` |
| Read CSV geometry and preserve original fields on export | [`auto_lineage_io.py`](auto_lineage_io.py): `load_selection`, `export_proposal`, `candidate_filename` | `test_auto_lineage_io.py` |
| Open the two-view review automatically | [`lineage_creator.py`](lineage_creator.py): `accept_candidate`, `open_pair_review` | `test_lineage_creator_workflow.py`; `editor/synced_review.py` |
| Relink, replace a conflicting link or detach a branch | [`manual_lineage.py`](manual_lineage.py): `link_cells`, `replace_link_cells`, `detach_branch` | `test_manual_lineage.py`, `test_imported_lineage_repair.py` |
| Keep descendants, family colors and graph consistency correct | [`manual_lineage.py`](manual_lineage.py): `validate_lineage`, `_inherit_founder_color`, `_commit` | `test_manual_lineage.py`, `test_prediction_family_colors.py` |
| Restore the page's unfinished session or save reviewed edits | [`lineage_creator.py`](lineage_creator.py): `_checkpoint`, `restore_session`, `LineageWorkspaceEditor` | `test_lineage_creator_save.py`; the [editor guide](../editor/README.md) covers CSV save transactions |

`auto_lineage.py` retains the configurable geometric proposal engine and shared
proposal/result types. `fixed_geometry_lineage.py` is the fixed-geometry
inference implementation used by the current job. These are distinct
implementations; do not infer the active engine from the more general filename
alone. Check `_LineageJob.run` before changing the generation path.

## Contracts for changes

1. The trusted prefix is explicit. Do not rewrite it when extending a lineage.
   Reject gaps and ambiguous input versions; do not invent missing frames.
2. Keep cell geometry from the selected GT unless the user edits it in the 3D
   editor. Generating connections is not permission to redetect or move cells.
3. A manual edit is a graph transaction across the loaded history. Validate the
   proposed result before committing it. One child cannot have two mothers;
   a mother cannot persist at or after the birth of its daughters.
4. Family identity and family color follow the root. An edit must update
   affected descendants and refresh the views together. Frame-specific labels
   such as daughter pairing are not a replacement for the lineage graph.
5. Keep source hashes and original CSV values through selection and export.
   Changed source files require reloading. Proposals, review receipts and
   recovery files are different artifacts; retain that distinction.

The numerical engines accept cell-like objects and callback inputs. Keep Qt
page/widget work in `lineage_creator.py` and `auto_lineage_dialog.py`; adding a
scoring method must not require changing the review window. Editable cells and
save/recovery remain owned by `editor`, so both Cell Initializer and Lineage
Creator use the same operations.
