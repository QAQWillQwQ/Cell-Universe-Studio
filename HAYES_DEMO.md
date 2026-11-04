# Perturb & Residual Cost in Studio

This is a research replay and sequence runner. It leaves the normal G2 detection route and manual annotations unchanged. It does not establish that the current Hayes extension is accurate enough for automatic lineage production.

## Install the prepared build

The prepared signed application is `output/builds/Cell Genesis Studio.app`. Its bundled runtime was tested with a renamed YAML in an unrelated folder on Pos1 f1 and f2. Installation from the automated session was stopped because macOS process inspection (`/bin/ps`) was not permitted; `Dist` was not replaced in that attempt.

Save your annotations and quit all Studio windows, then double-click `Install Latest Studio.command` in this project folder. It calls the existing verified installer, checks that the app is closed, verifies the prepared build, replaces the installed app, preserves unique historical source, and removes obsolete executable copies only after installation succeeds. It refuses to force-close an editor. Launch the application from `Dist` after successful installation.

## Open the recorded Pos1 example

1. In Cell Initializer, find the teal button below Auto Detect.
2. Click **Open saved algorithm demo** and open:
   `/Users/wangyiding/CellUniverse/C++/output/hayes_demo_20261012_verified/manifest.json`.
3. Choose a frame and a cell, or click a cell center in the replay viewer. **Play**, **Back**, **Step**, the event slider and playback speed operate on the actual recorded event sequence.
4. To inspect the final daughter's competing hypotheses, select that daughter; the replay includes its parent's trials in the same transition.
5. In **Costs**, use **Next complete pixel score**, then **Inspect pixel residual**. Switch the diagnostic between the observed region, fitted image, signed residual and absolute residual. Only events with a full region score and verified image bytes can show a validated pixel diagnostic. Sampled trials still display their recorded costs; they are not mislabeled as full volume calculations.

The raw TIFF files remain on T9. The saved trace contains geometry and costs, not another copy of the image sequence. If the TIFF folder moves, use **Locate TIFF folder...**. A mismatching TIFF cannot provide a verified residual reconstruction. Opening a saved run never launches inference.

## Record another sequence

Choose `CellUniverse_Purturb_ResidualCost_20261012.2159.yaml` from the central `C++/config/Yaml_Cell_Illuminate` folder. Select **Demo Mode: Perturb & Residual Cost**, then press Auto Detect. A Hayes YAML also directs Auto Detect to the sequence dialog automatically.

In the dialog, select the TIFF folder, first and last TIFF frame numbers, and a new output folder. For the existing Pos1 case, use 1 through 15. **Run and record** opens a progress dialog; the completed recording then opens in the replay. Cancellation saves an incomplete recording with its status instead of presenting it as a complete run.

The YAML refers to its runtime, native binary and source preset through `celluniverse://` resources with SHA256 identities. Renaming or moving the YAML alone does not change those bindings. The resources must still be installed. This experimental YAML uses the user requested `Purturb` spelling and is separate from the verified G2 presets.

## Read a step correctly

| Display | Meaning |
| --- | --- |
| Gray geometry | Cell in the previous frame |
| Cyan geometry | The proposal being evaluated |
| Purple geometry | State retained locally, without a GT verdict |
| Yellow geometry | A proposal containing two bodies |
| Orange geometry | A hypothesis related to the selected GT finding |
| Red geometry | Final output with a GT mismatch |
| Green geometry | Final output matching the selected GT center and evaluable link criteria; shape overlap is not verified |
| Residual | Mean squared difference between normalized observed voxels and the fitted image |
| Normalized residual | Residual divided by the variance of the same ROI, with a numerical floor |
| Complexity, motion, shape | Explicit additional objective terms; these are not pixel differences |
| Candidate search | Distances to detections and reasons candidates entered or failed the search gate |
| Decision | Alternatives selected or rejected by assignment, including birth and disappearance |

The detail panel also shows the full recorded evidence, fitting levels, voxel count and sampling state. A local decrease in cost is not proof of a division. Costs from different ROIs are not interchangeable. A proposal rejected before evaluation has no residual value.

The fitted image uses the union of the proposed ellipsoids, one fitted inside intensity and one fitted outside intensity. This avoids pretending every cell has the same maximum brightness. It still cannot distinguish every single cell with multiple bright regions from two actual cells.

## What the recording contains

Keep the entire run folder together:

* `manifest.json`: frame locations, coordinate convention, status and hashes.
* `events.jsonl`: every recorded search, perturbation and assignment step in order.
* `lineage.json`: final cells and lineage links.
* `segmentation/`: native brightness detections and native logs for each frame.
* `sources/`: exact source and YAML snapshots used by the run.
* `evaluation/`: post hoc GT comparison, not an input to inference.
* `runtime_verification.json`: repeatability and resource checks for the supplied example.

The complete example has 31,795 events, including 28,476 perturbation proposals. Some proposals fail numerical or ROI bounds before their cost can be evaluated; the trace labels that explicitly. Search uses sampled voxels and then verifies finalists against the full common ROI. The display preserves that distinction.

## Method and current limits

Cell Lumen supplies the initial brightness candidates. This separate runtime optimizes translations, individual principal axis lengths and rotations, then solves candidate ownership for continuation, division, detector merge correction, birth and disappearance. The neural controllers are disabled in its generated run configuration; the original G2 YAML is not edited. No GT is read by inference.

This is a Hayes inspired 3D extension, not an exact reproduction of the published 2D stochastic universe algorithm. Assignment is global within one transition but runs forward frame by frame. It does not yet reconsider earlier decisions using future frames. Search radius and explicit objective weights remain configurable generic assumptions. They are logged rather than claimed to have disappeared.

On Pos1 f1 to f15, 172 known GT cells were scored and 5 Unknown objects excluded. Fixed distance 18 matching gives **1 miss and 13 extra**, compared with **0 miss and 36 extra** for the brightness input. GT ellipsoid matching gives 2 miss and 14 extra; neighbor distance matching also gives 2 miss and 14 extra. Exact division events have 4 correct, 3 false and 2 missed. This is a reduction in extras with a new missed cell, not a successful replacement for G2. It is a development comparison on a familiar sequence, not proof of generalization.

The detailed report and evidence are in the main repository at `C++/docs/reports/Hayes_demo_20261012/RESULTS.md` and the recording's `evaluation` folder. The report distinguishes a false split caused by the residual, an assignment preference caused by birth cost, and a division hypothesis never constructed because of its search radius. These require different fixes.

Replay display now uses Initializer's own sliders, switches, corner icons and
layout host. Shell opacity starts at 0.15 and center size at 5. Shell width starts
at 0.16, the same shared default as ordinary Auto Detect ellipsoid rings. The
separate **Shell width** slider adjusts every replay shell, including GT and
missing cell outlines, without changing geometry, cost or opacity. The left arrow
opens Voxel & Display; the right arrow opens contrast and Gamma. Pavac images
start with the saved Pos0 Gamma (currently 0.3699619771863118), while contrast
comes from that image dataset's saved profile or raw range. Manual changes
persist across frames in the same dataset, without writing over Initializer
preferences. If Pos0 has no saved profile, Gamma defaults to 1.

Shell and center colors can be customized; default trial colors still identify
previous, proposed and retained geometry. Faces and Edges are disabled when the
recording has no triangle mesh. Recorded voxel calibration is shown read only.
The corner tools offer 3D rotation, overlay visibility, exact pixel inspection,
napari controls, full screen and an independent replay window. Pixel inspection
is enabled only for verified full ROI events. Display Gamma and contrast never
change the source TIFF array or the residual reconstruction.

## Finding the first error

The replay now opens with a short event explanation and three tabs: GT errors,
Costs, and Record. Costs keep full precision in tooltips and the recorded JSON;
the normal view explains pixel MSE, its background baseline and penalty terms.
ROI means the fixed 3D region scored for a hypothesis. Curves break between
hypotheses and can be clicked to seek to an actual record. Scores from different
regions are not automatically comparable.

Choose **Compare lineage GT CSV** after opening a recorded run. This is posthoc
comparison: no optimizer or training runs, and source TIFFs, GT and G2 presets
are untouched. A previous evaluation's GT is automatically reused only when
its GT and lineage hashes still match. The three selectable criteria match the
sealed Pos1 evaluator, including saved voxel calibration, one-to-one matching,
Unknown exclusions and unresolved GT identity gaps. Green validates centers
and evaluable links; it does not claim exact shape overlap.

The error list is chronological. **First error**, **Related trials**, and
**Final decision** navigate to the recorded evidence. A missing prediction
shows its annotated ellipsoid location. Same-branch downstream errors are
listed as possible propagation, not proven causality. The native candidate
baseline is scored from the exact hashed detections consumed by this run.
Rejected global alternatives cannot replace the selected decision in the
navigation index. Some failures have no linked perturbation, especially absent
candidates; the UI states that instead of inventing one.

Red means a final GT mismatch, orange a related hypothesis worth reviewing,
yellow a two-body proposal, cyan another proposal, gray the previous state,
and purple a retained state without a GT verdict. **Show GT checked final
output** switches from native context to retrospective final output. Turn it
off to focus on intermediate trials. Custom display colors are suppressed
while GT review is active so they cannot hide these meanings.

Clicking a candidate center resolves its persistent track. **Play cell history**
keeps that cell selected across frames. A selection containing only an
initialization record explains why no animation exists; it no longer starts an
empty playback. The Pos1 candidate d0001_0008 resolves to cell_00009 and 1,151
recorded events. The f4 missing daughter links to accepted decision 4135.

Validation includes synthetic failure cases, all three modes against the sealed
Pos1 report, frame and cell navigation using real napari layers, and headless
layout inspection. GPU rendering still requires on-device visual acceptance.

## Playback responsiveness

Unchanged trial geometry and the same frame's final GT shells are reused.
Appearance updates no longer rebuild GT geometry or repeatedly set the raw
image colormap. Previously, each trial rebuilt both GT shape layers twice.
In a CPU profile of the same 24 Pos1 f4 events, with GT output shown, median
step time decreased from 405 ms to 15 ms; maximum from 1306 ms to 37 ms.
This measurement used real recorded geometry, a small placeholder volume,
and napari's layer model without a GPU canvas. It is not a GPU frame rate claim.

Playback schedules one next step only after the current draw finishes. A slow
frame cannot build a queue of catch-up steps. Pause invalidates playback intent,
so an already delivered timeout does not advance again. Choosing an error pauses
first, applies its frame and cell selection together, then draws the target once.
The view stays paused for inspection. Fast slider movements keep only the latest
requested location. An older TIFF load cannot overwrite a newer selection.
These changes affect replay only, not saved event order or inference results.

## Diagnostics workspace

The Diagnostics navigation tab hosts the saved algorithm replay. The Initializer's
Open saved algorithm demo button opens that same page. Blue outlines show current
Cell Lumen input, purple outlines show saved final output, and teal outlines show
locally retained trial state. Gray previous-frame geometry is hidden by default.
Input, final output and previous-frame overlays have separate visibility controls.
GT assessment colors are a separate view: matching a center does not validate shape.

Opening a replay searches the matching acquisition's annotation folder in a worker.
Only lineage references covering every replay frame are eligible; predicted CSVs
are excluded. The explicitly requested Pos1 NeedsReview file remains provisional,
and its discrepancies require human confirmation. Each selected finding shows the
matching criterion, available center distance, incoming lineage links and recorded
final decision. This is posthoc comparison, never GT-guided inference.

Decision-only archives display their scope and missing perturbation history above
the viewer. They must not be interpreted as a reconstruction of unrecorded trials.
Historical event ROI identity includes frame, cell and hypothesis; the fixed ROI
consistency check still rejects changes within one cell's hypothesis.

The Saved replays selector lists dataset, frame range, recording type and completion
status. Selecting a row pauses playback before loading its manifest asynchronously.
The central pointer catalog is
`/Volumes/T9/🦠Cell Universe/🟣Output/1️⃣🧪Experiment🔬/Algorithm_Replays/catalog.json`
(`CELL_UNIVERSE_REPLAY_CATALOG` can override it). Its schema is
`celluniverse_replay_catalog_v1` with `entries` containing `manifest_path`, `dataset`,
`frame_start`, `frame_end`, `replay_scope`, `status`, and optional `label`.
Only this bounded index and the most recent 20 opened replays are listed; original
event files are never duplicated. Refresh list reloads the catalog. A successful
Run sequence opens its generated manifest and remembers it automatically.
