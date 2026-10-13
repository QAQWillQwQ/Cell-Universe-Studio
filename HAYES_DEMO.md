# Perturb & Residual Cost in Studio

This is a research replay and sequence runner. It leaves the normal G2 detection route and manual annotations unchanged. It does not establish that the current Hayes extension is accurate enough for automatic lineage production.

## Install the prepared build

The prepared signed application is `output/builds/Cell Genesis Studio.app`. Its bundled runtime was tested with a renamed YAML in an unrelated folder on Pos1 f1 and f2. Installation from the automated session was stopped because macOS process inspection (`/bin/ps`) was not permitted; `Dist` was not replaced in that attempt.

Save your annotations and quit all Studio windows, then double-click `Install Latest Studio.command` in this project folder. It calls the existing verified installer, checks that the app is closed, verifies the prepared build, replaces the installed app, preserves unique historical source, and removes obsolete executable copies only after installation succeeds. It refuses to force-close an editor. Launch the application from `Dist` after successful installation.

## Open the recorded Pos1 example

1. In Cell Initializer, open the arrow joined to the purple Auto Detect button.
2. Choose **Open saved Hayes demo...** and open:
   `/Users/wangyiding/CellUniverse/C++/output/hayes_demo_20261012_verified/manifest.json`.
3. Choose a frame and a cell, or click a cell center in the replay viewer. **Play**, **Back**, **Step**, the event slider and playback speed operate on the actual recorded event sequence.
4. To inspect the final daughter's competing hypotheses, select that daughter; the replay includes its parent's trials in the same transition.
5. Use **Next full ROI**, then **Inspect pixel residual**. Switch the diagnostic between the observed ROI, fitted image, signed residual and absolute residual. Only events with a full ROI score and verified image bytes can show a validated pixel diagnostic. Sampled trials still display their recorded costs; they are not mislabeled as full volume calculations.

The raw TIFF files remain on T9. The saved trace contains geometry and costs, not another copy of the image sequence. If the TIFF folder moves, use **Locate TIFF folder...**. A mismatching TIFF cannot provide a verified residual reconstruction. Opening a saved run never launches inference.

## Record another sequence

Choose `CellUniverse_Purturb_ResidualCost_20261012.2159.yaml` from the central `C++/config/Yaml_Cell_Illuminate` folder. Select **Demo Mode: Perturb & Residual Cost**, then press Auto Detect. A Hayes YAML also directs Auto Detect to the sequence dialog automatically.

In the dialog, select the TIFF folder, first and last TIFF frame numbers, and a new output folder. For the existing Pos1 case, use 1 through 15. **Run and record** opens a progress dialog; the completed recording then opens in the replay. Cancellation saves an incomplete recording with its status instead of presenting it as a complete run.

The YAML refers to its runtime, native binary and source preset through `celluniverse://` resources with SHA256 identities. Renaming or moving the YAML alone does not change those bindings. The resources must still be installed. This experimental YAML uses the user requested `Purturb` spelling and is separate from the verified G2 presets.

## Read a step correctly

| Display | Meaning |
| --- | --- |
| Cyan geometry | Cell in the previous frame |
| Orange geometry | The proposal being evaluated |
| Green geometry | State retained locally; a decision event records the final assignment |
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
layout host. Shell opacity starts at 0.15 and center size at 5. The left arrow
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
