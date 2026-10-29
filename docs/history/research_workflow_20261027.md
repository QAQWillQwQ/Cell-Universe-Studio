# Archived research and interface notes (2026-10-27)

This is the preserved former README, kept for provenance. Commands, paths,
startup descriptions and disabled experimental pages below may be obsolete.
Use the [current README](../../README.md) and [User Guide](../USER_GUIDE.md)
for supported setup and daily work. It is not a release acceptance record.

---

# Cell Universe Studio

This package provides a local Python desktop app for CellUniverse manual initial cell setup, 3D review, and video export.

For the current single repository setup, resource verification and macOS/Windows limitations, see [STANDALONE.md](../../STANDALONE.md). Older paths below describe the original local research workflow.

New users can start with [portable datasets and GT references](../../PORTABILITY.md).
Private TIFF images are chosen in Dataset Gallery; the reference CSV snapshot
ships inside Studio, including clearly marked unfinished work. No second
repository is needed for those references or the bundled algorithm.

Auto Detect dispatch, model migration and store release boundaries are documented
in [ARCHITECTURE.md](../../ARCHITECTURE.md). Historical experiments and the reusable
packaged detection probe are in [DEVELOPMENT_OUTPUT.md](../../DEVELOPMENT_OUTPUT.md).

## Code navigation

Source is organized by feature under `src/celluniverse_napari_app`. Start with
the [application and navigation](../../src/celluniverse_napari_app/app/local_app.py),
[Cell Initializer](../../src/celluniverse_napari_app/editor/initial_state_tool.py),
[synchronized review](../../src/celluniverse_napari_app/editor/synced_review.py),
[Lineage Creator](../../src/celluniverse_napari_app/tracking/lineage_creator.py), or
[Dataset Gallery](../../src/celluniverse_napari_app/datasets/dataset_gallery.py).
The [14-package source map and import rules](../../ARCHITECTURE.md#find-the-code-by-feature)
explain where shared UI, annotations, algorithms, startup, runtime and validation
code belong.

New internal imports use the feature paths. Six root compatibility modules keep
existing commands and callers usable; resources remain at the package root and
are located through [_locations.py](../../src/celluniverse_napari_app/_locations.py).
The editor's large implementation has been relocated as one behavior unit;
splitting its editing state into smaller parts needs separate verification.
This layout is a maintenance change, not store certification. Existing user data,
settings and recovery identities remain compatible.

Main goals:

- Load CellUniverse `cells.csv`, real tif, synth tif, and fixed GT in one place.
- Show prediction centers, GT centers, and ellipsoid wire outlines with a small number of Napari layers.
- Embed the local inTRACKtive WebGL viewer for fast GPU point cloud and lineage track review.
- Keep all prediction outlines in one Napari Shapes layer with per shape colors, instead of many color layers.
- Export separate overlay files only for quick 2D or slice review without changing the original algorithm outputs.
- Provide a base for MP4 and GIF export.

Historical research validation notes (not first-run requirements):

- The developing embryo reference and delayed split change record are retained
  in the bundled CSV snapshot under `C.elegan_Developing_Embryo/ground_truth`.
  Choose the reference appropriate to the loaded images, not an author's path.
- Do not mark frame 173 as verified until the suspected delayed split case is visually checked.

## Native action buttons

The Auto Detect, config dropdown, Clean Auto Detect and saved algorithm demo
buttons use a native Qt adaptation of Marcelo Dolza's
[Uiverse Join Button](https://uiverse.io/marcelodolza/stupid-vampirebat-24).
Purple, cyan and amber keep detection, replay and cleanup visually distinct.
Hover and press effects run for at most 850 ms; idle, disabled and hidden buttons
have no animation timer. No browser or volume refresh is used. Set
`CELL_GENESIS_REDUCE_MOTION=1` before launch for static buttons.
The original MIT notice ships in `resources/notices/UiverseJoinButton.txt`.

ON/OFF display switches use reglobby's holographic design: blue OFF, green ON,
a luminous core, recessed track and a scan highlight. Click, Space and dragging
all keep native toggle behavior. Transitions last 360 ms; there are no continuous
idle animations or graphics effects on the 3D canvas. The same reduced motion
environment setting disables switch motion. The design notice ships beside the
button notice as `UiverseHolographicToggle.txt`.

## Loading indicators

Loading dialogs use a shared native Qt animation based on andrew-manzyk's
Uiverse orb. This version is a CPU reconstruction, not a pixel-identical browser
render. The original HTML/CSS is retained in `resources/loader/orb.html`; its
polygon motion, negative delays, mask blur/contrast changes and six-second hue
cycle are preserved. The renderer and fidelity limits are recorded in the
bundled metadata and `resources/notices/UiverseOrbLoader.txt`.

The app plays 360 transparent PNG frames at a target 60 fps, sharing one clock
and a 12-frame decoded cache (about 7.7 MB). It does not start Chromium, build an
OpenGL surface or rerender TIFF data for this effect. Hidden loaders stop
requesting frames. The moving bar is indeterminate when a job has no measured
total; numeric percentages are shown only for an actual bounded progress range.
Existing stage messages, logs and cancellation remain part of the loading UI.

Qt paints on the GUI thread. A synchronous layer import or GPU upload can pause
the animation briefly; the animation is not a promise that those operations are
asynchronous. Frame selection uses elapsed time, so it resumes at the current
phase rather than replaying a backlog of missed frames.

## Editing imported lineage CSVs

For imported GT, Save has two equal buttons below the scroll area: `Save New CSV`
keeps the original, and `Overwrite & Rename` updates its source in the original
folder. This works for single-frame GT and complete connected lineage CSVs,
including when their frame range has not changed. The filename field applies to
both actions; previews show each destination. Single-frame names include cell
and chromatin label counts, while lineage names include the frame range and
save timestamp. Failed saves retain edits and roll back the files. Synchronized
locations use the same filename. Built-in reference CSVs remain read only.

Fancy uses cached frosted glass for this save sheet, with native Qt text on an
opaque theme-owned backing. The original violet and rose lights remain on Save
New, while Overwrite uses violet and green. Minimal removes these effects.

Choose annotations can load multiple CSVs without removing earlier imports. Each
TIFF frame shows its own editable cells, including when a dataset already loaded
an automatic reference overlay. Unannotated frames show no leftover shells.

- Click `+` once for 2 or 4 synchronized views; double-click still opens an
  independent window. In review, click a mother center and one or two centers in
  the next TIFF frame, then `Link selected cells`. Shift is not required.
- Each review pane has a `Voxel & display` panel with independent shell opacity
  and width, ellipsoid faces/edges, center size, contrast and gamma. Settings stay
  with the pane when changing frames. Shells default to 0.15 opacity and width.
  Family/category colors are locked; voxel calibration is shown read-only and
  can be changed in the main editor. Faces/edges preview ellipsoids, not voxel masks.
- In the main editor, Center Size starts at 2. Right-click the Shell, Faces,
  Edges or Center Size slider and choose `Set Default` to remember its current
  value for new workspaces and future launches. Normal slider changes and
  dismissing the menu do not overwrite saved defaults. The small popup follows
  Fancy/Minimal and Dark/Light appearance; it keeps an opaque, readable backing.
- Left/right arrows step through frames in the editor and synchronized review,
  without focusing the timeline first. Text/number inputs keep their normal keys;
  A/D still move the selected cell in edit mode.
- Sync review reuses image, center and shell layers. Thin ring meshes replace
  per-path Shapes triangulation, with a shared 32 MB / 16-entry geometry cache.
  Rapid timeline requests are coalesced for 80 ms and stale reads are ignored;
  releasing the slider applies its final position immediately. No full-sequence
  GPU preloading is needed, and TIFF reads still run in the background.
- Click a selected center again, or use Ctrl/Command+Z, to undo a mistaken
  selection. After applying a link, undo restores the previous lineage.
- If `Link selected cells` conflicts with an imported connection, the dialog
  offers `Replace connection`, with Cancel selected by default. Replacement
  detaches conflicting next-frame branches and reconnects the chosen cells as
  one undoable edit. Earlier observations and geometry stay unchanged; later
  descendants retain their structure and inherit the founder's saved family
  color, even if a middle observation has stale color metadata. Saved connections
  across separately imported CSVs participate in the same edit and save scope;
  matching names in unlinked single-frame detections do not merge sources.
  Reconfirming an unchanged connection also repairs family metadata throughout
  its later descendants. Former children not selected remain as independent
  branches. Conflicting or missing birth parents across a track's observations
  block the whole edit, as do cycles and duplicate identities. Validation
  failure changes nothing. A recovery draft is written immediately; Save is
  still required to publish a CSV. Imported links do not require old undo history.
- Enable `Select for categories` to select multiple ellipsoids across the displayed
  frames. Right-click a center for `Add Category` (including `Unknown Spheroid`
  and custom names) or `Add Description`. The batch stays selected so both can
  be entered. Link works in either selection mode whenever the selection has
  one mother and one or two children in the immediately following TIFF frame.
  Editing a category or description never changes the selection mode.
- Unmarked objects are gray. Linked families inherit their founder's color;
  linked shells and centers keep this color even when a uniform display color
  is selected in the main editor. The override still applies to unlinked cells.
  Categorized objects without a lineage use a stable category color. Category
  and description are stored in `objectCategory` and `description` CSV columns,
  independently of the biological `cellType` and binary lineage names.
- Every completed Link, category or description edit writes the workspace's
  recovery draft immediately. Undo updates that draft too. A successful formal
  save removes it when no other unsaved edits remain; repeated edits replace the
  same draft instead of accumulating files.
- For a split detected one frame late, select the merged cell and its two known
  daughters in the following frame, then `Move division earlier`. This replaces
  only the merged observation; preceding and later branches keep their IDs.
  The new ellipsoids are estimates, not verified segmentation.
- Use a pane's `Edit frame` button to adjust geometry with the existing 3D
  handles or create/delete cells. Return through `+ → Return to synchronized
  review`. Ctrl/Command+Z also undoes geometry edits in imported CSVs.
- `Detach branch` explicitly disconnects an incorrect incoming relationship from
  that frame onward so the branch can be linked again. Descendants stay together.
  Only adjacent TIFF frames can be linked; missing frames are never skipped.
- Imported GT and unsaved Auto Detect results remain separate. Review shows both;
  opening review does not turn detections into GT. Only an explicit Link joins a
  working frame to an imported GT group. Unrelated detector frames stay separate.
- Save or Ctrl/Command+S follows the displayed frame. An independent working or GT
  frame saves alone. A linked GT group can save a new CSV or merge into the source
  with the longest original consecutive run (ties prefer the earliest frame).
  Its name becomes `🎞️fFIRST~LAST✅DATASET_Lineage_TIMESTAMP.csv`. Other original
  CSV files stay on disk, and unrelated unsaved frame edits remain in memory.
- Clear annotations unloads only GT; Clean Auto Detect removes only working
  detector results. Actions which discard unsaved work ask for confirmation with
  dataset, frame, cell, label and link counts. A durable recovery snapshot is kept
  before clearing; failure to write that snapshot cancels the cleanup. Two unsaved
  versions in a promoted frame require saving before unloading, never replacement.
- A new CSV can use the suggested path or a custom folder/name. Ctrl+C still
  copies; paste creates a cell only in the current frame, not future tracks.
- Save buttons and Ctrl/Command+S open the same confirmation sheet. **Save
  locations…** configures one or more remembered GT roots and previews each full
  target path. Dataset folders follow the active dataset. CSV copies and a
  selected Studio source library's manifest commit together; a write failure
  rolls back and keeps unsaved edits. Packaged App resources stay read only.

For one-frame-late repair, the preceding mother and the next two daughters must
already be annotated. Other ambiguous lineage conflicts are reported for manual
resolution, not silently overwritten. Save a new file when keeping an audit copy
of the original algorithm output is important.

Moving an existing split earlier reuses its daughter IDs (`A0`, `A1`), so later
names (`A00`, `A01`, etc.) stay valid. Changing a mother instead rebases the entire
affected descendant tree, including observations far beyond the visible panes.
Both save routes validate the loaded sequence for duplicate IDs, conflicting
parents, cycles, extra daughters, and a parent persisting after daughter birth.
Removing the last known mother while retaining its children blocks saving.
If a renamed branch also has CSV rows without matching loaded TIFFs, saving is
blocked until the full sequence is opened, rather than retaining stale names.
These checks protect structural consistency; biological identity and estimated
segmentation still need visual review.

Example commands:

Open the local PyQt app for manual initial cell setup and video export:

```bash
cd /Users/wangyiding/CellUniverse/Cell_Universe_Studio
PYTHONPATH=src python3 -m celluniverse_napari_app.local_app
```

The installed macOS app opens from the stable path:

```bash
open "Dist/Cell Universe Studio.app"
```

### Automatic lineage candidates

The main `Lineage Creator` tab owns an independent editable workspace. Cell
Initializer's `Build lineage from GT CSVs...` opens this tab without replacing
Initializer edits. Click `Choose Files to Build Lineage` and select all GT CSVs
together. Coverage and the existing trusted prefix are checked automatically.
Known dataset folders and CSV image references identify the matching TIFF
sequence; when identity is missing or ambiguous, locate the correct folder.
Missing frames, overlapping versions and conflicting datasets block generation.
`Generate Lineage` opens a progress and live log dialog, then switches directly
to the existing 2 Sync Window. Advanced parameters stay collapsed by default.

The fixed geometry linker uses the main temporal model's predictive movement,
event frequencies, mother shape covariance and actual 3D texture comparison.
The small mathematical module is shipped inside Studio and checked against the
main implementation; no separate C++ checkout or neural checkpoint is needed
for this step. Every child and every unordered daughter pair is considered.
The previous nearest eight candidate limit and fixed movement, volume and angle
gates are not used. A joint assignment chooses one event per mother and exactly
one owner per observed child. Unknown or non-cell annotations remain present,
without forced biological connections. The linker does not reject user shapes
because their fitted ellipsoids overlap.

TIFF texture evidence is on by default. It samples a complete 3D neighborhood,
fits positive brightness gain and an offset, and compares normalized residual
evidence with statistics from earlier links. It does not infer a dark valley
from a line or plane, and texture similarity alone does not prove mitosis.
The daughter spread model uses all three mother shape axes as a soft statistical
distribution, not an obligatory direction or fixed distance. The saved report
separates the event prior, movement, daughter spread and appearance costs.

This is a statistical forward linker, not a trained neural model or a whole
movie optimization. Existing links in a confirmed prefix supply history; later
steps use only preceding predictions, so errors can still propagate. Gaussian
daughter spread, Student t movement and exposure estimates are model assumptions,
not universal biological laws. Incomplete prefix links can bias estimates.
G2 detection and shape refinement are not run on already checked CSV bodies.

Seed rows and every original shape are retained. Descendants inherit founder
colors and ordinary labels, never another frame's daughter pair IDs. New links
remain unreviewed even when they have family colors. Unmatched observations are
visible for review; costs are not calibrated probabilities and an optimal
assignment does not prove its biological accuracy. Generate keeps a private
`Lineage_NeedsReview` CSV and provenance
report, then immediately opens two synchronized Napari 3D views of adjacent
real TIFF frames with colored ellipsoids. No manual export is required before
review. The report contains source hashes, options
and candidate events. Its hash identifies the completed CSV publication.

Click a mother and its children to repair links, or drag an ellipsoid center in
either synchronized pane. Shift-drag still pans. `Edit frame` opens the normal
Initializer XYZ handles for shape changes; return to the synchronized review
afterward. Save or Ctrl/Command+S opens the standard CSV confirmation, including
multiple destinations. The private candidate is read only; save a new corrected
CSV to a chosen user folder. Unsaved work blocks regenerating over edits. Saving
includes the complete merged range, for example
`🎞️f1~31✅Pos1_Lineage_<timestamp>.csv`, even when reviewing frame 16.
Structural validation does not certify biological accuracy; inspect every pair.

Explicit `Abnormal Spheroid` labels in the first selected frame can seed a
separate object annotation pass. It follows the same observed object, including
across missing track IDs, with one observation per object and an unmatched
alternative. It does not infer abnormality from a universal motion threshold,
create missing bodies, propagate a label through a division, or change an
object category. Existing biological links are not rewritten by this pass.
Suggested label additions can fill earlier prefix rows too; the export records
their seed and evidence in `autoObjectLabelEvidence` and keeps
`autoObjectLabelStatus=needs_review`. Original GT files remain unchanged.
Both synchronized views show the existing abnormal-object markers so users can
check or remove the suggestions before saving. A winning assignment is model
evidence, not proof of persistent biological identity.

Each accepted geometry or lineage edit is immediately written with an atomic
recovery file, separately from the Initializer workspace. Session recovery also
keeps the candidate, TIFF paths, generation settings, review checklist and view
position. Reopening the tab shows `Resume unfinished review` when a private
candidate or unsaved draft exists, including after abrupt process exit.
Storage errors are visible and block a normal close until resolved. Keep TIFF
storage connected. No application can guarantee recovery from failed storage,
damaged files, or an input event not yet received before a system failure.

### Frame display diagnostics

Initializer opens imported data and restored edits without selecting a cell.
Frame navigation and playback clear the selection instead of reusing a row
number from another frame. Click a cell center or list row to select it; press
Esc or use `Cell list > Deselect` to hide its editing handles without changing
geometry or lineage. In fullscreen, Esc clears an active cell selection first;
a subsequent Esc exits fullscreen. Creating a cell still selects it for editing.

Initializer and synchronized review publish point positions, colors and text
together, then refresh the displayed indices even when a layer was hidden.
This prevents stale text indices when abnormal `?` markers disappear in one
frame and return with fewer cells in the next (the Pos1 frame 14 failure).

Each startup records timestamped frame requests, TIFF paths, point counts and
full exception stacks under the application data folder's `runtime_logs`.
On macOS this is normally
`~/Library/Application Support/CellUniverse/Cell Universe Studio/runtime_logs`.
Unique failure evidence is kept in `incidents`; ordinary session logs rotate.
A Python error escaping a Qt callback pauses playback, attempts to flush the
existing recovery draft and shows a nonmodal warning after the callback ends.
Native process faults may still terminate the app; a separate fault log captures
available Python stacks. Both package modes use this same protection.

### Two Mac build modes

Double click `Build Studio Mac.command` to choose a mode. `Local` is the default
and installs the verified App in `Dist`; `Standalone` prepares a separate App for
sharing. Both use the same latest Studio features and UI resources.
The only difference is where dependencies are loaded from. Both modes include
the same native UI bridge and support the same extra workspace entry points;
reducing package size must never disable an application feature.

Dark and Light colors are independent of Fancy and Minimal decoration. Popup
content uses an opaque Qt themed surface so native macOS backing colors cannot
turn dark text settings into white text on a white panel. Package GUI acceptance
paints all four combinations, checks text contrast and preserves open input and
progress state. Offscreen checks do not certify native file panels or Cocoa
window appearance; those still need a real desktop check.

Local mode copies all Studio code and UI resources, including reference GT, into
the App, but shares Python, scientific libraries, FFmpeg, algorithms and models.
It requires this Studio checkout and the selected environment. The verified
environment currently lives on T9 and also uses `/opt/anaconda3`, so T9 must stay
connected when running this local App. It is not suitable for copying to a new
computer. A different complete environment can be selected with `--python`.

Standalone mode uses the existing PyInstaller pipeline to include the runtime,
algorithms and models. It requires no Studio checkout or development Python on
the recipient's computer. OS version and processor compatibility still apply;
Windows packages are built on Windows using the Windows build entry point.

```bash
python scripts/build_studio_macos.py --mode local --install
python scripts/build_studio_macos.py --mode standalone
```

Use the verified shared Python to run these commands. Candidates, scratch files
and build caches stay under `/Volumes/T9/🦠Cell Universe/🟣Output/⎔Cell_Universe_Studio_App_Biuld`.
Installation refuses while any Studio editor is running. After installed checks
pass, the old App and candidate are removed; compact source archives and receipts
stay in `Build_History`. The Dock continues to use `Dist/Cell Universe Studio.app`.

Use `scripts/package_studio.py --output <fresh-build-folder>` with the documented
GUI, ML and packaging dependencies to prepare a standalone candidate outside
`Dist`. Verify it, replace the fixed installed path while every editor is closed,
then remove duplicate executable bundles. Do not pin dated candidates in the Dock.

Legacy developer launcher only (requires an external Python environment):

```bash
cd /Users/wangyiding/CellUniverse/Cell_Universe_Studio
chmod +x scripts/build_macos_app.sh
CELL_GENESIS_BUNDLE_DIR="$PWD/output/developer-launcher/Cell Universe Studio.app" scripts/build_macos_app.sh
```

If the app should always use a specific Python interpreter, set `CELLUNIVERSE_PYTHON` before opening it from Terminal:

```bash
cd /Users/wangyiding/CellUniverse/Cell_Universe_Studio
conda activate napari
export CELLUNIVERSE_PYTHON="$(which python)"
CELL_GENESIS_BUNDLE_DIR="$PWD/output/developer-launcher/Cell Universe Studio.app" scripts/build_macos_app.sh
```

The Finder launched app writes its runtime log to:

```bash
tail -f /tmp/cell_genesis_studio.log
```

## Local macOS launcher build

Cell Lumen stays in C++. The local launcher build reads the imported sources in
`algorithms/CellLumen` by default, builds a native executable in a separate build
directory, and places it inside the app. `CELLUNIVERSE_CPP_ROOT` is an explicit
developer override. YAML files stay unchanged and are read by `yaml-cpp` in the
backend. Portable historical presets keep their separately pinned backends.

The build script checks the C++ source hash before and after the complete build. It stops if any source file changes. It checks the known SHA256 values for the default YAML, fallback YAML, and initial prior CSV, copies them byte for byte, collects the required native libraries, changes only the copied library paths, and signs the finished app. The original `C++` directory is never written by this process.

Every normal app build also compares the original backend and bundled backend on a verified TIFF. The build uses the same YAML, initial prior, random seed, and one processing thread. The CSV comparison has zero numeric tolerance, so any changed value or row order stops the build. `CELL_GENESIS_CELL_LUMEN_REFERENCE_BINARY` and `CELL_GENESIS_CELL_LUMEN_EQUIVALENCE_TIFF` can select other verified inputs. `CELL_GENESIS_SKIP_CELL_LUMEN_EQUIVALENCE_CHECK=1` is available only for a deliberate development build and prints a warning.

The bundled backend can be checked against the normal C++ executable with the same TIFF, YAML, initial prior, random seed, and thread count:

```bash
python3 scripts/verify_cell_lumen_backend.py \
  --reference ../C++/build/celluniverse \
  --packaged "Dist/Cell Universe Studio.app/Contents/Helpers/celluniverse" \
  --tiff "../C++/examples/input/C.elegans_developing embryo_Fluo-N3DH-CE_Training/01/t000.tif" \
  --config "../C++/config/C.elegans developing embryo/Concentrated/C_elegans_DensityAuto_Best.yaml" \
  --initial-prior "../C++/config/C.elegans developing embryo/C.elegans_initial/initial_files/00_core_start_points/initial_embryo_0.csv" \
  --seed 20260702 \
  --threads 1 \
  --absolute-tolerance 0 \
  --relative-tolerance 0
```

This build embeds native executables, presets and algorithm resources, but uses
the local Python, Qt and napari environment. The separate
[PyInstaller route](../../packaging/README.md) also packages that application runtime;
its candidates still require the platform acceptance described there.

### Biohub Best configs

The two sample-specific YAML files under `C++/config/biohub_kaggle/Best` describe results that include multi-frame Python rescue stages around Cell Lumen. Studio therefore treats them differently from a normal standalone Cell Lumen YAML:

- A normal YAML reruns the bundled C++ `--cell-lumen` entry point on the current TIFF.
- A named Biohub Best YAML loads the matching frame from the verified frozen `0-99` full-pipeline result registered in `BEST_RESULTS.csv`. Studio labels this as a frozen-result visual review and does not claim that the multi-frame inference was rerun.
- The sample id in the TIFF filename and Best YAML must match. A crossed selection is rejected before any candidate is imported.
- The external T9 Best-results directory must be mounted. `CELL_GENESIS_BIOHUB_BEST_RESULTS_DIR` can override its location.

Every dispatch writes a persistent log under the selected output directory at `auto_detect/logs`. A future full pipeline runner can reuse the same config inspection and sample validation while executing all 100 frames rather than loading the frozen result.

WebGL track viewer:

- The `WebGL Tracks` page embeds the local `/Users/wangyiding/CellUniverse/inTRACKtive` frontend with `PyQtWebEngine`.
- This viewer uses the local browser GPU through Three.js/WebGL. It is intended for cell center point clouds and lineage track paths, not raw TIFF volume rendering.
- The app bundle normally runs with the `napari` conda environment, so that environment must have `PyQtWebEngine`:

```bash
conda activate napari
python -m pip install --force-reinstall --no-user PyQtWebEngine==5.15.7
```

- The first WebGL run also needs JavaScript dependencies inside the local inTRACKtive repo:

```bash
cd /Users/wangyiding/CellUniverse/inTRACKtive
npm ci --cache /tmp/cell_genesis_npm_cache --logs-dir /tmp/cell_genesis_npm_logs
```

- After that, open Cell Universe Studio, go to `WebGL Tracks`, and click `Start embedded viewer`.
- If you already have a local `tracks_bundle.zarr`, choose it in `Step 2` and click `Serve selected Zarr`. The app will serve that local folder with CORS headers and pass the generated local URL into inTRACKtive.
- The WebGL page is loaded lazily because QtWebEngine/Chromium and napari/VisPy both use OpenGL resources. If you use WebGL Tracks and then see a corrupted napari canvas, restart the app before returning to TIFF editing.
- Raw TIFF GPU volume rendering is a separate future viewer mode. It should use WebGL volume textures and transfer functions instead of trying to force inTRACKtive's track point cloud renderer to behave like napari.

Manual initial cell setup now uses an embedded 3D editing workflow:

- The embedded napari 3D editor is the primary workspace. Opening a TIFF stack loads the volume into the 3D panel on the right with `viridis` as the default colormap.
- The left control panel can be hidden and restored with the small floating arrow or `Ctrl+B`. Each control section has its own compact arrow, and the button beside the Controls title expands or collapses every section at once.
- The small icon in the upper right corner of the 3D view gives the napari workspace the whole screen without taking space away from the canvas. `Esc` or `F11` restores the normal layout.
- Mouse wheel and trackpad scrolling over a number field or left panel slider now scrolls the control panel without changing the value. Number values only change through typing, keyboard steps, direct slider dragging, or the connected 3D editing controls.
- The app opens in a polished dark appearance by default. The top `Appearance` selector can switch the PyQt shell between dark and light mode without changing the loaded data.
- A TIFF stack can be opened from the file picker or dragged directly onto the app window. A folder that contains several TIFF stacks can also be selected or dragged into the 3D viewer. The files are sorted by the numbers in their names, such as `t1.tif`, `t2.tif`, and `t10.tif`.
- A TIFF folder is shown as one lazy 4D napari image. Only the frames needed for display are read from disk. Napari and the editor share a limited frame cache, and frame reading runs outside the interface thread. The time scale stays at `1`, while the Z, Y, and X voxel values control the spatial scale. The workspace uses one frame slider with a file name label and play button. Napari's duplicate time slider is hidden.
- The cell kind selector starts at `Non Selected`. Choosing a cell kind creates the current editable 3D ellipsoid candidate.
- Voxel size is resolved as one complete XYZ triplet from OME, ImageJ, standard TIFF resolution, verified Cell Tracking Challenge Z tags, or a known dataset profile. Missing axes never inherit automatic values from the previously opened dataset. A complete manual override is kept for uncalibrated TIFFs after the user edits it.
- The PyQt window only keeps the dataset, category, numeric fine tuning, and save controls. The older XY/XZ/YZ projection panes are intentionally not shown in the main workflow.
- The `Open 3D Napari Adjuster` button opens the embedded 3D viewer and synchronizes the current manual cells, red center points, transparent ellipsoid rings, and draggable boundary handles. Clicking a red center point selects that cell; dragging the selected red center updates the cell center, and dragging the green X, cyan Y, or orange Z handles updates each radius.
- `Auto Detect Cells (Cell Lumen & PCA)` runs standalone YAML files through the C++ `celluniverse --cell-lumen` entry point. Named Biohub Best YAML files instead load the matching frame from their verified frozen full temporal-pipeline result. Both paths import centers and ellipsoid radii as editable cells and write a persistent dispatch log.
- `Clean Auto Detect` removes only the cells created by the auto detection pass, leaving manually created cells in place.
- The bundled default config is `C_elegans_DensityAuto_Best.yaml`. The concentrated single file density switch candidate YAML is also included as an optional fallback preset.
- Current auto import uses the Cell Lumen center plus `majorRadius`, `bRadius`, and `minorRadius`. When the default-off stable-support PCA experiment emits `theta_x`, `theta_y`, and `theta_z`, Studio retains the physical-space orientation and rotates the shell in calibrated physical coordinates before converting it back to raw TIFF coordinates. This keeps manual rotation rigid even with anisotropic Z spacing; legacy eight-column Cell Lumen CSVs remain axis aligned and retain their historical radii.
- The ellipsoid rings default to full opacity and can be adjusted with a slider or hidden with one button. Dense auto detection frames use low detail cached background rings, while the selected cell keeps a separate editable ring and boundary handles so list selection and dragging do not redraw every detected cell.
- `W/A/S/D` moves in XY, `Q/E` moves in Z, `Shift` makes the movement step larger, `+/-` changes the selected cell size, and `Enter` finishes the selected cell.
- `Initial_frame.csv` is the single complete initial file. It contains C++ ready Z coordinates and radii, raw 3D review coordinates and radii, voxel calibration, rotations, pair information, completion state, and notes. It can be imported into Cell Initializer to redraw and correct the editable ellipsoids against the TIFF frame.

```bash
celluniverse-review review --frame 168 --run "/Volumes/T9/🦠Cell Universe/🟣Output/✅C.elegans_developing embryo 11.76G/✅168_278cells_PASS278of278_PASS_pca_center_anchor_lock_03901_20260527" --cells "/Volumes/T9/🦠Cell Universe/🟣Output/✅C.elegans_developing embryo 11.76G/✅168_278cells_PASS278of278_PASS_pca_center_anchor_lock_03901_20260527/cells.csv"
```

### macOS builds and the Dock

Startup uses the supplied handwritten `Cell Universe Studio` title on a transparent
window, with no background image, percentage label or stage text. Empty letters use
neutral translucent reflections; purple and green liquid, waves and bubbles stay
inside the letters. Both text rows fill together, including their overlapping swashes.
On macOS the glyph mask clips real behind-window system material without screen
capture: clear `NSGlassEffectView` on macOS 26, `NSVisualEffectView` otherwise.
This is masked system glass, not a claim of physical per-letter lens refraction or
Apple's private hello renderer. Other platforms keep the transparent Qt artwork and
animated fill without macOS background material. Minimal appearance keeps a plain
title and progress bar. The supplied source PNG is preserved byte for byte.
Progress represents completed initialization
stages, not an estimate of elapsed or remaining time. Only the displayed main window
entering its event loop can complete the fill to 100%. The presentation runs in a
separate process so loading Napari cannot freeze its animation; parent failure also
closes that presentation.
On macOS only this animation process opts out of Qt's foreground application
registration before its window is created, avoiding a second temporary Dock icon.
The main editor retains its normal Dock identity.
Both local and standalone launchers use the same renderer and packaged assets.
This startup title does not rename the application bundle, Dock identity or user data.
The previous particle composition remains intact in `startup_splash.py` and
`resources/startup/`; its archive manifest is `archives/startup_liquid_v1/manifest.json`.

The installed app has one stable path: `Dist/Cell Universe Studio.app`. Keep this
app pinned in the Dock, not an app from `output/builds`.

Local candidates are prepared outside `Dist`, verified, then installed at
the stable path. This is a real App bundle with bundled Studio code, not a symlink.
An explicit `CELL_GENESIS_BUNDLE_DIR` produces a legacy development staging build only.
Publishing refuses to proceed while Studio is running; it never stops an editor.
`Update Cell Universe Studio.command` and `Install Latest Studio.command` now build
and install the space saving local mode. Use `Build Studio Mac.command` to choose
the independent distribution mode instead. Unique historical source and installed
verification receipts stay under the external build root's `Build_History`,
without preserving obsolete executable apps.

Important Napari note:

Dragging a 3D RGB tif into Napari is not a reliable way to review colored 3D outlines. Napari can show the thumbnail colors, but its 3D volume rendering can display the RGB stack as white or gray intensity. The reliable view uses real image layers plus one Shapes layer and one Points layer, where Napari preserves per object colors in the main 3D window.

```bash
celluniverse-review bake-overlay --frame 170 --base-tif "/Volumes/T9/🦠Cell Universe/🟣Output/✅C.elegans_developing embryo 11.76G/✅170_299cells_PASS299of299_PASS_parent_anchor_merge_shape_guard_20260527/tiff/synth/170.tif" --cells "/Users/wangyiding/CellUniverse/C++/output/F170-194_0531/✅_contains_verified_correct_frames_20260531/✅170_PASS1frames_299cells_⚠️fail171-172_recheckpoint_lateFix8_noTif_20260531/cells.csv" --output "/Volumes/T9/🦠Cell Universe/🟣Output/Visualization/_overlay_tests/170_synth_overlay_test.tif"
```

The product is now Cell Universe Studio. Existing settings, recovery drafts and user data directories retain their legacy storage identifiers so an upgrade does not lose previous work. New application bundles use Cell Universe Studio.app; the installer updates the existing Dock entry after verification.
