# User Guide

Start with the [README](../README.md) for installation. Studio opens without
private datasets; link your own TIFF folder from Dataset Gallery.

## A first editing session

1. Open **Gallery**, choose a dataset card, and locate the matching TIFF folder.
   Use **Create New Local Dataset** for your own sequence. Studio remembers a
   shortcut; it does not duplicate the raw images.
2. Open **Cell Initializer**. Confirm the voxel spacing, frame filename and image
   before importing GT or running Auto Detect. A CSV is an ellipsoid annotation,
   not a voxel segmentation mask.
3. Use **Choose annotations** to import one or more GT CSVs. Each frame displays
   its matching cells. Click a center to select a cell; drag it or its XYZ handles
   to edit. **Esc** deselects. Arrow keys change frames outside text inputs.
4. **Ctrl/Command+S** opens a confirmation sheet. Review the filename and every
   destination before choosing a save action. A shortcut alone never writes CSV.
5. Use the **+** control for two synchronized views and inspect adjacent frames.
   Changes remain editable until you save. On relaunch, accept **Restore work**
   or **Resume unfinished review** when a recovery draft is offered.

Recovery writes occur after accepted edits, not on every intermediate mouse
position. They protect work after many application failures; no software can
promise recovery after disk damage or a failed write. A visible recovery error
needs attention before continuing. Original CSVs change only through an explicit
save action.

## Editing an ellipsoid in 2D slices

Switch the viewer to **2D** and use the **Z slice** slider to inspect individual
TIFF planes. Click a cell's section outline or section center to select it.
Only the active editable source can be changed; imported reference annotations
must first be opened with **Edit imported GT**.

The selected section has a center and four tips on its two ellipse axes:

- Drag the center to move the whole ellipsoid within the slice plane.
- Drag a tip along its axis to change the section width in that direction.
- Drag a tip sideways to rotate the whole ellipsoid in the slice plane.
- Hold **Shift** for resize or **Alt** for rotation when the drag direction is
  ambiguous. The first clear direction locks the operation until release.
- **Escape** cancels the active drag. **Ctrl/Command+Z** undoes a completed edit.

Every edit updates **one complete 3D ellipsoid**, so the outlines on other Z
slices change together. The Z position and total Z extent remain unchanged.
Resizing changes the cell volume; moving and rotating do not. A single section
cannot uniquely determine the original 3D shape, so this rule is a constrained
edit, not an automatic reconstruction of the cell. Use 3D handles to adjust its
depth or tilt, then return to 2D to check the sections.

No finite ring exists outside the ellipsoid or exactly at its tangent tip;
move to a slice with a visible section before editing. Existing labels and
lineage links stay attached to the same cell. Saving uses the normal CSV save
sheet, and accepted edits use the same recovery draft as 3D edits.

## Making a video

1. Open **Video Export** and click **Choose GT CSV**. Select the single or
   multi-frame annotation file you want to show.
2. Check the matched dataset and frame range. Studio uses the CSV's image
   references and known Gallery locations. If images are unavailable or several
   acquisitions match, open **Adjust images or frame range** and choose
   **Locate TIFF folder**. It does not guess between ambiguous folders.
3. Choose **Full HD** or **4K** and a destination. Playback speed means dataset
   frames per second: 41 frames at 4 per second gives a 10.25 second movie.
4. Click **Export MP4**. The original TIFF, GT ellipsoids, their overlay and the
   saved lineage appear in four panels. **Slow 3D rotation** can be turned off
   in the optional settings. **Export details** shows the current frame and log.
5. Use **Open video** when rendering finishes. The adjacent JSON receipt lists
   the exact input frames, cell counts and calibration.

Needs Review annotations keep that label in the video. The renderer shows saved
connections and does not repair or generate lineage. Missing frames and changed
source files require choosing the CSV again. Cancelled or failed exports leave
an existing destination video intact; replacement requires confirmation and a
successful complete encode. CSVs and original TIFFs are never modified.

## Appearance

**Dark/Light/System** selects readable foreground and background colors.
**Fancy/Minimal** independently selects decoration. Minimal keeps the same
editing, detection, lineage and save functions. Right-click a display slider and
choose **Set Default** to remember it. Setting a value normally only changes the
current view.

The macOS Fancy startup writes the neutral glass title along its cursive pen
strokes: first Cell Universe, then Studio, including loops, dots and the t crossbar.
The window is transparent. The native material requires macOS 26; portable builds use the documented
vector fallback when it is unavailable. The reveal has its own clock, so a file
permission prompt does not stop it halfway. A completed title can wait while the
main application finishes initialization. Previous liquid designs are retained
under `archives/`; they are not the active default.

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
  with the pane when changing frames. Shells default to 0.15 opacity; their width follows the main editor.
  Family/category colors are locked; voxel calibration is shown read-only and
  can be changed in the main editor. Faces/edges preview ellipsoids, not voxel masks.
- To correct an ellipsoid's direction, select its center, then drag any colored
  axis-end ball **sideways**. The entire ellipsoid rotates around its fixed center;
  all three half-axis lengths and its volume stay unchanged. Rotation follows
  the pointer around the cell center in the current screen plane, including
  oblique or rolled views. It does not tilt the cell into or out of the screen.
  Move around the center to continue through a half or full turn. Drag **along** the
  same axis to change only that axis length. No rotation button is required.
  A 6-pixel dead zone filters small hand movements. A drag within 30 degrees of
  the projected axis resizes; at 60 degrees or more it rotates. Between these
  boundaries it waits without changing geometry. Once chosen, the operation stays
  locked until mouse release. Shift forces resize and Alt/Option forces rotation
  before the direction is locked. If viewing straight along an axis, use another
  visible axis handle or rotate the view first. Close to the projected center,
  rotation holds its last position until the pointer has a clear direction again.
  Esc cancels a drag; Ctrl/Command+Z undoes
  a completed drag. Release writes a recovery checkpoint; save CSV to finish.
- The globe button rotates the **view** when dragging empty space. It toggles
  off on another click, and explicit cell/handle clicks remain available.
- **Line Width** controls every ellipsoid contour, including selected cells,
  synchronized panes and GT comparison. It ranges from 0.05 to 2.00 XY voxel
  units (default 0.16). These are physical round tubes: zoom changes apparent
  size, while changing the viewing angle no longer turns a flat ribbon sideways.
  Selected and unselected ellipsoids both show three principal rings at the same
  width; selection adds only the editing handles and axes.
- In the main editor, Center Size starts at 2. Right-click the Shell, Line Width,
  Faces, Edges or Center Size slider and choose `Set Default` to remember its current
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


### Gallery scrolling

While scrolling, animated card previews and the shared background hold their current frame so navigation gets priority. When scrolling stops, visible previews resume automatically. Hidden cards and pages stay paused.
