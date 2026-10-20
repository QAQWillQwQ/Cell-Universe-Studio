# New users, local datasets and reference GT

## Start without the author's computer layout

The complete frozen app contains its Python runtime, GUI, Cell Lumen native
program, published preset resources, models, WebGL assets and reference CSVs.
Recipients do not need the Studio or CellUniverse source repositories. Source
developers need only the Studio checkout and its documented build dependencies;
the Windows double-click entry is described in [Windows packaging](packaging/windows/README.md).
Native platform and signing limitations still apply; this is not Store approval.

TIFF images are **not** included. In Dataset Gallery choose **Add local dataset**
or reconnect a sample card to a folder on your own computer. Cards remember
shortcuts, not copies of the images. Right-click a card to change its directory;
group cards also have a reconnect control. Changing a path removes incompatible
old sample GEFF/Zarr settings and fixed frame limits. An unavailable author's
external drive does not prevent opening your own TIFF folder.

## Reference GT library

The reference snapshot lives inside the Studio package at:

```text
src/celluniverse_napari_app/resources/ground_truth/
```

It contains **255 original CSV files (6,672,279 bytes)** copied byte for byte
from the selected `Cell_Datasets_Ground_Truth` tree, with a SHA256 manifest.
Original relative provider/position folders, Unicode names, labels, geometry,
lineage columns, CSV precision, historical support files and hidden CSV backups
are preserved. The source library was not moved or deleted. Experimental YAML,
algorithm code, caches and tuning executables were not copied into this library.
The algorithm source/model package is separate and keeps its original pins.

Some copied CSVs are diagnostics or historical support, not editable GT. Those
are preserved as records, not automatically shown as proof that a frame has GT.
Inventory entries require actual coordinate rows, or a valid coordinate header
and an explicitly saved empty single-frame filename such as `12_0cells...csv`.
An ordinary header-only placeholder does not count. A notice means that a CSV
exists for that dataset/frame, **not** that its scientific accuracy was verified.

At Frame input, **Reference GT** defaults to automatic identity matching:

- Pavac/PAVAK identity plus the actual Pos0-Pos8 position is required. Pos1 alone
  cannot identify a provider. The original low-quality dataset is separate.
- C. elegans and Drosophila references are kept separate by image sequence.
- The supplied A549 manual CSV belongs to sequence 01, as documented in its
  original audit. Sequence 02 never inherits that manual center. Its four old
  evaluation CSVs are preserved as records, not shown as GT frame coverage.
- If folders have generic or renamed labels, explicitly choose the correct
  reference in the dropdown. This association is remembered only for that TIFF
  dataset; **No reference library** disables the bundled association.
- The owner could not confirm whether the two HL60 CSVs belong to sequence 01
  or 02. They remain available **only through manual association**, never guessed.

On a frame with existing annotations, click the GT badge to import or compare
versions. Imported references still allow manual editing and sync lineage work.
Choose the correct dataset identity before relying on a frame notice.

### Unfinished work

All four unfinished source CSVs are included: Pavac Pos0 f107 and Pos1
f92, f93 and f149. A frame with only unfinished work shows an amber
**Unfinished GT Available** badge and resume guidance, not a completed-frame
claim. Mixed references show separate reference/unfinished counts. Import menu
entries identify both unfinished work and built-in origin.

Folder discovery and CSV parsing run in the background with file signature
caches. Moving the timeline reads the in-memory frame index; it does not read
CSVs or hash the full library. Full library hash validation is a build and
explicit acceptance check, **not part of algorithm inference**.

## Saving safely

The built-in snapshot is **read only**, including when Studio runs from source.
Its Overwrite option is disabled. **Save New** writes edits and connected lineage
to the user's selected writable folder and adopts that saved CSV as the new edit
source. The original reference is unchanged. An application resource path cannot
be used to bypass this protection through another CSV save entry point.

Existing local human annotation folders and explicit per-dataset save overrides
are preserved. If none exists, the default is a dataset-specific folder under
the user's configured Studio storage, normally Documents/Cell Genesis Studio/
Ground Truth. Different unknown datasets named Pos0 do not share a save folder.
Use Choose folder to change it. Recovery and diagnostics use writable user
locations when the source checkout is read only; cache and temporary log paths
use the current platform's temporary directory, not a fixed Mac /tmp directory.

Each machine has its own editable results. **The bundled library is a versioned
snapshot, not automatic online team synchronization.** Collect new/updated team
GT into the canonical library, review conflicts, update the Studio snapshot, and
rebuild/distribute or pull that version to share it. Copying an old app does not
update its reference library automatically.

## Build validation and update boundary

The two primary presets remain distinct and byte-identical to their source
releases: UnifiedPixelDispatch stage v3 uses its pinned traditional backend;
G2GeometrySelectionRelation uses its pinned G2 backend and Pavac neural model.
Windows derives native copies for both and refuses packaging if either is
missing. Historical Mac pins are not overwritten or silently downgraded.
Passing runtime checks is not a claim that G2 is equally accurate on other
datasets, or that the unified stage was scientifically verified on every frame.

The regular Python package and native app build include every manifest-listed
CSV, including hidden historical backup folders. Packaging compares all CSV
hashes and the exact manifest against source; an incomplete bundle fails instead
of being presented as ready. Windows Git does not convert reference CSV bytes.

`scripts/sync_reference_gt.py --source <selected-library>` performs an explicit,
non-destructive CSV-only copy with checks. A differing existing destination is
refused for review, not silently overwritten. Build scripts never fetch private
TIFF data or read a second repository to discover missing models or GT.

The personal paths remaining in `paths.py` are existence-checked compatibility
fallbacks for the original developer's data drive. Missing paths lead to user
folders or selection controls. Old `launch_pavac_stage.command`, background GIF
authoring scripts and historical launcher-build utilities are developer tools
with their old prerequisites, **not** the standalone application startup chain.
Video Export and Algorithm Monitor leave missing historical inputs empty and
retain user choices instead of treating an author's old path as required.

These source changes do not modify an already built or running `.app`. Build a
new candidate using the regular packaging entry before testing this behavior in
a distributed application; normal GUI/driver and target-OS acceptance is separate
from source tests and package resource integrity checks.
