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

The 2026-10-29 snapshot contains **249 annotation CSV files (9,648,980 bytes)** copied byte for byte
from the selected `Cell_Datasets_Ground_Truth` tree, with a SHA256 manifest.
Future explicit saves to a source library update this manifest and its totals.
Original relative provider/position folders, Unicode names, labels, geometry,
lineage columns, CSV precision and genuine annotation backups
are preserved. The source library was not moved or deleted. This refresh added 17 source files and
retired six outdated snapshot names after archiving and checking their exact bytes;
all 266 source CSVs (249 annotations plus 17 diagnostics) retained their hashes.
See [refresh receipt](tests/receipts/reference_gt_refresh_20261029.json). Experimental YAML,
algorithm code, caches and tuning executables were not copied into this library.
The algorithm source/model package is separate and keeps its original pins.

Seventeen diagnostic, metrics, index and change log CSVs were removed from the
Studio snapshot, including the four A549 tuning reports. Their original C++
files are unchanged and a small non-runnable archive is kept in Studio output.
The reference library contains annotation CSVs, not tuning reports.
Inventory entries require actual coordinate rows, or a valid coordinate header
and an explicitly saved empty single-frame filename such as `12_0cells...csv`.
An ordinary header-only placeholder does not count. A notice means that a CSV
exists for that dataset/frame, **not** that its scientific accuracy was verified.

At Frame input, **Reference GT** defaults to automatic identity matching:

- Pavac/PAVAK identity plus the actual Pos0-Pos8 position is required. Pos1 alone
  cannot identify a provider. The original low-quality dataset is separate.
- C. elegans and Drosophila references are kept separate by image sequence.
- The supplied A549 manual CSV belongs to sequence 01, as documented in its
  original audit. Sequence 02 never inherits that manual center.
- If folders have generic or renamed labels, explicitly choose the correct
  reference in the dropdown. This association is remembered only for that TIFF
  dataset; **No reference library** disables the bundled association.
- The owner could not confirm whether the two HL60 CSVs belong to sequence 01
  or 02. They remain available **only through manual association**, never guessed.

On a frame with existing annotations, click the GT badge to import or compare
versions. Imported references still allow manual editing and sync lineage work.
Choose the correct dataset identity before relying on a frame notice.

### Unfinished work and lineage candidates

All four unfinished source CSVs are included: Pavac Pos0 f107 and Pos1
f92, f93 and f149. A frame with only unfinished work shows an amber
**Unfinished GT Available** badge and resume guidance, not a completed-frame
claim. The snapshot also preserves `Pos1_f1_40_PredictedLineage_20261025.csv`
and `f1~41...Lineage_NeedsReview...csv` as unverified candidate files, with original
filenames and CSV contents unchanged. Their presence is not an accuracy claim;
review their lineage in synchronized 3D views before accepting it. Their manifest
status is `candidate`, excluded from the finished reference count. The amber
**Needs review** badge and import menu identify these files; users can still open
them explicitly for editing. A candidate inside an Unfinished folder stays
unfinished. Mixed notices show separate reference, unfinished and candidate
counts. `reference` means an unmarked source annotation snapshot; copying a file
does not verify its scientific accuracy. Gallery auto detection only associates
label TIFF or GEFF sources; it does not silently import these CSV candidates.

Folder discovery and CSV parsing run in the background with file signature
caches. Moving the timeline reads the in-memory frame index; it does not read
CSVs or hash the full library. Full library hash validation is a build and
explicit acceptance check, **not part of algorithm inference**.

## Saving safely

The packaged App's built-in snapshot is **read only**. Its Overwrite option is
disabled. **Save New** exports edits to a writable external folder. A source
checkout's `src/celluniverse_napari_app/resources/ground_truth` is writable only
when explicitly selected as a save root. The App can also update that external
source checkout; its manifest is updated in the same transaction as the CSV.

Click **Save locations…**, any Save button, or Ctrl/Command+S to open the save
sheet. Nothing is written until its Save button is clicked. For a single folder,
leave sync off. For one or more dataset libraries, turn sync on and **Add root
folder…** for each top level folder containing datasets. Choosing `resources`
uses its existing `ground_truth` child. Every resolved full CSV path is shown.
The selected roots become defaults after a successful save, until changed.

Dataset switching resolves existing provider, position and Human folder names.
An optional relative dataset folder allows explicit mapping or saving drafts in
`Unfinished`; it is remembered separately for that dataset. Unknown datasets
have distinct identities rather than sharing a generic folder name. HL60's
unconfirmed reference association is never guessed.

All selected locations receive the same filename and bytes. A missing drive,
conflicting copy, read-only folder or ordinary write error prevents acceptance
as saved; already written files are restored and edits/recovery remain open.
New-file replacement lists all existing copies for confirmation. Overwrite
refuses a divergent mirror for manual comparison. A lineage rename also updates
its primary mirror names, while unrelated original CSVs are retained. Abrupt
power loss across separate disks is not a distributed crash-safe transaction;
if automatic rollback encounters an external writer, original recovery file
paths are reported instead of overwriting that writer's changes.

Existing local human annotation folders and explicit per-dataset save overrides
are preserved. If none exists, the default is a dataset-specific folder under
the user's configured Studio storage, normally Documents/Cell Genesis Studio/
Ground Truth. Different unknown datasets named Pos0 do not share a save folder.
Use Choose folder to change it. Recovery and diagnostics use writable user
locations when the source checkout is read only; cache and temporary log paths
use the current platform's temporary directory, not a fixed Mac /tmp directory.

Multiple save roots synchronize local folders, not other computers over the
internet. **The bundled library remains a versioned snapshot.** Share updated
source GT with your normal version control/review workflow and rebuild for a
new embedded snapshot. Copying an old app does not update its embedded library.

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

`python scripts/sync_reference_gt.py --source <selected-library>` performs an
explicit CSV-only copy with checks. It refuses changed or retired destination
files rather than silently losing their manifest entries. To refresh this
maintained snapshot from an authoritative source, use:

```sh
python scripts/sync_reference_gt.py --source /path/to/Cell_Datasets_Ground_Truth \
  --refresh --archive /path/to/history/previous-reference.zip
```

Choose a new archive path outside both libraries. Refresh replaces or retires
only old files that still match their existing manifest; locally edited or
unlisted files require manual review. Before any replacement, the old bytes and
manifest are archived and their decompressed hashes checked. CSV and manifest
changes use the editor's checked write transaction, which rolls back ordinary
write failures. Source files are always read only. `RESTORE.txt` in the archive
explains how to recover earlier copies. Build scripts never fetch private TIFF
data or read a second repository to discover missing models or GT.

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
