# Cell Universe Studio

A desktop application for reviewing 3D microscopy images, editing cell
ellipsoids, running Cell Lumen detection, and building and correcting lineage.
The interface uses Python, Qt and napari; the segmentation backend is C++.

**Get started:** [Run from source](#first-run-from-source) ·
[Open your first dataset](#your-first-dataset) ·
[Build an application](#build-an-application)

**Guides:** [Daily editing](docs/USER_GUIDE.md) ·
[Development setup](STANDALONE.md) ·
[Find a feature's code](#where-to-change-a-feature) ·
[Datasets and GT files](PORTABILITY.md)

If you received a **standalone application**, open it directly; Python and its
runtime dependencies are included. To develop or build the application, follow
the source setup below. A **local application** is smaller but requires the
environment and algorithm resources used to build it to remain available.

## What is included

| Feature | Included in this repository | What the user supplies |
| --- | --- | --- |
| TIFF review and manual ellipsoid editing | Cell Initializer, synchronized 3D views, CSV import and save, recovery | Their microscopy TIFF data |
| Cell Lumen detection | C++ source, native build recipe and portable YAML presets | A compatible native build and development dependencies when running from source |
| G2 detection and refinement | Selection and relation model checkpoint, Python worker and pinned runtime resources | PyTorch in a source or local installation; included in a standalone package |
| Automatic lineage | Studio Python implementation, texture evidence and editable review workflow | Consecutive GT CSVs and matching TIFF frames |
| Reference annotations | Bundled GT CSV snapshot and integrity manifest | Confirmation that a reference matches their dataset |

A second algorithm repository is not required. Large private TIFF datasets and
historical experimental results are not included. The source checkout still needs
its development dependencies installed; a **standalone application** bundles its
runtime for the recipient. These are different ways to run the same functions.

## First run from source

### macOS

Use Python 3.11 or 3.12. From a Terminal in this repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[g2]"
python scripts/setup_standalone.py --resources-only --check --require-tracked
python scripts/setup_standalone.py --check
cell-genesis-studio
```

The command keeps its historical name for compatibility; it opens **Cell Universe
Studio** and initializes the application through its supported startup path.
The resource check fails when an algorithm asset is missing or changed. The full
check also checks native binary architecture compatibility and Python
capabilities, including TIFF codecs and the NumPy/PyTorch bridge. A real
detection run is still needed to verify native execution.

For native development, install Xcode Command Line Tools, CMake and OpenCV;
`libomp` enables optional OpenMP parallelism. The required `yaml-cpp` source is
already included. The precise commands and checks are in
[STANDALONE.md](STANDALONE.md). Historical preset binaries have pinned platform
and library requirements. Rebuilding the default backend does not silently
replace those historical bindings. Follow that guide if the runtime check fails.

### Windows 11

Use a short checkout path, such as `C:\CUS`, and Python 3.11 x64. Enable Git long
paths **before cloning** (`git -c core.longpaths=true clone <repository-url> C:\CUS`)
because some reference filenames are long.

Run **Build Studio Windows.cmd**. The bootstrap prepares a local Python
environment, CPU PyTorch, CMake and native dependencies; Visual Studio Build Tools
and Git are prerequisites. See the [Windows guide](packaging/windows/README.md)
for installation, disk requirements and verification. **Run Studio Windows.cmd**
opens the latest built application. To run from source, activate the prepared
environment and use `cell-genesis-studio`.

**Windows support:** the checked-in historical native releases target
Apple Silicon. Windows builds compile the included C++ source and derive separately
labelled platform candidates. A successful compile does not establish identical
scientific outputs or a verified Windows release. Before distributing a Windows
package, test TIFF reading, ML execution and the editing workflow on Windows 11.

## Your first dataset

1. Open **Gallery** and choose a sample card, then locate your own TIFF folder.
   For another dataset use **Create New Local Dataset**. Missing remembered paths
   can be replaced from the card; raw images are not copied into the repository.
2. In **Cell Initializer**, confirm voxel spacing and frame identity. Import GT
   with **Choose annotations**, or choose a compatible YAML and run **Auto Detect**.
3. Select a cell center to edit its position or shape. **Esc** clears selection.
   Use **2 synchronized views** to compare adjacent frames and repair lineage.
4. Press **Ctrl/Command+S**, review the name and destinations, then choose
   **Save New CSV** or **Overwrite & Rename** where a writable source exists.

**Lineage Creator** follows one workflow: choose GT CSVs → check continuous frames
→ generate → automatically open two synchronized 3D views → inspect and correct
→ save. Existing trusted prefix links and cell shapes are preserved; new links
are candidates requiring visual review. This is a statistical linker, not a
trained neural lineage model. See the [guide](docs/USER_GUIDE.md) for repair,
family colors, multi-location saves and recovery.

Built-in App reference files are read only. Choose your own GT save folder(s).
Fancy and Minimal have the same functions; Dark and Light control colors
independently. Source, local and standalone modes also share the same features.

## Build an application

| Mode | Runtime location | Appropriate use |
| --- | --- | --- |
| **Local** (space saving) | Studio code and UI resources in the App; Python, libraries, algorithms and models in the selected local environment and checkout | Your own configured Mac; keep those resources available |
| **Standalone** | Python, libraries, algorithms and models included with the application | Sharing with a compatible new computer without a development environment |

Both modes use the same application features and scientific code. Only dependency
location differs. Local mode is not portable: moving or disconnecting its Python
environment or algorithm resources prevents it from starting. Missing TIFF data
is separate; select a replacement dataset path in Gallery. A standalone package
must run without the development machine's drives, checkout or Python installation.

### macOS build commands

Activate the prepared environment, install the packaging tools, and choose an
explicit build directory outside the checkout:

```bash
python -m pip install -e ".[g2,packaging]"
mkdir -p "$HOME/StudioBuilds"
python scripts/build_studio_macos.py --mode local \
  --python "$PWD/.venv/bin/python" --build-root "$HOME/StudioBuilds" --install
```

For a shareable standalone candidate:

```bash
python scripts/build_studio_macos.py --mode standalone \
  --python "$PWD/.venv/bin/python" --build-root "$HOME/StudioBuilds"
```

Set `--build-root` to a directory on an available drive, as in these examples.
The build will not silently substitute another location if the selected drive is
unavailable. **Build Studio Mac.command** also offers both modes. Candidates are
verified before installation; an installed
App lives at `Dist/Cell Universe Studio.app`. Installation refuses while Studio
is running. Save edits and quit manually first.

The current Mac launcher targets macOS 26. Native glass is an OS-specific visual
implementation; Windows keeps the same workflow with portable Qt presentation.
See [packaging](packaging/README.md) and [standalone validation](STANDALONE.md)
for dependencies, target architectures, signing and real-data acceptance. Windows
packages must be built on Windows. Distribute the **whole** generated application
folder, including its worker and internal libraries.

## Project map

```text
Cell_Universe_Studio/
├── src/celluniverse_napari_app/
│   ├── app/           application startup, navigation and plugin entry points
│   ├── editor/        Cell Initializer and synchronized 3D editing
│   ├── tracking/      lineage generation, connection repair and review
│   ├── datasets/      Gallery, TIFF discovery and dataset references
│   ├── annotations/   CSV metadata, GT library and transactional saving
│   ├── algorithms/    native backend dispatch and ML execution receipts
│   ├── ui/            shared controls, appearance, loaders and glass bridges
│   ├── startup/       startup presentation and helper process lifecycle
│   ├── replay/        saved algorithm demonstrations and archived WebGL work
│   ├── runtime/       paths, resource resolution, storage and recovery logs
│   ├── core/          shared geometry, models, rendering and IO
│   ├── export/        video generation
│   ├── diagnostics/   Algorithm Monitor and diagnostic dialogs
│   ├── validation/    runtime acceptance entry points
│   └── resources/     reference GT, UI assets, licenses and startup art
├── algorithms/CellLumen/  C++ source, portable presets, workers and checkpoints
├── native/               macOS Swift and Objective-C UI bridges
├── scripts/              setup, build, sync and acceptance commands
├── packaging/            PyInstaller and Windows build support
├── tests/                regression tests and compact verification receipts
├── docs/                 user guide and clearly marked historical notes
├── archives/             preserved previous UI designs
└── Dist/                 latest installed application, not source code
```

### Where to change a feature

| Task | Start here |
| --- | --- |
| Top tabs and page navigation | [`app/local_app.py`](src/celluniverse_napari_app/app/local_app.py) |
| Select, drag or edit an ellipsoid | [`editor/initial_state_tool.py`](src/celluniverse_napari_app/editor/initial_state_tool.py), [editor map](src/celluniverse_napari_app/editor/README.md) |
| Two synchronized windows | [`editor/synced_review.py`](src/celluniverse_napari_app/editor/synced_review.py) |
| Lineage workflow or matching | [`tracking/lineage_creator.py`](src/celluniverse_napari_app/tracking/lineage_creator.py), [tracking map](src/celluniverse_napari_app/tracking/README.md) |
| Save dialog or atomic multi-path writes | [`annotations/csv_save_confirmation.py`](src/celluniverse_napari_app/annotations/csv_save_confirmation.py), [`gt_save_transaction.py`](src/celluniverse_napari_app/annotations/gt_save_transaction.py) |
| Sliders, timeline and viewer controls | [`ui/value_controls.py`](src/celluniverse_napari_app/ui/value_controls.py), [`sequence_controls.py`](src/celluniverse_napari_app/ui/sequence_controls.py), [`viewer_controls.py`](src/celluniverse_napari_app/ui/viewer_controls.py) |
| Theme or decoration | [`ui/theme.py`](src/celluniverse_napari_app/ui/theme.py), [`visual_style.py`](src/celluniverse_napari_app/ui/visual_style.py) |
| Detection runtime binding | [`algorithms/native_runtime.py`](src/celluniverse_napari_app/algorithms/native_runtime.py), [`runtime/portable_config.py`](src/celluniverse_napari_app/runtime/portable_config.py) |
| Scientific C++ algorithm or G2 model | [Algorithm map](algorithms/README.md), [`algorithms/CellLumen/src/`](algorithms/CellLumen/src/) and [source provenance](algorithms/CellLumen/SOURCE_IMPORT.json) |

Use feature-package imports for new code. Six root compatibility modules retain
old command and plugin entry points; `_locations.py` anchors resources without
assuming this checkout's name. Do not remove compatibility wrappers or move
settings/recovery identifiers as cosmetic cleanup.

The main editor coordinates editing state, undo, rendering and recovery. Shared
controls live in `ui/`; changes to editor behavior should preserve these state
and recovery contracts. [ARCHITECTURE.md](ARCHITECTURE.md) describes package
boundaries, extension points and the remaining areas that need careful separation.

## Reference data and verification

The bundled reference library includes finished annotations, unfinished work and
explicitly marked unreviewed lineage candidates. Its
[manifest](src/celluniverse_napari_app/resources/ground_truth/manifest.json)
records the included CSV files and their content hashes. Algorithm diagnostic
tables are excluded. A filename or successful import does not certify biological
accuracy. The
[GT portability guide](PORTABILITY.md) explains statuses and the safe refresh
command; source GT is authoritative and never rewritten by synchronization.

For model/source completeness after a clone:

```bash
python scripts/setup_standalone.py --resources-only --check --require-tracked
python scripts/setup_standalone.py --check
```

For a release, also run a real TIFF detection with ML execution receipts and
review the application on its target OS. Codec import checks, compilation and
unit tests cannot substitute for that. G2's existing training overlap is documented
in [STANDALONE.md](STANDALONE.md); this repository does not claim universal accuracy.

Focused tests live in `tests/`; use `python -m pytest` with the required development
dependencies installed. Read [architecture validation guidance](ARCHITECTURE.md)
before broad UI refactoring. Tests and package checks are separate from store
certification: Apple and Microsoft submission still require target-platform
signing, policy review, privacy information and release acceptance.

Earlier research workflows are documented in
[historical notes](docs/history/research_workflow_20261027.md). For current
installation and use, follow the guides linked above. Existing settings and
recovery drafts remain compatible with earlier Cell Genesis Studio versions.
