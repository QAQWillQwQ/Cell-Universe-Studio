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
| Video Export | Four panel H.264 MP4, saved family colors and lineage connections | One GT CSV and its original TIFF sequence |
| Reference annotations | Bundled GT CSV snapshot and integrity manifest | Confirmation that a reference matches their dataset |

A second algorithm repository is not required. Large private TIFF datasets and
historical experimental results are not included. The source checkout still needs
its development dependencies installed; a **standalone application** bundles its
runtime for the recipient. These are different ways to run the same functions.

## Before you start: choose the right route

| What you received or want to do | Follow this route | Install developer tools? |
| --- | --- | --- |
| A tested standalone Mac App or Windows application folder | Open the supplied app, then [open a dataset](#your-first-dataset) | No Python, OpenCV, Qt or compiler installation should be needed |
| A small **Local** Mac App | Use the exact environment and algorithm checkout recorded by its builder | Yes; this is for that configured computer, not for sharing |
| This source repository | Follow the numbered source instructions below | Yes, including Python and native C++ dependencies |
| An app to send to a teammate | Prepare source, then build and validate **Standalone** | The builder needs tools; the recipient does not |

You do not need the maintainer's username, T9 disk or dataset paths. Select your
own build directory and TIFF folder. A Local App can depend on an external disk
if its Python environment lives there; disconnecting that disk removes its
runtime. Missing TIFF images, by contrast, should be handled by choosing another
folder in Gallery. Neither package includes private microscopy images.

**Platform limits:** the current Mac launcher targets macOS 26. The included
historical Cell Lumen binaries target Apple Silicon (M-series Macs), not Intel
Macs or Windows. Windows 11 x64 has a separate source build workflow below, but
its generated algorithm presets still require real Windows acceptance. Do not
assume another OS version or processor is supported because Python installs.

## First run from source

### macOS: step by step

#### 1. Install the tools once

Open **Applications → Utilities → Terminal**. Paste one command block at a time,
press Return, and wait until the command prompt returns before continuing. Do
not paste the surrounding Markdown fences. If a step ends with an error, resolve
it before starting the next step; later commands do not repair earlier failures.

Install Apple's compiler and Git tools:

```bash
xcode-select --install
```

Finish the installer dialog. If macOS reports the tools are already installed,
continue. Install Homebrew using the instructions on [brew.sh](https://brew.sh/),
including its printed **Next steps** for your shell. Then open a new Terminal.
Homebrew installs development tools; it is not required by standalone recipients.

```bash
brew --version
brew install python@3.12 cmake opencv libomp
xcode-select -p
xcrun swiftc --version
cmake --version
```

On an M-series Mac, use native Apple Silicon tools, not a Terminal running under
Rosetta. The native glass build also needs an Apple SDK/compiler that supports
macOS 26. If the compiler cannot find the required AppKit APIs, update Apple's
developer tools; installing more Python packages will not fix a missing SDK.

#### 2. Download the repository

This example creates a `Developer` folder in your home folder. The repository
includes algorithm source and model resources; no separate C++ repository is
required. Access to the GitHub repository is required if it is private.

```bash
mkdir -p "$HOME/Developer"
cd "$HOME/Developer"
git clone https://github.com/QAQWillQwQ/Cell-Universe-Studio.git Cell_Universe_Studio
cd Cell_Universe_Studio
```

If you already cloned it, only `cd` into that existing folder. Do not clone over
an existing checkout or discard local edits. The right folder contains
`pyproject.toml`, `README.md`, `scripts` and `algorithms`. A downloaded source ZIP
has no Git index; use a clone for the tracked-resource check below.

#### 3. Create a private Python environment and install all application packages

A virtual environment is a folder containing this project's Python packages.
It prevents another project's package versions from interfering with Studio.
These commands select Homebrew Python 3.12 explicitly instead of macOS's Python:

```bash
"$(brew --prefix python@3.12)/bin/python3.12" -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -e ".[g2,packaging]"
python -m pip check
```

Keep the quotes around `.[g2,packaging]`. `-e` installs Studio from this checkout;
`g2` includes PyTorch for the ML models; `packaging` includes the app builder.
Internet access is needed for the first installation. No CUDA installation is
required on Mac. Do not use `sudo pip`, install into system Python, or upgrade
individual scientific packages past the limits in `pyproject.toml`.

`python -m pip check` should report **No broken requirements found**. This checks
package declarations, not all runtime behavior; continue with the next step.

#### 4. Verify the models, compiled libraries and runtime

```bash
python scripts/setup_standalone.py --resources-only --check --require-tracked
python scripts/setup_standalone.py --check
```

The first command checks included algorithm assets and hashes, including that
they are tracked in this repository rather than only present on the author's
computer. The second exercises Python capabilities such as TIFF decoding,
OpenCV, the NumPy/PyTorch bridge and checkpoint loading, and checks native binary
architecture. Neither command installs missing packages or retrains models.
For a source ZIP only, omit `--require-tracked`; content checks still apply.

**Native OpenCV needs separate attention.** `opencv-python` supplies Python's
`cv2` module. `brew install opencv` supplies the C++ headers and libraries used
by Cell Lumen. One does not replace the other. Historical native releases also
refer to specific library versions; today's Homebrew installation may not match
those older bindings. A passing Python import cannot establish native compatibility.

To compile the included current C++ source for development:

```bash
python scripts/setup_standalone.py --build --check
```

This creates `algorithms/CellLumen/build` and does **not** overwrite or rebind the
historical preset executables. If a preset still reports a missing native library
or incompatible binary, stop and use the [native setup guide](STANDALONE.md).
A rebuilt executable needs its own verified preset binding; do not rename a new
library to impersonate an older version or treat a disabled ML stage as success.
A real Auto Detect run on the target computer is required before sharing a build.

#### 5. Start Studio, then open your own images

With the environment still active and the Terminal in this repository:

```bash
cell-genesis-studio
```

This historical command name intentionally launches **Cell Universe Studio**.
Keep Terminal open while using this source launch so errors remain visible.
On a later day, start from a new Terminal with:

```bash
cd "$HOME/Developer/Cell_Universe_Studio"
source .venv/bin/activate
cell-genesis-studio
```

Change the first path if you cloned elsewhere. Continue with
[Your first dataset](#your-first-dataset), or build a clickable App below.

### Which packages are installed, and why?

The install command above reads [pyproject.toml](pyproject.toml); it is the
authoritative dependency list. You do not need to install these one by one.
Version ranges are compatibility constraints, not a complete lock of every
transitive dependency; a fresh installation must still pass the runtime checks.

| Package or tool | Purpose | Installed by |
| --- | --- | --- |
| Python 3.11 or 3.12 (3.12 in the Mac example) | Runs application code | Python installer or Homebrew; Windows helper uses 3.11 x64 |
| NumPy `>=1.26,<2`, SciPy `>=1.11,<2` | Arrays, geometry, optimization and lineage calculations | `pip install -e ".[g2,packaging]"` |
| `opencv-python >=4.8,<4.12` | Python image processing (`import cv2`) | Same pip command |
| napari `>=0.5,<0.7`, QtPy, PyQt5, PyQtWebEngine | 3D viewer, windows and Qt components | Same pip command |
| tifffile `==2023.4.12`, imagecodecs `>=2023.1.23,<2026` | TIFF reading and compressed image decoding | Same pip command |
| Dask with array support, Pillow, scikit-image | Image arrays, image assets and surface processing | Same pip command |
| imageio, imageio-ffmpeg `>=0.5,<1` | Video encoding support | Same pip command |
| PyYAML | Algorithm configuration files | Same pip command |
| PyTorch `>=2.5,<3` | G2 model inference | The `g2` extra; Windows helper uses CPU Torch |
| PyInstaller `>=6.14,<7`, pip-licenses `>=4.5,<6` | Build apps and collect dependency licenses | The `packaging` extra |
| CMake, C++ compiler, native OpenCV/TIFF libraries | Compile and run the C++ backend | Homebrew/Apple tools on Mac; Visual Studio/vcpkg on Windows |
| libomp | Native OpenMP parallelism where enabled | Homebrew on Mac |
| yaml-cpp | Native YAML parsing | Included source; built by the native build recipe |

**PyQt and Pyright are different:** PyQt5 supplies the GUI and is required.
Pyright is an optional code editor type checker; users do not need it to run or
compile Studio. Installing Pyright does not provide Qt or napari.

### Windows 11: step by step

1. Use **Windows 11 x64**. Install [Git for Windows](https://git-scm.com/downloads/win).
   Install Python **3.11 x64** from [python.org](https://www.python.org/downloads/windows/),
   including the Python launcher. Choose **Disable path length limit** if offered.
2. Install **Visual Studio 2022 Build Tools**, selecting **Desktop development
   with C++** and a Windows SDK. The build helper can offer missing Python or
   Visual Studio installation through `winget`, but only after you type `YES`.
   Git must already be installed. Restart if the installer requests it.
3. Open PowerShell from Start and clone into a short path. Replace `C:\CUS` if
   that folder already exists; preserve existing work. Long paths matter because
   reference filenames and native build paths can be lengthy.

```powershell
git -c core.longpaths=true clone https://github.com/QAQWillQwQ/Cell-Universe-Studio.git C:\CUS
cd C:\CUS
.\"Build Studio Windows.cmd"
```

4. Choose a build directory such as `D:\StudioBuild` (use an existing drive).
   Allow **at least 20 GiB** on the build drive, plus space on the system drive
   for Visual Studio/SDK, often another **10+ GB**. Keep the console open and
   allow dependency downloads and native compilation to finish.
5. The helper creates an isolated Python environment, installs application
   dependencies and CPU PyTorch, builds OpenCV/TIFF through vcpkg, builds native
   executables and collects DLLs. You do not manually copy OpenCV DLLs or install
   CUDA. See [Windows packaging](packaging/windows/README.md) for all gates.
6. After successful checks, accept the launch prompt or double click
   **Run Studio Windows.cmd** in Explorer. A failed build does not become the
   latest runnable version. Keep `build_report.json` and `setup-*.log` if it fails.

The output is `<chosen folder>\run-<time>-<id>\package\dist\Cell Universe Studio`.
Share that **entire folder**, including `_internal` and `CellGenesisWorker.exe`;
the main EXE alone is not a standalone application. The latest successful path
is recorded in `output/windows/latest.json`.

**Windows release status:** bundled historical native releases are Mac binaries.
The Windows workflow builds separate platform candidates marked `UNVERIFIED`.
Compilation and automated checks do not prove scientific equivalence or normal
Windows desktop behavior. Run the real-data checklist below on Windows 11 before
calling a package ready for teammates. See the Windows guide for source launches
using the helper's prepared environment and an explicit acceptance manifest.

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

## Export a lineage video

Open **Video Export** and choose **Choose GT CSV**. Studio reads the frame range,
matches the original TIFF sequence using CSV references and remembered Gallery
locations, and shows the match before export. If no folder matches, or several
acquisitions match, use **Locate TIFF folder** to select the correct one.

Choose **Full HD** or **4K**, set playback speed and the destination, then click
**Export MP4**. The four panels show the original image, GT ellipsoids, their
overlay, and saved lineage connections. Images and ellipsoids share the same
calibration and camera. **Adjust images or frame range** contains the less common
options; **Export details** shows progress and errors. A CSV marked Needs Review
keeps that status in the video. Export does not change annotations or infer links.

An existing video is replaced only after the new file finishes and every encoded
frame decodes successfully. Cancelling or a rendering failure keeps the old file.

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

### Before building or sharing

On Mac, from the activated environment, check packaging dependencies first:

```bash
python scripts/package_studio.py --check-environment
```

A standalone build needs at least **8 GiB free** on the selected output volume;
allow more for downloads and temporary work. Use the explicit `--python` and
`--build-root` arguments above. The `.venv` path must point to the environment
that passed your checks. The maintainer's default external build path is not a
requirement for a new user. Build reports identify the artifact path; do not
mistake a partially generated App for a completed build.

Before giving a standalone package to someone else, test a copy on a compatible
computer without the developer's Python, Homebrew, checkout or external disks:

1. Launch normally from Finder or Explorer, then choose that user's TIFF folder.
2. Read compressed TIFF data, move through several frames, import GT and confirm
   ellipsoids match the corresponding image frames.
3. Run Cell Lumen **including G2** with a compatible preset. Check Algorithm
   Monitor for actual ML execution and model identity, not just a completed UI.
4. Edit a cell, save to a writable folder and reopen the saved CSV. Test adjacent
   frames in synchronized views, lineage repair and recovery with a disposable
   test session, never with the only copy of important work.
5. Export a short MP4 and play it. Confirm expected image frames and overlays.

Keep the package report, platform details and real-data results with the release.
Existing Mac test receipts document those specific tests; they do not establish
that a newly resolved environment, Windows build or every computer is verified.

### Application store distribution is a separate release step

These commands build development/distribution candidates, **not approved App
Store or Microsoft Store submissions**. A beginner receiving a tested standalone
package should not install development tools. Store releases must additionally
complete platform identity/signing, permissions, privacy and license review,
installation/update checks and submission review.

For Mac App Store, this includes a self-contained signed app, sandbox-compatible
file access and persistent user-granted folder access. The current Local App is
not a Store submission. Windows Store packaging needs its own identity, signing
and certification checks. Follow [Store readiness](packaging/STORE_READINESS.md)
for the current gaps and official links; do not equate a successful build or
ad hoc Mac signature with store acceptance.

### If something goes wrong

| Symptom | What to do |
| --- | --- |
| `brew: command not found` | Complete Homebrew's printed shell setup, then reopen Terminal |
| `python` or `cell-genesis-studio` not found | Enter the checkout and activate `.venv`; repeat the install step if it never completed |
| `No module named cv2`, `torch`, `qtpy` or another package | In the same activated environment run `python -m pip install -e ".[g2,packaging]"`, then `python -m pip check` and the runtime check |
| Qt platform plugin error | Use the clean project environment; avoid mixing PySide/PyQt versions or copying Qt plugins from another application; include the full error in a report |
| C++ OpenCV not found, missing `.dylib` or `.dll` | Check native dependencies and architecture; the Python wheel alone does not fix a native library binding. Follow the platform guide |
| `Studio local environment is unavailable` | Restore the Local App's recorded runtime drive/path or rebuild Local against an available complete environment; distribute Standalone to other users |
| Model/resource hash check fails | Check clone/download completeness and, if the checkout uses LFS, finish `git lfs pull`. Preserve local work; do not bypass the hash check |
| `pip` cannot find a compatible distribution | Check Python version, processor architecture and network. Use the documented Python version instead of changing dependency limits |
| Dataset card has no images | Select your own TIFF folder in Gallery; neither the source repo nor standalone app supplies private TIFF data |
| macOS asks for folder access | Grant access only to the folders you intend to use, or choose another accessible folder; do not disable macOS security globally |
| Windows paths are too long | Use a short checkout/build path and follow the Windows guide for long-path support |
| Build stops for disk space | Free space on the selected build volume; preserve raw data, GT, model weights and recovery drafts |

When reporting a failure, include the command that failed, full error text,
OS/processor, source revision and whether you used source, Local or Standalone.
For Python issues include `python --version` and `python -m pip --version` from
the failing environment. For builds attach the generated build/package report.
Do not include private image data or credentials unless specifically needed.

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
| Video Export page, CSV matching or four panel rendering | [Export map](src/celluniverse_napari_app/export/README.md) |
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
