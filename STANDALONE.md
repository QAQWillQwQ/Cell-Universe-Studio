# Run Studio from one repository

Studio now includes the Cell Lumen source and preset resources under
`algorithms/CellLumen`. You do not need the parent CellUniverse checkout to read
these resources. Model weights were copied with their original hashes; the
historical packages were not replaced or retrained.

This is a developer setup, not an application store release. Python dependencies
and native development libraries still need installing. The published native
binaries currently included with the seven presets are macOS arm64 binaries.
The Windows source port and CI need successful Windows execution and numerical
acceptance before those historical presets can be called supported on Windows.
Building a new executable does not automatically establish that acceptance.

## macOS developer setup

Use Python 3.11 or newer in a fresh virtual environment. Run commands from the
Studio repository root. On Apple Silicon, use an arm64 Python interpreter.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[g2]"
python scripts/setup_standalone.py --check --require-tracked
cell-genesis-studio
```

The `g2` extra is required for neural inference. A plain GUI installation without
PyTorch is insufficient for G2. The check imports compiled dependencies and
exercises the Torch/NumPy bridge, checkpoint loading, SciPy solver and OpenCV.
It does not install anything, run inference, modify weights or alter release
bindings. A successful check is not proof of accuracy or clean-machine support.
`--require-tracked` also verifies that the imported algorithm source and every
published model asset are in **Studio's** Git index, with no unexpanded Git LFS
pointers. Omit this option for a source ZIP without `.git`; the normal resource
hash checks still apply. This protects against a developer's local model file
being available on their computer but missing from a teammate's clone.

The original macOS native executables reference Homebrew OpenCV. For local
source development, install the compiler tools and matching native dependencies:

```sh
xcode-select --install
brew install cmake opencv libomp
python scripts/setup_standalone.py --build --check
```

Homebrew is a development prerequisite, not an acceptable runtime requirement
for a self-contained store package. `--check` inspects binary format and
architecture; it does not resolve every transitive dynamic library. A real
Auto Detect run must still complete on the target machine.

### Build a Mac app on your own computer

Both build modes use the same Studio source and features. **Local** stores a
reference to your complete Python environment and this checkout's algorithm
folder; keep both at those locations. **Standalone** bundles the Python worker, scientific packages, native detectors
and their libraries inside the app. The Monitor creates each run in the selected
session folder. Select your own TIFF data after launching.

A macOS standalone build runs its candidate from a second directory with spaces
in the path. Its Monitor must process two synthetic TIFF frames, finish a temporal
transition and export a CSV. The test denies network access and reads from the
developer environment, then checks the actual dynamic libraries loaded by the
worker and detector. The build records the result in `package_report.json`
under `full_monitor_run`. A passing report covers the tested workflow on the
build machine. Distribution also requires clean Mac acceptance for the supported
hardware and OS, including the GUI, other algorithms and video export.

On a new developer computer, explicitly choose an existing output folder and
the Python environment you just installed. A complete standalone build needs
at least 8 GiB free on its output volume. Native glass is available on macOS 26;
the current local launcher requires macOS 26. Use the separately checked
standalone compatibility policy for other macOS versions.

```sh
python -m pip install -e ".[g2,packaging]"
mkdir -p "$HOME/StudioBuilds"
python scripts/build_studio_macos.py --mode local \
  --python "$PWD/.venv/bin/python" --build-root "$HOME/StudioBuilds" --install

# Or build a distributable candidate, without replacing Dist:
python scripts/build_studio_macos.py --mode standalone \
  --python "$PWD/.venv/bin/python" --build-root "$HOME/StudioBuilds"
```

On macOS a successful standalone build also creates `Cell-Universe-Studio-macOS.zip` in the
candidate directory. Transfer that archive, expand it, and drag **Cell Universe Studio.app**
into Applications. The TIFF inputs and saved annotations come from the user. The release
report records the archive hash, supported macOS version and the relocated Monitor test.
These candidates use ad hoc signing; public Developer ID distribution is a separate release step.

The local installer refuses to replace a running app; save and quit it manually.
To resume installing an already checked candidate, use the same `--build-root`
plus `--mode local --install-existing --output "/full/path/to/candidate"`.

`Build Studio Mac.command` now prepares a private Python 3.12 environment on
new supported Macs, installs the Studio dependencies declared in
`pyproject.toml` (including napari, Python OpenCV, PyQt, Torch and the packaging
tools), checks them, then runs the selected build mode. No separate napari app
or special "napari Python" download is needed. It also installs Homebrew OpenCV,
libomp and CMake for the native backend. Python's `cv2` wheel alone does not
provide the OpenCV dynamic libraries used by that backend.

The supported automatic path currently requires **Apple Silicon, macOS 26+,
Apple Command Line Tools with the macOS 26 SDK, Homebrew, internet access and
sufficient disk space**. Apple and Homebrew installation may require a system
confirmation or administrator password; those first-time steps cannot be
silently completed by Studio. The command opens Apple's tools installer when
missing and explains how to install Homebrew, then can be run again. Intel and
Rosetta are rejected early because the shipped scientific backends are arm64.
This is automation of setup, not a claim that an untested clean Mac has passed
scientific or GUI acceptance.

Choose an existing dedicated build folder when prompted. The managed Python,
download caches and candidates stay under that folder. A successful dependency
installation is reused until `pyproject.toml` changes. Existing user-selected
Python environments are checked without pip changes. `CELL_GENESIS_BUILD_PYTHON`
selects such an environment, and `CELL_GENESIS_BUILD_ROOT` selects storage. On the
maintainer's workstation the T9 build root and verified shared Python remain the
default, with no silent system-disk fallback and no dependency upgrades.

The same setup can be invoked from a Python 3.12 terminal:

```sh
python3.12 scripts/bootstrap_studio_macos.py --mode standalone --build-root "/path/to/StudioBuilds"
```

The preflight recursively resolves native libraries (including transitive
dependencies and loader run paths) required by the shipped
backends. Even after automatic `brew install` succeeds, a fresh Mac can still
fail this gate if Homebrew no longer supplies the exact native library version
required by a historical backend. Such a build needs matching libraries or a
separately validated backend release; this script does not silently rebuild or
rebind scientific presets. Homebrew versions can change; a newer OpenCV cannot be renamed to
impersonate an older library. Missing models, unexpanded Git LFS pointers,
incompatible library versions or an incomplete checkout stop the build with an
error, without changing any scientific release binding.

Do not distribute a local app or a Python wheel as a full standalone release;
the wheel does not include the outer `algorithms/CellLumen` source tree.

## Windows developer setup

For the Windows 11 x64 local build, after pulling **this Studio repository**,
double click **`Build Studio Windows.cmd`**. The complete instructions, storage
requirements, dependency setup and test limitations are in
[Windows packaging](packaging/windows/README.md#double-click-build-on-windows-11-x64).
After a successful build, **`Run Studio Windows.cmd`** opens that checked app.
No parent CellUniverse repository is required. These helpers do not pull Git or
replace `Dist`; save work before closing any previously running app.

Use a Python 3.11+ x64 environment and a matching C++ toolchain. From PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[g2]"
.\.venv\Scripts\python.exe scripts\setup_standalone.py --resources-only --require-tracked
.\.venv\Scripts\python.exe scripts\setup_standalone.py --check
```

The last command currently reports the historical Mach-O backends as incompatible
with Windows. This is intentional. It must not run a different backend or disable
ML while presenting the same preset as verified.

For native source work, install CMake, Visual Studio C++ build tools and an OpenCV
CMake development package of the same architecture. Pass the actual directory
containing `OpenCVConfig.cmake`, for example:

```powershell
.\.venv\Scripts\python.exe scripts\setup_standalone.py --build --resources-only --cmake-arg="-DOpenCV_DIR=C:\path\to\opencv\build"
```

`--build` configures the standalone `native/CMakeLists.txt` with the imported
algorithm root and places the build in `algorithms/CellLumen/build`. It builds
`celluniverse` and `standalone_candidate_ledger_audit` in Release mode. When Visual
Studio places executables in `build/Release`, the setup script also stages those
new executables directly in `build` for Studio's default runtime. Nothing is
copied over an original pinned runtime executable. A platform release needs its own attested executable and
ledger, derived manifests, corresponding YAML bindings, and actual output
verification before historical presets can be enabled on that platform.

### Optional experimental platform copies

After a successful native build, developers can explicitly create separate
platform candidates. This does not enable them automatically or change the
seven historical presets. On Windows:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_platform_presets.py --algorithm-root algorithms/CellLumen --binary algorithms/CellLumen/build/celluniverse.exe --ledger algorithms/CellLumen/build/standalone_candidate_ledger_audit.exe
```

On macOS, use the same command with `python` and omit the `.exe` suffixes.
The script prints the new locations and creates
`runtime/platform_<system and architecture>_<content hash>/presets/UNVERIFIED_*.yaml`.
The native executable and ledger have new hashes. Model weights, normalization
and inference source retain their original hashes; the derived model package
manifest records the new ledger, and the Hayes candidate references the derived
G2 YAML. Provenance is recorded beside the candidates.

These are **experimental candidates, not stable releases or recommended G2
replacements**. Explicitly select one through Studio's custom configuration
picker when running platform acceptance tests. Successful generation establishes
resource bindings only. It does not establish numerical equivalence, ML accuracy,
lineage accuracy, Windows GUI support or store acceptance. Do not remove the
UNVERIFIED status until the required comparisons and clean-machine runs pass.
`setup_standalone.py --check` still checks the original seven backends and will
correctly report their historical Mach-O binaries as incompatible on Windows.

## What the resource check covers

```sh
python scripts/setup_standalone.py --resources-only --json output/resources.json
python scripts/setup_standalone.py --check --json output/environment.json
```

The resource check reads the local `portable_releases_manifest.json`, verifies
its listed file hashes, loads all published YAMLs, checks their resource pins,
and verifies every file declared by each neural package manifest. The configured
ledger hash must also agree with the neural manifest. Missing or changed files
fail the check. No search of sibling repositories, T9 or your home directory is
used by this checker.

The seven published presets retain separate identities:

| Preset | Runtime |
| --- | --- |
| UnifiedPixelDispatch Stage v1, v2 and v3 | Historical brightness backend |
| Ultimate 20260930 | Historical neural stage, epoch 60 checkpoint |
| StageReview Clean300 20261001 | Historical selection model, epoch 300 checkpoint |
| G2GeometrySelectionRelation 20261004 | Expanded108 selection300 + relation300 checkpoint |
| Purturb ResidualCost 20261012 | Experimental Hayes sequence runner, using native brightness detection |

The filenames in `algorithms/CellLumen/config/Yaml_Cell_Illuminate` are the exact
original filenames. The word "CurrentBest" in a historical filename is not a new
accuracy claim. The G2 package has 108 training frames and no held-out frames in
its release metadata. Its model package remains a research stage.

Additional historical configurations and research scripts are preserved under
`algorithms/CellLumen/config` and `scripts`. Their presence is not evidence that
every archived experimental pipeline can execute without its original inputs.
The seven portable presets above have an explicit checked resource closure.
Biohub configurations that review frozen full-pipeline results still require
those user-provided result files; those files are not recreated by cloning code.

## Move or rename a YAML safely

A published YAML uses `celluniverse://` resource identities. Its location does
not determine its model package. Check a renamed copy against the local algorithm
root explicitly:

```sh
python scripts/setup_standalone.py --resources-only --algorithm-root algorithms/CellLumen --preset "/path/to/renamed preset.yaml"
```

The command leaves the YAML unchanged. The tests also copy the resource closure
to a temporary independent checkout, move G2 outside it and verify resolution
without access to the parent repository. Changing an imported module or model
hash correctly makes this check fail.

Do not delete a hash to make a new build run. G2 and Clean300 validate the ledger
inside both YAML and model package metadata. A new platform build requires a new
manifest that records the parent release and preserves the exact checkpoint,
normalizer, shape settings and inference source identities. Hayes also pins its
source G2 YAML, so its binding must be handled consistently.

## Supporting features

FineShape uses the imported prototype scripts and their sibling imports. The
BioPhysics route uses its rolling, pending repair and mask exporter helpers.
These are source resources; user TIFFs, annotations and private result datasets
are not supplied by the repository.

Video export additionally requires a working encoder. WebGL Tracks includes a
static inTRACKtive frontend under `resources/intracktive`; it starts a loopback
HTTP server and does not require Node.js, npm or the sibling inTRACKtive checkout.
Packaged apps refuse pip/npm installation. Source developers can still choose a
custom frontend checkout. The selected local Zarr directory is served by itself,
without exposing its parent or symlink targets outside it.

The frontend bundle includes its MIT license, dependency notices and a file hash
manifest. It was imported from an existing local build; the recorded source
commit is provenance, not proof that the bundle was rebuilt from that commit.
Opening the frontend with no data selection uses its online CZ Biohub demo;
local Zarr data can instead be selected and served explicitly. Documentation may
load external scripts. Real browser rendering, large Zarr loading and GPU
interaction still need target-platform verification. The exact FFmpeg build,
PyQt and frontend dependencies need their corresponding distribution rights.

## Validation and release boundaries

Run the focused resource tests without launching a GUI:

```sh
python -m unittest discover -s tests -p test_standalone_resources.py
python -m unittest discover -s tests -p test_webgl_standalone.py
```

The WebGL tests verify packaged asset hashes, frozen dependency guards, server
selection and file scoping. Live loopback tests skip explicitly when the test
sandbox prohibits socket binding; those skips are not a successful browser test.

Before distributing a supported platform build, validate at least:

1. Fresh checkout with no parent C++ repository and no developer environment overrides.
2. Every published preset, including a moved and renamed copy, on real TIFF input.
3. G2 receipt confirming ML actually applied where eligible; no silent fallback caused by a broken environment.
4. Exact reference comparisons where applicable, plus explicitly defined numerical tolerance for platform differences.
5. FineShape, annotation save/load, replay, video and WebGL routes included in the release.
6. Clean-machine startup, file permissions and GPU interaction on every advertised architecture.

Current source migration and static checks do not provide those full acceptance
results. Windows CI configuration is not a passed Windows test. Historical
macOS validation is not evidence for a freshly rebuilt Windows backend.

App store preparation additionally requires a self-contained runtime, appropriate
signing, macOS sandbox and user file access validation, platform packaging and
real store review. A developer account, distribution identity, privacy/support
metadata and license decisions must come from the project owner. PyQt commercial
rights are not supplied by this repository; an appropriate open-source license
or commercial authorization is needed for the intended distribution. Do not
claim App Store or Microsoft Store readiness from a successful local build.
