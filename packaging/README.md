# Standalone distribution

The ordinary source checkout and a self contained desktop build are different
deliverables. `scripts/package_studio.py` freezes Python, Qt, napari, ML runtime,
weights, algorithm sources and presets into one candidate. It never installs to
`Dist`, publishes to a store, or declares a candidate approved for distribution.
The old local macOS launcher is still available while this route is validated.

## Build

Use **one Python 3.11 or later environment** for GUI, ML and packaging. An
environment with napari but without torch cannot produce a standalone build.

```sh
python -m pip install -e ".[g2,packaging]"
python scripts/package_studio.py --check-environment
python scripts/package_studio.py --output output/packages/PLATFORM_BUILD_ID
```

For a small system disk, choose an external drive explicitly. Check the estimate
without starting a build, then use that same new directory:

```sh
python scripts/package_studio.py --plan --output "/Volumes/External/Studio/build_20261019"
python scripts/package_studio.py --output "/Volumes/External/Studio/build_20261019"
```

`dist`, work files, temporary files, PyInstaller, Numba and plotting caches stay
under that output directory. An existing nonempty `dist` is never overwritten;
choose a fresh directory, or explicitly finalize it with `--prepare-existing`.
The preflight requires 8 GiB free for a full build (2 GiB for finalization).
The current CPU GUI/ML app is estimated at 2-3 GiB; dependency versions may change
this. Dataset TIFFs and user annotations are not included. Windows CPU packages
and macOS packages are separate native builds, not one cross-OS executable.

Share the entire Mac `.app`, or the entire Windows application folder / signed
installer. Copying only the Windows EXE loses its runtime. Recipients should not
need Python, Conda, compilers or this repository. Compatible OS/CPU, graphics
drivers, memory and file permissions are still required; no build can guarantee
working on literally every possible computer environment.

Generated `algorithms/CellLumen/runtime/platform_*` directories are excluded by
default, even when local experiments exist. To package one deliberately selected
platform experiment, supply its exact generated directory:

```sh
python scripts/package_studio.py --output output/platform-candidate --platform-candidate algorithms/CellLumen/runtime/platform_TARGET_DIGEST
```

The directory must be a direct `runtime/platform_*` child with generated
provenance. Other experiments remain excluded. This does not promote the
candidate to a stable release or validate historical equivalence. The same
explicit option is required when finalizing it with `--prepare-existing`.
The signed payload records this selection in `selected_platform_candidate.json`;
the frozen UI lists these candidates and chooses its generated G2 copy. It keeps
the UNVERIFIED status visible instead of silently selecting a historical Mac
binary on Windows. A missing or invalid selection receipt fails closed.

Build on the target OS and CPU architecture. Native backend build and comparison
receipts must be prepared before packaging. A historical Mac binary is not a
verified Windows binary. Cross platform equivalence must be measured; failing
backend identity checks must never be changed into a silent fallback.

`packaging/studio.spec` uses PyInstaller in directory mode on Windows. On macOS
it assembles the App directly, avoiding a second full payload directory during
the build. Temporary native library processing still uses disk space. The GUI executable has
no console. `CellGenesisWorker` is a console executable using the same bundled
Python libraries; native ML subprocesses communicate with it through stdin and
stdout. It accepts historical `-E -B bundled_script.py` calls and the explicit
`--studio-python bundled_script.py` command. Scripts outside the bundled
algorithm directory and arbitrary `-c` commands are rejected.

The worker's `--studio-self-test` imports scientific dependencies and exercises
Torch/NumPy exchange, checkpoint serialization, SciPy operations and OpenCV.
This is a runtime smoke test, not a claim of algorithm accuracy. The packager
clears external Python and algorithm environment overrides before this test.
The launcher also binds the bundled FFmpeg encoder and Qt binding, rather than
accepting a different developer runtime from the recipient's shell. A bounded
`--studio-gui-self-test --report PATH` checks Qt/napari layers, bundled widgets
and Unicode annotation serialization separately; offscreen success is not a
real graphics-driver or clean-machine startup certification.
Both runtime and offscreen GUI checks are required by the packager. The two
napari modules with cached Numba kernels are shipped as real Python source
rather than PYZ-only bytecode so cache locators work. JIT acceleration remains
enabled; it is not disabled to make startup pass.

The local NumPy hook is based on PyInstaller 6.22.3, with its license header
preserved. It only uses `conda_support` in a pure Conda environment, where
PyInstaller actually exports that helper. A venv layered over Conda still uses
native dependency scanning; the final library audit and runtime probe remain
required. Test and benchmark modules are excluded from broad GUI module discovery.

On macOS, the native C++ dependency closure is copied into
`Contents/Frameworks/CellLumenLibraries` and linked with explicit relative paths.
This keeps its TIFF/OpenCV versions separate from similarly named Python wheel
libraries. Preparation records original and packaged library hashes in
`native_dependency_versions.json`; conflicting names inside the native closure
stop the build. Both Resources and Frameworks algorithm trees are recognized
inside the same frozen App, while external symlink targets remain rejected.
A frozen Python import test is insufficient: run real TIFF detection and verify
ML receipts before calling a preset usable in the packaged application.

## Resource identity

PyInstaller rewrites native dependency paths to use packaged libraries. That
changes binary bytes. `bundle_artifacts.json` records the original and packaged
SHA256 for those dependency relocations. Recognized neural package manifests,
including generated `manifests/<digest>.json` files, receive the relocated
`components.ledger` checksum. Provenance fields such as `source_ledger_sha256`
stay unchanged, as do original YAML and repository files. The final application
signature must cover this mapping. A new native
algorithm build must not be represented as mere dependency relocation.

The package contains `python_dependencies.json`, an inventory for license and
dependency review. An inventory is not legal permission. In particular, decide
GPL compatible distribution or a valid commercial license for PyQt before
external release. Confirm source, checkpoint and training-data distribution
rights separately. Unknown licenses remain unresolved release gates.
`source_snapshot.json` captures source and UI asset hashes before freezing and
checks they remain unchanged afterward. Existing outputs without an original
record are explicitly marked as observed afterward. A separate
`frozen_python_source.json` compares every compiled Studio Python module and
launcher in both executables against current source; missing or changed modules
fail packaging. Only embedded filename metadata is normalized. This prevents
calling an older executable current just because its filename was updated.

The loading orb's original HTML, metadata and transparent PNG ZIP are package
data, including in wheels and frozen Windows builds. The packager verifies all
360 PNG checksums, dimensions, RGBA headers and pixel stream structure, plus
the HTML and complete ZIP hashes before freezing. After sealing it requires
all three bundled files to be byte-identical to the source snapshot. Missing,
truncated or stale animation assets fail the build instead of silently falling
back to another visual. These checks are offline build gates, never frame
navigation or rendering work.

Current metadata explicitly says `native_css_reconstruction`: the user approved
an approximation after browser capture was unavailable on the build host.
`scripts/render_orb_loader_native.py` regenerates it using Pillow and NumPy;
`scripts/render_orb_loader.py` retains the deterministic browser capture route
for a host where isolated Chrome can run. Neither script is used by the shipped
loader and no new browser dependency is required. GUI-thread imports and GPU
uploads may still pause native animation temporarily.

## macOS distribution

### Required codec and dataset checks

Studio uses imagecodecs for TIFF LZW, Deflate and PackBits and for Zarr Zstd and
Blosc. The reader is pinned to tifffile 2023.4.12, tested with NumPy 1.x codec
builds; an import-only check cannot detect incompatible codec APIs. Build
preflight and the frozen self test now decode real in-memory compressed samples,
and the frozen test verifies loaded native codec modules come from the bundle.
The spec explicitly collects imagecodecs native submodules loaded by name.
No separate numcodecs install is needed by Studio's Zarr reader.

Create explicit read-only cases from this machine's Gallery settings:

```bash
PYTHONPATH=src python scripts/prepare_dataset_acceptance.py --output /path/to/cases.json
PYTHONPATH=src python scripts/package_studio.py --output /path/to/new-build --dataset-cases /path/to/cases.json
```

Paths remain in external test inputs, never hard coded into the app. Each case
fully reads its chosen image and label TIFF, computes label centers, and reads
all GEFF node arrays. Source and frozen pixel hashes, shapes, IDs and centers
must match. This is not an assertion that every frame or the real GPU UI was
tested. A tester on another Mac or Windows can supply their own cases JSON.
Never install a release with a failed codec, source-identity or dataset report.

PyInstaller signs nested code before the resource mapping is prepared. The
packager then signs only the outer app and verifies every bundled algorithm
resource, including model checkpoints, against its expected checksum. Signing
with `--deep` after preparing the mapping is prohibited because it could change
the recorded native hashes. Developer ID delivery must likewise sign nested
code first, refresh the mapping, then sign the outer app. It requires the owner's
distribution identity, hardened runtime, notarization through `notarytool`,
stapling and a Gatekeeper check on a clean Mac. Do not reuse the local installer
script as an App Store updater.

The Mac App Store route additionally needs an Apple Developer account and App
Store Connect record, sandbox validation, security-scoped file access for selected
TIFF/output folders and persistent bookmarks, child-process inheritance checks,
appropriate nested helper signatures, and privacy-manifest review. Entitlement
templates in `macos/` are starting points; copying them does not establish that
the application works under the sandbox. The PyInstaller worker, QtWebEngine
helpers and native backend all need to be exercised under the actual sandbox.
Do not submit the current candidate as already App Store compliant.

The packager reads deployment targets from every Mach-O library/executable,
checks CPU slices, and sets `LSMinimumSystemVersion` to the highest real
requirement. The result is embedded in `macos_compatibility.json`. Changing the
Info.plist alone cannot make a macOS 26 backend run on an older system. Older
macOS and Intel releases require compatible native builds and their own tests;
an Apple Silicon candidate is not a universal Mac binary.

Official references:

- https://developer.apple.com/app-store/review/guidelines/
- https://developer.apple.com/documentation/security/app-sandbox
- https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution

## Windows distribution

Build the native backend and frozen application on Windows, then test on a
machine without Python, Visual Studio, Conda or development repository access.
ML must actually run; a pure brightness fallback does not pass the G2 test.

From a Windows SDK developer shell, prepare an unsigned MSIX with real Partner
Center identity and publisher values:

```powershell
./packaging/windows/make_msix.ps1 -AppFolder "output/standalone/dist/Cell Universe Studio" -IdentityName "YOUR_RESERVED_IDENTITY" -Publisher "CN=YOUR_PUBLISHER" -PublisherDisplayName "Your publisher" -MaxVersionTested "ACTUAL_TESTED_WINDOWS_VERSION" -Output "Studio.msix"
```

Sign with the owner's certificate, run the Windows App Certification Kit,
install/uninstall as a normal user, and test file selection, saving, worker
launch, detection and replay. The script does not invent a publisher identity,
upload a package, or claim Store acceptance. The Store also supports certified
EXE/MSI submission, but this repository's new route currently prepares MSIX.
See [Windows candidate checks](windows/README.md) for the native CI pipeline,
runtime isolation probe and optional hashed real-TIFF acceptance cases. Merely
having this workflow in the repository is not a passed Windows execution.

Official references:

- https://learn.microsoft.com/en-us/windows/apps/publish/
- https://learn.microsoft.com/en-us/windows/msix/packaging-tool/create-app-package

## Release status

Use `release-gates.example.json` to record outstanding work. Keep credentials
outside Git. UI and unit tests, native equivalence tests, packaged runtime tests,
real detection on each supported YAML/platform, and store acceptance are separate
claims. Record evidence for each. `production_eligible` stays false in candidate
reports until a separately reviewed release has passed its platform gates.
