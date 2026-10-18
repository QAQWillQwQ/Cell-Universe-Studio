# Studio runtime and release boundaries

Implementation audited on October 17, 2026. Source migration, a developer
installation, and a certified store build are different milestones. No training
or algorithm parameter changes are part of this organization work.

## What Auto Detect runs

```mermaid
flowchart TD
    A[User selects TIFF and YAML] --> B[Check preset binding and resource hashes]
    B --> C[Write resolved YAML in a new run folder]
    C --> D[Qt QProcess starts the bound C++ executable]
    D --> E[Cell Lumen brightness detection]
    E --> F{Neural controller enabled and eligible?}
    F -->|Yes| G[Python worker loads pinned model and supporting files]
    G --> H[Candidate selection and relations]
    H --> I[CSV and execution receipts]
    F -->|No| I
    I --> J[Studio checks result and displays editable cells]
```

Dispatch lives in `initial_state_tool.py`, `native_runtime.py` and
`portable_config.py`. The normal command is
`celluniverse --cell-lumen TIFF OUTPUT RESOLVED_YAML CSV`. Optional initial
priors are used only by routes that explicitly require them. Clicking Auto
Detect does not compile C++, generate a Python program for each frame, or train.

Portable YAMLs contain a `studio_runtime` binding and `celluniverse://` resource
identities. They can be moved or renamed: their location does not select their
model. Studio resolves resources against its algorithm tree, checks hashes and
platform compatibility, and creates a separate config with concrete paths.
The original YAML is unchanged. Missing or incompatible resources fail
explicitly instead of silently selecting a different algorithm.

The C++ neural controller invokes its configured Python worker. G2 uses the
checkpoint, normalizer, shape settings, endpoint, candidate ledger and package
manifest together; copying only a `.pt` file is insufficient. Worker and bridge
receipts distinguish actual ML application from brightness output or fallback.
Exit code zero alone does not prove ML ran. Hayes demo YAMLs use the separate
multi-frame sequence/replay route. GT is for subsequent evaluation and review,
not inference selection.

## Three ways to run Studio

| Deliverable | Python and scientific libraries | Algorithm location | Boundary |
| --- | --- | --- | --- |
| Source checkout | Installed developer environment | `algorithms/CellLumen`, unless explicitly overridden | No sibling C++ checkout needed for seven portable closures; dependencies still required |
| Local macOS launcher | External Python/Conda with Qt, napari and ML | `Contents/Resources/CellLumen` for portable presets; helpers for default route | Convenient local app, not self contained |
| PyInstaller candidate | Frozen GUI and `CellGenesisWorker` runtime | Bundled `algorithms/CellLumen` | Requires clean-machine and platform acceptance |

The `Dist/Cell Genesis Studio.app` audited on October 17 is the local launcher.
The October 15 `standalone_gt_fix_20261015` candidate is a frozen app with a
larger runtime payload. Their sizes describe different contents. Later GUI
changes are not automatically present in an older frozen candidate.

`Install Latest Studio.command` uses `publish_latest_macos_app.py` and prepared
local launcher builds in `output/builds`. It does not install PyInstaller
candidates and is not an App Store updater. Do not copy an arbitrary candidate
over `Dist` to bypass this distinction.

Frozen launch clears external runtime overrides. Its worker only accepts bundled
algorithm scripts, not arbitrary `python -c` code. Native dependency relocation
is recorded in `bundle_artifacts.json`. A newly compiled algorithm is a new
platform candidate, not a relocation of a previously verified executable.

## Source and model migration

`algorithms/CellLumen` contains imported C++ source, headers, libraries, scripts,
presets and runtime/checkpoint resources. `SOURCE_IMPORT.json` records the import;
`portable_releases_manifest.json` identifies seven portable resource closures.
The original research repository and checkpoints were preserved.

Registered presets are v1, v2, v3, Ultimate, StageReviewClean300,
G2GeometrySelectionRelation and Purturb ResidualCost. The G2 selection300 and
relation300 checkpoint retains SHA256
`3258c35b6b89acd3447f65e3817d512bf06e491857dc4fbbb317f5a49b6aacd0`.
Other releases keep their own bindings. See [STANDALONE.md](STANDALONE.md).

The October 17 static audit passed 242 resource hash checks across all seven
presets. This is not real detection on every YAML/platform. Some archived
Biohub configurations still need external result datasets. Historical verified
executables are macOS arm64. Windows source support, CMake targets, platform
candidate generation and CI exist, but Windows execution and numerical
acceptance are pending. Removing checksum checks does not make a Mach-O binary
work on Windows; a tested Windows build needs its own explicit release binding.

## Repository responsibilities

| Location | Responsibility |
| --- | --- |
| `src/celluniverse_napari_app` | GUI, dispatch, data access, rendering and replay |
| `algorithms/CellLumen` | Imported algorithms, versioned presets and models |
| `native` | Studio native build targets |
| `scripts` | Maintained developer, validation and release entry points |
| `tests` | Automated checks with explicit scope |
| `packaging`, `.github/workflows` | Frozen assembly, platform templates and CI |
| `output` | Ignored local results/evidence/builds, never runtime source |
| `Dist` | Latest installed local app, not a staging area |

The ordinary Python wheel ships GUI assets, nested background animations and
design notices. It is not a standalone algorithm distribution. PyInstaller
collects the runtime and algorithm resources separately; it does not collect
the research `output` folder.

## Remaining release acceptance

Separate native and ML processes are compatible with a professional desktop
architecture; they do not need rewriting into the GUI language. Release work
still required:

1. Real TIFF validation on each advertised OS/architecture and YAML, including
   moved YAMLs, actual ML receipts, reference results and specified tolerances.
   Windows results are pending.
2. Clean-machine startup and GUI validation: GT discovery, annotation
   save/recovery, detection, replay, video and WebGL. Source harness tests cannot
   establish these GUI properties.
3. Mac App Store sandbox behavior, security-scoped folders and persistent
   bookmarks, helper inheritance and QtWebEngine/native/ML subprocesses.
   Entitlement templates alone do not implement or verify these behaviors.
4. Owner signing identities, store records and metadata, correctly signed
   helpers/packages, Windows MSIX installation and platform certification.
   Developer ID notarization is a separate macOS distribution route.
5. License and privacy review for PyQt, FFmpeg, frontend dependencies, source,
   checkpoint redistribution and training-data rights. A notice inventory is
   evidence, not permission where rights are missing.

Candidate reports keep `production_eligible: false`. No verified Windows run or
completed store submission is established by this audit. Follow
[packaging/README.md](packaging/README.md) and its official platform references.
Use [DEVELOPMENT_OUTPUT.md](DEVELOPMENT_OUTPUT.md) for the archive and reusable
probe. Process execution, GT accuracy, reference equality, training
generalization and store certification remain separate results.
