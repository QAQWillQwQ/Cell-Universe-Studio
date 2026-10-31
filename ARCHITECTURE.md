# Studio source structure and release boundaries

Feature packages introduced on October 27, 2026; shared editor controls extracted
and maintainer navigation reviewed on October 29, 2026. The resource audit below
was performed on October 17. Organizing source, validating a desktop build and
certifying a store release are separate milestones. Moving modules into feature
packages does not establish Mac App Store or Microsoft Store compliance.
No training or algorithm parameter changes are part of this organization work.

## Find the code by feature

Application Python code lives in `src/celluniverse_napari_app`. Each feature has
one directory rather than sharing a flat list of unrelated modules:

| Package | Responsibility | Starting point |
| --- | --- | --- |
| `app` | Application composition, navigation, command dispatch and workspace processes | [local_app.py](src/celluniverse_napari_app/app/local_app.py), [bootstrap.py](src/celluniverse_napari_app/app/bootstrap.py) |
| `editor` | Cell Initializer, synchronized 3D review and edit recovery | [initial_state_tool.py](src/celluniverse_napari_app/editor/initial_state_tool.py), [synced_review.py](src/celluniverse_napari_app/editor/synced_review.py) |
| `tracking` | Automatic lineage candidates, manual links and Lineage Creator | [lineage_creator.py](src/celluniverse_napari_app/tracking/lineage_creator.py), [auto_lineage.py](src/celluniverse_napari_app/tracking/auto_lineage.py) |
| `datasets` | Gallery cards, dataset source discovery and GT availability | [dataset_gallery.py](src/celluniverse_napari_app/datasets/dataset_gallery.py) |
| `annotations` | GT libraries, labels, save dialogs and file transactions | [annotation_metadata.py](src/celluniverse_napari_app/annotations/annotation_metadata.py), [gt_save_transaction.py](src/celluniverse_napari_app/annotations/gt_save_transaction.py) |
| `algorithms` | Native detection dispatch, preset bindings and execution receipts | [native_runtime.py](src/celluniverse_napari_app/algorithms/native_runtime.py) |
| `replay` | Saved algorithm demonstrations, review views and retained WebGL code | [hayes_replay.py](src/celluniverse_napari_app/replay/hayes_replay.py) |
| `ui` | Shared Qt controls, themes, glass surfaces and loading indicators | [theme.py](src/celluniverse_napari_app/ui/theme.py), [visual_style.py](src/celluniverse_napari_app/ui/visual_style.py) |
| `startup` | Startup process, wordmark animation and startup handoff | [startup_process.py](src/celluniverse_napari_app/startup/startup_process.py) |
| `runtime` | Paths, output storage, process identity and persistent diagnostics | [paths.py](src/celluniverse_napari_app/runtime/paths.py), [portable_config.py](src/celluniverse_napari_app/runtime/portable_config.py) |
| `core` | Shared cell models, geometry, I/O and matching utilities | [models.py](src/celluniverse_napari_app/core/models.py), [geometry.py](src/celluniverse_napari_app/core/geometry.py) |
| `export` | CSV matching, Video Export page and movie rendering | [Export map](src/celluniverse_napari_app/export/README.md) |
| `diagnostics` | User-facing diagnostic reports and Algorithm Monitor | [algorithm_monitor.py](src/celluniverse_napari_app/diagnostics/algorithm_monitor.py) |
| `validation` | Codec, dataset and theme acceptance probes | [dataset_acceptance.py](src/celluniverse_napari_app/validation/dataset_acceptance.py) |

### Start with the change you want to make

The package table is a map of responsibilities, not a claim that every feature
fits in one file. These routes identify the first file to read and the boundary
that owns the result:

| Change visible to a user | Read first | Follow the operation into |
| --- | --- | --- |
| Main tabs, a new page or application shutdown | `app/local_app.py` | The selected feature page; `editor/README.md` describes editor shutdown and recovery |
| Dataset card, remembered TIFF folder or first-run source choice | `datasets/dataset_gallery.py` | `runtime/paths.py`, then `editor/initial_state_tool.py::open_gallery_dataset` |
| Frame slider or playback button appearance | `ui/sequence_controls.py` | The editor supplies actual TIFF frame identities and handles loading |
| Cell picking, ellipsoid dragging or playback behavior | [editor guide](src/celluniverse_napari_app/editor/README.md) | Exact editor symbols and their regression tests are listed there |
| Save dialog, save as new, overwrite/rename or multiple destinations | `annotations/csv_save_confirmation.py` | Editor assembles the selected rows; `annotations/gt_save_transaction.py` writes them |
| Automatic lineage, trusted frames, manual relinking or family colors | [tracking guide](src/celluniverse_napari_app/tracking/README.md) | Selection, inference, review and export have different owners |
| Cell Lumen or G2 algorithm behavior | `algorithms/CellLumen/README.md` at repository root | Imported C++/Python/model resources; `src/.../algorithms` is the Studio adapter, not the detector implementation |
| Fancy/minimal style, dark/light appearance or shared controls | [UI guide](src/celluniverse_napari_app/ui/README.md) | `visual_style.py`, `theme.py`, then the named control; retain both style paths |
| Startup lettering, pen order, visibility or extra Dock icon | [startup guide](src/celluniverse_napari_app/startup/README.md) | Pen routes and vector cache, `startup_process.py`, `ui/native_growing_glass.py` and `native/` |
| Build, dependency collection or executable launch | `scripts/build_studio_macos.py`, `scripts/build_windows.py` | `packaging/`, `scripts/package_studio.py` and platform acceptance |

Paths in this table are relative to `src/celluniverse_napari_app` unless they
explicitly name the repository root. Search for the named symbol rather than
relying on a line number that changes after an edit.

### Rules for the next feature

- Name a file after the responsibility a maintainer will search for. Prefer
  `lineage_selection.py` or `gt_save_transaction.py` to `utils.py`, `manager.py`
  or a new collection of unrelated helpers.
- Put reusable calculations and data contracts below the page that uses them.
  A new lineage scoring function belongs in `tracking`, not in a button's Qt
  callback. A reusable control belongs in `ui`, not in the main window.
- Keep one owner for a state transition. For example, synchronized review calls
  the editor's edit transaction; it must not maintain a second independent
  lineage graph or bypass recovery recording.
- Pass paths, options and inputs explicitly at feature boundaries. Do not make
  a new feature depend on the developer's checkout name, home directory or a
  mounted research disk.
- Reuse the shared resource anchor and save transaction. Keep the CSV schema,
  legacy settings identity and recovery compatibility explicit when changing
  a data contract.
- Add the feature's starting point to this map and put its behavioral tests
  beside the existing related tests. Folder rearrangement is not a substitute
  for validating the operation it affects.

### Imports and resource locations

New internal code imports the canonical feature module, for example
`from celluniverse_napari_app.core.geometry import rotation_matrix`. Within one
feature, a relative import such as `from .synced_review import ...` is appropriate.
Keep feature `__init__.py` files lightweight: do not eagerly import other
features, construct widgets or load scientific runtimes there. Optional and
expensive imports should remain at the point where the existing operation needs
them; regrouping files is not a reason to change initialization order.

Six small root modules retain public compatibility names: `bootstrap`, `cli`,
`plugin`, `startup_entry`, `portable_config` and `initial_state_tool`. Their
implementations live in the feature packages. These compatibility routes keep
installed entry points, subprocess commands and existing manual callers usable;
new internal code should use the canonical paths rather than extending the
compatibility layer.

[_locations.py](src/celluniverse_napari_app/_locations.py) anchors package and
resource paths. Assets stay together under
[`resources`](src/celluniverse_napari_app/resources), at the package root. A moved
module must use the shared location helpers instead of counting its own parent
directories. Source runs, local Apps and frozen Apps use the same asset layout.

This reorganization preserves application identity, settings keys, CSV schemas,
user data locations and recovery storage. The source checkout is now named
`Cell_Universe_Studio`; the name of a checkout must not select the user's data or
silently create a different recovery workspace.

### Current limits and a safe extraction order

The large [editor implementation](src/celluniverse_napari_app/editor/initial_state_tool.py)
is still the largest maintenance constraint. The independent display values,
timelines and viewer controls now live in `ui/value_controls.py`,
`ui/sequence_controls.py` and `ui/viewer_controls.py`. Their bodies are unchanged;
old editor imports re-export the same objects. These UI modules can be imported
without importing the editor or Napari.

The editor still contains TIFF/CSV interpretation, surface construction and the `InitialStateBuilder`
widget. Its editing state, Qt callbacks, frame navigation and save/recovery
interactions are tightly connected. The existing package names are useful;
moving them again would not address this coupling.

When changing one of these areas, extract a coherent boundary in this order:

1. Remaining self-contained pure data/geometry helpers, preserving their
   existing call signatures and public import routes.
2. TIFF sequence and CSV interpretation, with tests that pin file identity,
   coordinate calibration and saved round trips before moving the code.
3. Stateful editor operations, one transaction at a time: frame loading,
   edit/undo/recovery, then save orchestration. Document the state each operation
   reads and writes before separating it from the widget.

Do not split a widget into arbitrary line ranges or a large collection of
mixins that can all mutate the same fields. That makes files shorter without
giving a human reader a reliable ownership model. A complete editor rewrite
cannot be certified safe from import tests alone; real editing, playback,
save/recovery and macOS/Windows acceptance are separate requirements. The
[editor guide](src/celluniverse_napari_app/editor/README.md) makes the current
boundaries searchable while those extractions are developed and verified.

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

Dispatch lives in [editor/initial_state_tool.py](src/celluniverse_napari_app/editor/initial_state_tool.py),
[algorithms/native_runtime.py](src/celluniverse_napari_app/algorithms/native_runtime.py) and
[runtime/portable_config.py](src/celluniverse_napari_app/runtime/portable_config.py). The normal command is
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
| Local macOS App | Verified shared Python with Qt, napari and ML | Checkout's `algorithms/CellLumen`, discovered beside the App or from its build configuration | Bundled Studio code and assets; shared environment remains required |
| PyInstaller candidate | Frozen GUI and `CellGenesisWorker` runtime | Bundled `algorithms/CellLumen` | Requires clean-machine and platform acceptance |

The installed application is `Dist/Cell Universe Studio.app` in the current
checkout. `Build Studio Mac.command` and `scripts/build_studio_macos.py` select
local or standalone assembly. Both use the same application source and features;
the location of Python and algorithm dependencies differs. Older frozen
candidates do not automatically acquire later GUI changes.

`Update Cell Universe Studio.command` builds and verifies the local App before
installing it. `Install Latest Studio.command` and
`scripts/publish_latest_macos_app.py` retain the older launcher workflow; neither
is an App Store updater. Do not copy an arbitrary candidate over `Dist` to bypass
the build, source identity and editor shutdown checks.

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
| `src/celluniverse_napari_app` | The 14 feature packages above, shared resource anchor and public compatibility routes |
| `algorithms/CellLumen` | Imported algorithms, versioned presets and models |
| `native` | Studio native build targets |
| `scripts` | Maintained developer, validation and release entry points |
| `tests` | Automated checks with explicit scope |
| `packaging`, `.github/workflows` | Frozen assembly, platform templates and CI |
| `output`, `tmp` | Retained historical local output; never runtime source or new build staging |
| `Dist` | Latest installed local app, not a staging area |

New experiments and build candidates follow [AGENTS.md](AGENTS.md): experimental
work belongs on T9 under `1️⃣🧪Experiment🔬`, and build candidates and caches under
`⎔Cell_Universe_Studio_App_Biuld`. Their required runtime resources are preserved
separately from reproducible caches.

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
