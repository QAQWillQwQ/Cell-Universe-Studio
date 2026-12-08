# Complete monitored algorithm

This directory contains the complete algorithm used by Studio's Algorithm Monitor.
It includes initialization from TIFF or an explicitly reviewed CSV, perturbation,
tracking, six image model scene review, all eight downstream stages, volume review,
CSV export, timing and the human correction barrier. New runs do not need the
separate CellUniverse source checkout.

The scientific implementation is Python orchestration and numerical code plus the
pinned C++ Cell Lumen detector. Napari consumes the resulting geometry; it does not
require the detector to be rewritten in Python. The non-ML monitored workflow makes
a separate brightness configuration and disables `neuralController`. Auto Detect's
ML workflow remains separate and retains its own presets.

## One maintained algorithm (2026-11-21)

The production direction is the complete mixed Python and C++ implementation.
The separate all-C++ migration remains preserved research code, not a second
production implementation to keep in sync. Its runnable entry and component tests
do not establish complete downstream equivalence.

Scientific changes have one editable source: the CellUniverse repository's `C++/`
scripts, configurations and detector sources. Despite that directory name, the
complete orchestration is Python. Studio's `engine/` is a generated, versioned
release copy of that source; update it with `vendor_full_pipeline.py`, not parallel
manual edits. Studio owns the UI, process adapter and platform packaging. Native
packaging adaptations must preserve the scientific implementation and are not an
independent tracking algorithm. An installed release does not read the upstream
checkout to execute the default Monitor pipeline.

Monitor uses `incremental_full_mixed`: every transition completes all eight
downstream stages, with accepted history available to temporal evidence. The
refinement stages operate on that transition. This supports human correction
without changing accepted frames; it is not a claim of equivalence to historical
offline batch refinement over a whole sequence. The Pos0 parity receipt compares
the same incremental workflow before and after bundling.

Language changes are not a release requirement. A future measured optimization
may replace an individual kernel after scientific validation, without maintaining
two independent full pipelines. See [Store readiness](../../packaging/STORE_READINESS.md)
for the remaining distribution work; the current local application is not a
self-contained Store build.

## Where to look

| Responsibility | Location |
| --- | --- |
| Application boundary and runtime selection | `../../src/celluniverse_napari_app/runtime/full_pipeline_engine.py` |
| Frame session control, review, accept and resume | `engine/scripts/assisted_pipeline.py` |
| Full stage dispatch and completion checks | `engine/scripts/run_cell_universe_pipeline.py` |
| Candidate generation, perturbation and initial tracking | `engine/scripts/hayes_hierarchy_runtime.py` |
| Six image models and historical identity review | `engine/scripts/hayes_scene_review_runtime.py` and `engine/scripts/hayes_tracking/scene_*.py` |
| Supporting geometry and evidence calculations | `engine/scripts/hayes_tracking/` and `engine/scripts/hayes_joint/` |
| Scientific default | `engine/config/experimental/Cell_illuminate_TemporalOwnershipReview_20261207.1939.yaml` |
| Volume calibration | `engine/scripts/validation/volume_review_20261118/calibration_policy.json` |
| Pinned detector executable | `engine/runtime/cell_lumen_g2_expanded108_s300r300/native/` |
| Existing detector source and platform build | `../CellLumen/src/`, `../CellLumen/includes/`, `../../native/CMakeLists.txt` |
| Every imported file and its purpose | [FILE_MAP.md](FILE_MAP.md) |
| Exact byte hashes, upstream revision and dirty files | [SOURCE_IMPORT.json](SOURCE_IMPORT.json) |

## Execution order

The first observation initializes geometry and identities. A temporal transition then
runs detection, candidate perturbation, initial assignment and scene review, followed
by these eight stages in order:

| Stage | Python module | Responsibility |
| --- | --- | --- |
| 1. Temporal | `hayes_temporal_runtime.py` | Events and support across neighboring frames |
| 2. Joint | `hayes_joint_runtime.py` | Joint refinement of related bodies |
| 3. Texture | `hayes_texture_runtime.py` | Image texture and center refinement |
| 4. Family | `hayes_family_pose_runtime.py` | Family geometry and pose consistency |
| 5. Transient | `hayes_transient_runtime.py` | Short branches and artifact evidence |
| 6. Supported continuation | `hayes_supported_center_runtime.py` | Recovery of supported continuing objects |
| 7. Ownership | `hayes_ownership_runtime.py` | Object identity and body ownership |
| 8. Evidence | `hayes_evidence_runtime.py` | Final evidence and lineage connections |

Final volume review and CSV validation follow these stages. A failed required step
blocks propagation. An ambiguous result can pause for review; automatic mode retains
review warnings. Successful execution is separate from GT accuracy.

## Why some filenames remain historical

Scientific presets bind exact file hashes, and checkpoints record those same sources.
Renaming and rewriting every import during this integration would needlessly change
those identities. `engine/` therefore retains the original relative layout and bytes.
The application adapter and this ordered map provide the maintainable public boundary;
[FILE_MAP.md](FILE_MAP.md) explains each historical filename. This is a checked-in
implementation, not a shortcut that imports code from the external C++ repository.

A new session freezes this implementation and its parameters before execution. An
existing session remains bound to its own snapshot. Updating the repository never
silently changes an already running experiment.

## Importing an upstream change

From the Studio repository, using its verified Python environment:

```sh
python scripts/vendor_full_pipeline.py --cpp-root /path/to/CellUniverse/C++
python scripts/vendor_full_pipeline.py --check
```

The importer follows local Python imports, includes both complete helper packages
because source receipts hash them dynamically, and follows `celluniverse://` resources.
It explicitly includes the CSV schema, native binaries and volume calibration.
It never follows TIFF, GT or output paths. Current uncommitted upstream algorithm
changes are recorded in the import manifest; the import is not falsely presented as
an exact Git commit. An edited, missing or extra Studio engine file blocks automatic refresh so local
work cannot be discarded. Dependency removals require manual review. Incoming source
configuration is validated in a fresh process before any package file is changed. Review source changes and run actual acceptance tests
before publishing an updated application.

The default YAML is retained byte for byte for provenance. Its historical batch jobs
and export paths are not a portable launch configuration. Studio's adapter supplies
the selected dataset, output directory, schema, installed source and Python runtime.
The dormant `celluniverse://python/ml` historical search-directory reference is recorded
as unused: this complete monitored algorithm explicitly disables that neural path.

## Native and platform limits

The imported Apple Silicon detector is byte-identical to the existing Studio detector.
Its historical binary depends on Homebrew OpenCV libraries. The existing Studio C++
source and build entry are available, including portability adaptations; this import
does **not** certify that rebuilding them reproduces the historical executable bit for
bit. Standalone packaging must collect and validate its native library dependencies.

Local runs use the research installation’s T9 experiment storage. Standalone Monitor workers
use the selected session directory and serialize computation with a per-user lock. The engine uses
POSIX session locks and process groups. Source ownership in Studio is complete;
Windows execution and a clean-machine standalone runtime are separate acceptance
requirements. Python dependencies are NumPy, SciPy, scikit-image, tifffile and PyYAML,
plus Studio's CSV import code. The included G2 source preset retains dormant ML bindings
for historical integrity, but this monitored workflow does not activate ML inference.
