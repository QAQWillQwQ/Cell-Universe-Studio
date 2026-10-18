# Development output and reproducible checks

`output` is ignored local evidence, not product source. The frame-specific
`frozen_g2_*_driver.py` files were packaging probes with hardcoded input/output
paths. They are not Auto Detect code or trained models. Do not create another
Python file for each TIFF; maintained tools belong in `scripts`.

## October 17 archive

`scripts/archive_research_output.py` classifies only known historical artifacts.
It defaults to a dry run. `--apply` moves them without deleting files, checks
SHA256 before and after each move, and refuses collisions, symlinks and changed
sources. Stop writers first. An interrupted move leaves its manifest for
recovery; it does not discard partially moved evidence.

```text
output/
  experiments/
    archive_20261017/             manifest.json and browsable index.html
    packaged_g2_20261015/
      runs/                       original CSVs and execution evidence
      legacy_drivers/             original scripts and driver logs
      reports/                    evaluations and original figures
    native_migration_20261015/   native port and packaging probes
    replay_20261013/             earlier replay delivery evidence
  validation/<run-name>/         new generic execution checks
  audits/<date-and-subject>/     resource/environment inventories
```

Original reports and scripts remain byte for byte unchanged. Some contain old
absolute paths: the archive manifest maps each old prefix to its new location.
Archived scripts are evidence, not maintained runnable entry points. The original
HTML and its figure remain together. The Oct 15 unseen batch was interrupted;
file presence does not certify a completed 29-frame evaluation. Organization
itself runs no training or inference.

These existing locations deliberately remain in place:

| Location | Reason |
| --- | --- |
| `manual_initials`, `recovered_work` | User annotations and recoverable edits |
| `builds`, `install-prepared`, `install-backups`, `install-records` | Installer contracts and recovery evidence |
| `cleanup_receipts` | Previous cleanup audit trail |
| `standalone_20261015`, `standalone_gt_fix_20261015` | Existing candidate packages; paths retained for bundle/reference validation |
| `native_portability_build` | CMake cache contains absolute build paths |
| `hayes_demo_review`, `ui-previews` | Existing replay and UI review assets |

The first standalone candidate had runtime defects; `gt_fix` contains later
packaging fixes. Neither name establishes store approval. Python files inside
an active `.app` are runtime resources, not temporary drivers.
New packages should explicitly use `output/packages/<platform-and-build-id>`;
new checks should use `output/validation/<run-name>`. Avoid loose root scripts
and logs. TIFF datasets and user GT are not product source.

## One command for multiple TIFFs

With the developer dependencies from [STANDALONE.md](STANDALONE.md):

```sh
python scripts/verify_packaged_detection.py \
  --bundle "/path/to/Cell Genesis Studio.app" \
  --preset Cell_illuminate_G2GeometrySelectionRelation_20261004.1522.yaml \
  --tiff "/data/Pos1/SPIMA_t005.tif" \
  --tiff "/data/Pos2/SPIMA_t005.tif" \
  --require-ml \
  --output output/validation/g2_candidate_check
```

On Windows pass the frozen folder containing `CellGenesisWorker.exe` and
`_internal`. Supporting this layout does not make macOS-bound presets compatible
with Windows; those checks still fail. `--preset` accepts a bundled filename or
external moved/renamed YAML. Hayes needs the sequence runner instead.

`--require-ml` fails unless model execution and applied bridge status come from
the same controller invocation. Omit it for brightness-only presets. For one
TIFF, `--reference-csv` can compare against a recorded algorithm output exactly.
It is read after inference and is not a GT filter.

The output directory must be new. Each input gets an ID including a hash of its
absolute path, preventing two positions with the same frame filename from
colliding. Cases preserve input/config/native/worker hashes, command, logs, CSV
and controller receipts. `summary.json` includes planned inputs and completed
cases; the batch stops at its first failure. An interrupted summary stays
incomplete, rather than being counted as passed.

The source resolver prepares configs in a scoped frozen context; the selected
package supplies detection and ML executables and resources. This is an
execution probe, not GUI testing, GT accuracy, training or store certification.
Existing result folders are never silently reused as new runs.
