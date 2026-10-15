# CellLumen neural stage runtime

Experimental visual testing package for the PAVAC profile. This package is not
accepted for production or independent generalization. The fixed model is
`all_fit_negative_group_060`: base training epoch 300 followed by 60 epochs of
residual-head tuning. The checkpoint is copied unchanged, SHA256
`00d1fb3f918f85ec286b9ee4454b3e6fdc82d79166ab91eb0f88da24327998b3`.

CellLumen first makes its baseline cells. For a unique, fresh PAVAC selection,
the native bridge exports that actual baseline and the raw volume. Python builds
fresh candidates and graph features, runs the graph model, applies the frozen
rescue/merge rules, and fits geometry from raw image intensity. The C++ caller
accepts the result only after its output contract passes. Runtime does not read
GT, training targets, cached predictions, or training feature files.

The domain uses all 19 normalized float32 frame features from the 75 actual
training views (71 logical frames, including four crop/wide pairs). Loss weights
do not scale the feature values. The normalizer still has its original 71-frame
provenance and is byte-identical to the trained model's normalizer. Closed bounds
have no epsilon or special cases. Outside-domain, invalid hash, wrong profile,
ambiguous or stale selection, and runtime failure preserve the entire baseline.
Being inside these bounds does not guarantee accurate segmentation.

## Running

Use the stage YAML with Cell Genesis Studio or `celluniverse`. The runtime entry
is `native_runtime.py --request <native_request.json>`; the native bridge creates
this request and its fresh output directory. All model assets and runtime
modules are stored together here. Their hashes are recorded in
`package_manifest.json`. The ledger executable is built from this repository:

```sh
cmake --build C++/build --target celluniverse standalone_candidate_ledger_audit
```

Python 3.12 was checked with NumPy 1.26.4, SciPy 1.13.1, OpenCV 4.10.0, and
PyTorch 2.10.0 on CPU. Choose a Python interpreter with these packages and set
`cellLumen.neuralController.pythonPath` to its absolute path. The tested Mac uses
`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`. After rebuilding
the ledger on another machine, update `ledgerSha256` in the YAML to that binary's
SHA256. Do not edit or reserialize the checkpoint or normalizer.

`checkpoint_protocol.json`, `endpoint_060.json`, and `training_source_freeze.json`
retain training provenance. Absolute experiment paths inside this metadata or
the checkpoint are historical references and are never followed by inference.
The package also pins the protocol, endpoint, source freeze, domain, and model
source. No external experiment directory is needed to run it.

Only `native_runtime.py` is a supported runtime entry point. Other modules are
internal helpers. In particular, the historical standalone CLI in
`postprocess.py` still assumes epoch 300; it is not used by this stage runner.

## Rebuilding the package and testing its contracts

`C++/scripts/prepare_neural_stage_package.py --request REQUEST.json` accepts only
an explicit experimental-stage request with artifact hashes and a fresh output
directory. It builds bounds from the actual training input manifests without
opening their referenced files, targets, or raw images. It does no training or
model forward. A production-acceptance claim is rejected.

```sh
CELL_NEURAL_TEST_OUTPUT=/absolute/new/test-output \
  python3 -B C++/tests/neural_stage_contracts.py
```

These tests cover provenance, all 75 views, exact float32 bounds, loss weights,
artifact mismatch, and complete baseline preservation. They are contract tests,
not segmentation accuracy measurements. Raw-volume smoke results and benchmark
accuracy belong to the separate stage report.

## Current stage and Studio

The generated config is
`C++/config/🧬Cell_illuminate_Ultimate_20260930_113145.yaml`. Its requested name
does not mean the final goal is complete: its status is explicitly
`EXPERIMENTAL_STAGE_NOT_FINAL_GOAL`. Pavac produces ellipsoids and CSV without
preview TIFFs. Existing detection parameters in all nine profiles stay intact;
the other eight profiles leave neural processing disabled.

For the current Mac, launch
`Cell_Genesis_Studio/scripts/launch_pavac_stage.command`, open the original
TIFF/sequence, and run Auto detection. The launcher selects this config and the
current checkout backend. It does not replace the installed app. The Studio
checkout is a separate Git repository and its changes need a separate push.
The stage launcher does not attach the legacy C. elegans initial prior.

To create a config for another checkout or a rebuilt ledger:

```sh
python3 C++/scripts/create_neural_stage_yaml.py --python /absolute/path/to/python3
```

Runtime and model paths are relative to the YAML that declares them. The Python
interpreter remains an explicit machine setting. Each generated YAML pins its
runtime, model, ledger and normalization hashes; failed validation retains the
baseline and is reported in the run log.

The compact, versioned measurements are in `stage_results.json`. Under the
existing primary one-to-one matching criterion:

| Development scope | Confirmed nuclei | Baseline miss / extra | New stage model miss / extra |
|---|---:|---:|---:|
| Originally requested 51 frames | 621 | 4 / 101 | 0 / 51 |
| 53 frames including Pos1 f25/f26 | 653 | 4 / 107 | 0 / 51 |
| All 71 development frames | 1224 | 5 / 135 | 0 / 80 |

These are frozen offline model measurements, not 71 independent unseen tests or
a fresh 71-frame native end-to-end run. The additional 14 cached views overlap
the development data; 13 have GT (660 nuclei, 0 primary misses / 24 extras), and
one has no reliable GT. Native profile/domain abstention is reported separately
and can intentionally preserve a baseline instead of these offline predictions.
All 71 still have eight denser-matching and four ellipsoid-containment alerts.
They are not automatically biological misses, but zero primary matching misses
also does not certify zero biological loss. Some same-nucleus duplicates remain.

The model starts from the original graph epoch 300 and tunes only its residual
head for 60 epochs (2,977 parameters; the other 40,644 are frozen). It is not a
continuation from the rejected FOV60 experiment. Crop/wide training uses 71
independent frames and 75 views: four paired frames contribute half a loss each,
with one optimizer step per original frame. Unannotated wide-image regions are
ignored for supervision. Cropping and multiple views are established learning
ideas, not a claimed new invention; this project's combination and loss still
need ablation and external evaluation before a publication novelty claim.
