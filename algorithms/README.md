# Algorithms shipped with Studio

Studio owns the code and model assets in this directory. A teammate cloning
**this repository** does not need the separate CellUniverse C++ repository.
Python and native system dependencies must still be installed for source
development; a checked standalone application carries its runtime dependencies.
See [setup and platform status](../STANDALONE.md) before building.

| What you want to change or inspect | Location |
| --- | --- |
| Complete Algorithm Monitor workflow, all review stages and session control | [`FullPipeline/README.md`](FullPipeline/README.md) |
| Complete algorithm file responsibilities and source hashes | [`FullPipeline/FILE_MAP.md`](FullPipeline/FILE_MAP.md), [`FullPipeline/SOURCE_IMPORT.json`](FullPipeline/SOURCE_IMPORT.json) |
| Cell Lumen 3D segmentation implementation | `CellLumen/src/` and `CellLumen/includes/` |
| Published algorithm parameter presets | `CellLumen/config/Yaml_Cell_Illuminate/` |
| G2 inference code, normalization and checkpoint | `CellLumen/runtime/cell_lumen_g2_expanded108_s300r300/` |
| Earlier reproducible model versions | Other versioned folders in `CellLumen/runtime/` |
| Model and native executable integrity records | `CellLumen/portable_releases_manifest.json` and each runtime's `package_manifest.json` |
| Original source import record | `CellLumen/SOURCE_IMPORT.json` |
| Cross-platform C++ build entry | [`../native/CMakeLists.txt`](../native/CMakeLists.txt) |
| Studio's automatic lineage from GT ellipsoids | [`../src/celluniverse_napari_app/tracking/`](../src/celluniverse_napari_app/tracking/) |

Cell Lumen generates cell geometry from image data. The lineage builder is a
separate Studio feature that connects supplied cell geometries across frames;
its results still need human review. It is not a newly trained temporal ML model.

The seven published presets bind to exact model and native executable hashes.
Do not replace a checkpoint, executable or inference script in a historical
runtime folder. Develop a new version, validate its output, then publish a new
binding. The supplied historical executables target Apple Silicon macOS.
Windows builds use explicit experimental platform copies until real Windows
inference and numerical acceptance pass; compiling successfully is not enough.

From the repository root, after installing the dependencies:

```sh
python scripts/setup_standalone.py --resources-only --require-tracked
python scripts/setup_standalone.py --check
```

The first command checks asset hashes and whether source/model files will be
present in a clone. The second also exercises Python dependencies and inspects
native architecture. Neither runs a real detection or establishes accuracy.
The older `CellLumen/README.md` belongs to the imported research snapshot;
use Studio's top-level instructions for this application's supported workflow.
