# PyInstaller builds are platform native: build macOS on macOS, Windows on Windows.
from pathlib import Path
import importlib.util
import json
import os
import sys
import imageio_ffmpeg
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
ALGORITHMS = ROOT / "algorithms" / "CellLumen"
NAME = "Cell Universe Studio"
ICON = ROOT / "src/celluniverse_napari_app/resources/CellGenesisStudio.png"
dependency_spec = importlib.util.spec_from_file_location("studio_runtime_dependencies", ROOT / "packaging/dependencies.py")
dependency_module = importlib.util.module_from_spec(dependency_spec)
dependency_spec.loader.exec_module(dependency_module)
runtime_sources, runtime_imports = dependency_module.runtime_imports(ALGORITHMS)
candidate_path = os.environ.get("CELL_GENESIS_PACKAGE_PLATFORM_CANDIDATE", "")
selected_candidate = dependency_module.platform_candidate(ALGORITHMS, Path(candidate_path) if candidate_path else None)

def is_native(path):
    with path.open("rb") as stream:
        head = stream.read(4)
    macho = head in {
        b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xce", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
    }
    # Historical binaries for other OSes remain byte-exact source data. Feeding
    # them to the host's executable dependency scanner cannot validate them.
    return (sys.platform == "darwin" and macho) or (sys.platform == "win32" and head[:2] == b"MZ")

datas = collect_data_files("celluniverse_napari_app")
# Build from the explicit manifest as well as normal package-data discovery:
# hidden historical CSV backup folders must not disappear from the snapshot.
gt_root = ROOT / "src/celluniverse_napari_app/resources/ground_truth"
gt_manifest = json.loads((gt_root / "manifest.json").read_text(encoding="utf-8"))
for name in ["manifest.json", *(item["path"] for item in gt_manifest["files"])]:
    relative = Path(name)
    source = gt_root / relative
    if relative.is_absolute() or ".." in relative.parts or not source.resolve().is_relative_to(gt_root.resolve()):
        raise ValueError("Invalid reference GT resource path")
    datas.append((str(source), str(Path("celluniverse_napari_app/resources/ground_truth") / relative.parent)))
if (ROOT / "resources/intracktive").is_dir():
    datas.append((str(ROOT / "resources/intracktive"), "resources/intracktive"))
binaries = []
if sys.platform == "darwin":
    from PyInstaller.config import CONF
    bridge_spec = importlib.util.spec_from_file_location("studio_ui_bridge", ROOT / "packaging/macos_native.py")
    bridge_module = importlib.util.module_from_spec(bridge_spec)
    bridge_spec.loader.exec_module(bridge_module)
    bridge = bridge_module.build_glass_bridge(ROOT, Path(CONF["workpath"]) / "native_ui")
    binaries.append((str(bridge), "."))
    growing_bridge = bridge_module.build_growing_glass_bridge(ROOT, Path(CONF["workpath"]) / "native_ui")
    binaries.append((str(growing_bridge), "."))
    scan_bridge = bridge_module.build_scan_glass_bridge(ROOT, Path(CONF["workpath"]) / "native_ui")
    binaries.append((str(scan_bridge), "."))
    dock = bridge_module.build_window_dock(ROOT, Path(CONF["workpath"]) / "native_ui")
    binaries.append((str(dock), "."))
ffmpeg_root = Path(imageio_ffmpeg.__file__).resolve().parent
for path in ffmpeg_root.rglob("*"):
    if path.is_file() and path.suffix not in {".py", ".pyc"} and "__pycache__" not in path.parts:
        destination = str(Path("imageio_ffmpeg") / path.relative_to(ffmpeg_root).parent)
        (binaries if is_native(path) else datas).append((str(path), destination))
search_paths = {str(ROOT / "src")}
hiddenimports = {"torch", "cv2", "yaml", "imageio_ffmpeg", "scipy.ndimage", "scipy.spatial",
                 "scipy.spatial.transform", "scipy.optimize", "scipy.fft",
                 "celluniverse_napari_app.algorithms.biophysics_runner",
                 "celluniverse_napari_app.algorithms.biophysics_script_adapter",
                 "PyQt5.QtWebEngineWidgets", "PyQt5.QtOpenGL"}
hiddenimports.update(runtime_imports)
# Monitor imports these from scripts retained as data, outside PyInstaller's analysis.
hiddenimports.update({"scipy.signal", "scipy.stats", "scipy.sparse", "scipy.special",
                      "skimage.morphology", "skimage.segmentation"})
datas += collect_data_files("scipy.stats", includes=["_sobol_direction_numbers.npz"])
# Keep every Studio module, including CLI/plugin entry points not statically
# imported by the main window. The final bytecode audit rejects omissions.
hiddenimports.update(collect_submodules("celluniverse_napari_app"))
# TIFF codecs are imported lazily by name, not through static Python imports.
# Include the installed native codec modules on both platforms, not just the
# imagecodecs Python facade. Newer releases split LZW out of _imcd.
hiddenimports.update(collect_submodules("imagecodecs", filter=lambda module:
    not any(part in {"tests", "_tests"} for part in module.split("."))
    and module != "imagecodecs.numcodecs"))
for name in ("napari", "vispy", "magicgui", "npe2", "app_model"):
    datas += collect_data_files(name)
    hiddenimports.update(collect_submodules(name, filter=lambda module:
        not any(part in {"tests", "_tests", "benchmarks"} for part in module.split("."))
        and module != "napari.utils.settings"))
# Monitor records these distribution versions in its per-stage checkpoints.
for name in ("numpy", "scipy", "tifffile", "napari", "torch", "imagecodecs", "cell-genesis-studio"):
    datas += copy_metadata(name)

for path in sorted(ALGORITHMS.rglob("*")):
    relative = path.relative_to(ALGORITHMS)
    if not path.is_file() or not dependency_module.include_resource(relative, selected_candidate):
        continue
    destination = str(Path("algorithms/CellLumen") / path.relative_to(ALGORITHMS).parent)
    (binaries if is_native(path) else datas).append((str(path), destination))


# Package the monitored engine as data so it can freeze a session snapshot.
# On Mac the build rebinds the pinned native entries to the app's relocated
# C++ executables and verifies all resulting digest references.
full_pipeline = ROOT / "algorithms/FullPipeline"
if not (full_pipeline / "engine/scripts/assisted_pipeline.py").is_file():
    raise ValueError("Studio's full algorithm pipeline is missing")
for path in sorted(full_pipeline.rglob("*")):
    relative = path.relative_to(full_pipeline)
    if (not path.is_file() or any(part == "__pycache__" or part.startswith("._") for part in relative.parts)
            or path.name == ".DS_Store" or path.suffix in {".pyc", ".pyo"}):
        continue
    if sys.platform == "darwin" and is_native(path):
        # package_studio binds the checked CellLumen executable already in this App.
        continue
    datas.append((str(path), str(Path("algorithms/FullPipeline") / relative.parent)))


# The pipeline validates its Studio reader source before importing it.
# Share the exact on-disk files with both the local and frozen workers.
snapshot_spec = importlib.util.spec_from_file_location("pipeline_source_payload", ROOT / "packaging/source_snapshot.py")
snapshot_module = importlib.util.module_from_spec(snapshot_spec)
snapshot_spec.loader.exec_module(snapshot_module)
datas.extend((str(source), str(destination)) for source, destination in snapshot_module.pipeline_reader_sources(ROOT))

a = Analysis([str(ROOT / "packaging/launcher.py")], pathex=sorted(search_paths),
             binaries=binaries, datas=datas, hiddenimports=sorted(hiddenimports),
             hookspath=[str(ROOT / "packaging/hooks")], runtime_hooks=[],
             # These optional integrations come from the build machine's Conda
             # installation, not Studio or its verified algorithm entry points.
             excludes=["PySide2", "PySide6", "PyQt6", "IPython", "jupyterlab", "notebook",
                       "panel", "plotly", "bokeh", "altair", "streamlit", "statsmodels",
                       "astropy", "torchvision", "torchaudio", "tensorflow", "tensorboard",
                       "conda", "conda_env", "pip", "pytest"],
             # Numba's cache locator needs a real source filename. PYZ-only
             # functions fail at import before any napari canvas can open.
             module_collection_mode={
                 "napari.utils.colormaps._accelerated_cmap": "py",
                 "napari.layers.shapes._accelerated_triangulate_numba": "py",
             },
             noarchive=False, optimize=0)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name=NAME,
          icon=str(ICON) if ICON.is_file() else None,
          debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
          console=False, disable_windowed_traceback=False,
          argv_emulation=False, target_arch=None, codesign_identity=None)
worker = EXE(pyz, a.scripts, [], exclude_binaries=True, name="CellGenesisWorker",
             debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
             console=True, argv_emulation=False, target_arch=None, codesign_identity=None)
if sys.platform == "darwin":
    # Assemble directly from the analysis TOCs. A preceding COLLECT creates an
    # unnecessary second full payload alongside the .app on macOS.
    app = BUNDLE(exe, [(Path(worker.name).name, worker.name, "EXECUTABLE")],
                 worker.dependencies, a.binaries, a.datas, name=NAME + ".app",
                 icon=str(ICON) if ICON.is_file() else None,
                 bundle_identifier="org.celluniverse.CellGenesisStudio",
                 version=os.environ.get("CELL_GENESIS_APP_VERSION", "0.1.1"),
                 info_plist={"CFBundleDisplayName": NAME,
                             "NSHighResolutionCapable": True,
                             "LSMinimumSystemVersion": "12.0",
                             "NSHumanReadableCopyright": "CellUniverse contributors"})
else:
    coll = COLLECT(exe, worker, a.binaries, a.datas, strip=False, upx=False, name=NAME)
