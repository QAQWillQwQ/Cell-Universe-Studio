#!/bin/zsh
set -euo pipefail

APP_NAME="Cell Universe Studio"
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PROJECT_ROOT="$(cd "${APP_DIR}/.." && pwd)"
APP_VERSION="${CELL_GENESIS_APP_VERSION:-0.1.1}"
APP_BUILD_VERSION="${CELL_GENESIS_APP_BUILD_VERSION:-7}"
# Build into an isolated bundle when requested. This prevents Finder and
# LaunchServices from seeing a half-written app if another development task is
# rebuilding the normal Dist path at the same time.
BUNDLE_DIR="${CELL_GENESIS_BUNDLE_DIR:-${APP_DIR}/output/builds/${APP_NAME}.app}"
CONTENTS_DIR="${BUNDLE_DIR}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
HELPERS_DIR="${CONTENTS_DIR}/Helpers"
FRAMEWORKS_DIR="${CONTENTS_DIR}/Frameworks"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"
APP_PAYLOAD_DIR="${RESOURCES_DIR}/app"
CELL_LUMEN_RESOURCES_DIR="${RESOURCES_DIR}/CellLumen"
CELL_LUMEN_CONFIG_DIR="${CELL_LUMEN_RESOURCES_DIR}/config"
CELL_LUMEN_SCRIPTS_DIR="${CELL_LUMEN_RESOURCES_DIR}/scripts"
LAUNCHER="${MACOS_DIR}/CellGenesisStudio"
LAUNCHER_SCRIPT="${RESOURCES_DIR}/launcher.zsh"
MACOS_LAUNCHER_SOURCE="${APP_DIR}/native/macos_app_launcher.c"
CELL_LUMEN_BACKEND="${HELPERS_DIR}/celluniverse"
MACOS_GLASS_SOURCE="${APP_DIR}/native/macos_glass_bridge.m"
MACOS_GLASS_LIBRARY_NAME="libCellGenesisGlass.dylib"
MACOS_GLASS_LIBRARY="${FRAMEWORKS_DIR}/${MACOS_GLASS_LIBRARY_NAME}"
MACOS_GLASS_INSTALL_NAME="@rpath/${MACOS_GLASS_LIBRARY_NAME}"
PLIST="${CONTENTS_DIR}/Info.plist"
ICON_SOURCE="${APP_DIR}/src/celluniverse_napari_app/resources/CellGenesisStudio.png"
WORKSPACE_ENERGY_ICON_SOURCE="${APP_DIR}/src/celluniverse_napari_app/resources/WorkspaceEnergyPod.png"
WORKSPACE_RING_ICON_SOURCE="${APP_DIR}/src/celluniverse_napari_app/resources/WorkspaceOrganicRing.png"
LOG_FILE="/tmp/cell_genesis_studio.log"
CPP_ROOT="${CELLUNIVERSE_CPP_ROOT:-${APP_DIR}/algorithms/CellLumen}"
NATIVE_BUILD_DIR="${CELL_GENESIS_NATIVE_BUILD_DIR:-${APP_DIR}/.native-build-cell-lumen}"
MACOS_DEPLOYMENT_TARGET="${CELL_GENESIS_MACOS_DEPLOYMENT_TARGET:-15.0}"

DEFAULT_CONFIG_SOURCE="${CPP_ROOT}/config/C.elegans developing embryo/cell_Luminate_BestYaml/C_elegans_DensityAuto_Best.yaml"
BIOPHYSICS_CONFIG_SOURCE="${CPP_ROOT}/config/C.elegans developing embryo/cell_Luminate_BestYaml/C.elegans_BioPhysicsRule.yaml"
# The fallback was archived with the other C. elegans tuning evidence. Keep a
# single explicit source path here so rebuilding Studio remains reproducible
# even though the older BestYaml copy was removed during config organization.
FALLBACK_CONFIG_SOURCE="${CPP_ROOT}/config/C.elegans developing embryo/cellLumen_Tuning_C.elegan/Best_until_now/CONCENTRATED_SINGLE_FILE_DENSITY_SWITCH_CANDIDATE_NOT_RUN_VERIFIED_20260609.yaml"
INITIAL_PRIOR_SOURCE="${CPP_ROOT}/config/C.elegans developing embryo/initial.csv_C.elegan/initial_files/00_core_start_points/f0_C.elegan.csv"
# Keep the installed resource name used by older verified presets. The user's
# source CSV was renamed, while its verified content stayed the same.
INITIAL_PRIOR_BUNDLE_NAME="initial_embryo_0.csv"
FINE_TOPOLOGY_PROTOTYPE_SOURCE="${CPP_ROOT}/config/A549 lung cancer/cell_illuminate_Tuning/tools/prototype_a549_fine_shape.py"
FINE_TOPOLOGY_V2_PROTOTYPE_SOURCE="${CPP_ROOT}/config/A549 lung cancer/cell_illuminate_Tuning/tools/prototype_a549_fine_shape_v2.py"
FINE_TOPOLOGY_CENTER_ONLY_PROTOTYPE_SOURCE="${CPP_ROOT}/config/A549 lung cancer/cell_illuminate_Tuning/tools/prototype_a549_fine_shape_center_only_v4.py"
FINE_TOPOLOGY_SOFT_BOUND_V5_PROTOTYPE_SOURCE="${CPP_ROOT}/config/A549 lung cancer/cell_illuminate_Tuning/tools/prototype_a549_fine_shape_soft_bound_v5.py"
FINE_TOPOLOGY_MULTI_INSTANCE_PROTOTYPE_SOURCE="${CPP_ROOT}/config/A549 lung cancer/cell_illuminate_Tuning/tools/prototype_cell_lumen_fine_shape_multi_instance_v1.py"
PAVAC_FINE_TOPOLOGY_CONFIG_DIR="${CPP_ROOT}/config/Dr.Pavac's Datasets/CellLuminate_pavac_ComprehensiveBest"
PAVAC_BASE_CONFIG_SOURCE="${PAVAC_FINE_TOPOLOGY_CONFIG_DIR}/🟣AdaptivePeakShape_08052026.1212.yaml"
PAVAC_FINE_TOPOLOGY_MULTI_CONFIG_SOURCE="${PAVAC_FINE_TOPOLOGY_CONFIG_DIR}/AdaptivePeakShape_08052026.1212_FineTopologyMultiInstance_v1.yaml"
PAVAC_FINE_TOPOLOGY_V2_CONFIG_SOURCE="${PAVAC_FINE_TOPOLOGY_CONFIG_DIR}/AdaptivePeakShape_08052026.1212_FineTopologyMultiInstance_SubvoxelSurfaceV2_v1.yaml"
PAVAC_FINE_TOPOLOGY_V3_CONFIG_SOURCE="${PAVAC_FINE_TOPOLOGY_CONFIG_DIR}/AdaptivePeakShape_08052026.1212_FineTopologyMultiInstance_ContinuousBoundV3_v1.yaml"
PAVAC_FINE_TOPOLOGY_V3_FRAME8_CONFIG_SOURCE="${PAVAC_FINE_TOPOLOGY_CONFIG_DIR}/AdaptivePeakShape_08052026.1212_FineTopologyMultiInstance_ContinuousBoundV3_ReconciliationApply_FRAME8_EXPERIMENTAL_v1.yaml"
UNIFIED_CELL_LUMEN_STAGE_V2_CONFIG_SOURCE="${CPP_ROOT}/config/Yaml_Cell_Illuminate/🦠CellLumen_CurrentBest_UnifiedPixelDispatch_STAGE_v2.yaml"
REFERENCE_BACKEND="${CELL_GENESIS_CELL_LUMEN_REFERENCE_BINARY:-${CPP_ROOT}/build/celluniverse}"
EQUIVALENCE_TIFF="${CELL_GENESIS_CELL_LUMEN_EQUIVALENCE_TIFF:-${CPP_ROOT}/examples/input/C.elegans_developing embryo_Fluo-N3DH-CE_Training/01/t000.tif}"
EQUIVALENCE_SEED="${CELL_GENESIS_CELL_LUMEN_EQUIVALENCE_SEED:-20260702}"

# The verified C. elegans sample was moved from the source examples directory
# to the data volume. Keep the source-tree location first for portable builds,
# then use the current local dataset instead of asking developers to skip the
# exact backend equivalence gate.
if [ ! -f "${EQUIVALENCE_TIFF}" ] && [ -z "${CELL_GENESIS_CELL_LUMEN_EQUIVALENCE_TIFF:-}" ]; then
  MOVED_EQUIVALENCE_TIFF="/Volumes/T9/🦠Cell Universe/💿Data/C.elegans_developing embryo_Fluo-N3DH-CE_Training 1.54G/01/t000.tif"
  if [ -f "${MOVED_EQUIVALENCE_TIFF}" ]; then
    EQUIVALENCE_TIFF="${MOVED_EQUIVALENCE_TIFF}"
  fi
fi

EXPECTED_DEFAULT_CONFIG_SHA256="de0cd0f6f7260f1e79a555a295e38338c70be3b598cf7b63503e72d162df3947"
EXPECTED_FALLBACK_CONFIG_SHA256="71f27190d2892076eb295ed4e24a472c4aead5aa2066157ff2268f0f716682ca"
EXPECTED_INITIAL_PRIOR_SHA256="48f4b868f8a2ed48a84b7a0967f27f9a156f23c158a849726d46bbf282050783"

rm -rf "${BUNDLE_DIR}"
mkdir -p \
  "${MACOS_DIR}" \
  "${HELPERS_DIR}" \
  "${FRAMEWORKS_DIR}" \
  "${APP_PAYLOAD_DIR}" \
  "${CELL_LUMEN_CONFIG_DIR}" \
  "${CELL_LUMEN_SCRIPTS_DIR}"

for required_file in \
  "${ICON_SOURCE}" \
  "${WORKSPACE_ENERGY_ICON_SOURCE}" \
  "${WORKSPACE_RING_ICON_SOURCE}" \
  "${MACOS_GLASS_SOURCE}" \
  "${MACOS_LAUNCHER_SOURCE}" \
  "${CPP_ROOT}/CMakeLists.txt" \
  "${CPP_ROOT}/src/CellLumen.cpp" \
  "${DEFAULT_CONFIG_SOURCE}" \
  "${BIOPHYSICS_CONFIG_SOURCE}" \
  "${FALLBACK_CONFIG_SOURCE}" \
  "${INITIAL_PRIOR_SOURCE}" \
  "${CPP_ROOT}/scripts/run_cell_lumen_true_rolling_audit.py" \
  "${CPP_ROOT}/scripts/run_cell_lumen_pending_repair_audit.py" \
  "${CPP_ROOT}/scripts/export_fine_shape_masks_from_cells.py" \
  "${FINE_TOPOLOGY_PROTOTYPE_SOURCE}" \
  "${FINE_TOPOLOGY_V2_PROTOTYPE_SOURCE}" \
  "${FINE_TOPOLOGY_CENTER_ONLY_PROTOTYPE_SOURCE}" \
  "${FINE_TOPOLOGY_SOFT_BOUND_V5_PROTOTYPE_SOURCE}" \
  "${FINE_TOPOLOGY_MULTI_INSTANCE_PROTOTYPE_SOURCE}" \
  "${PAVAC_BASE_CONFIG_SOURCE}" \
  "${PAVAC_FINE_TOPOLOGY_MULTI_CONFIG_SOURCE}" \
  "${PAVAC_FINE_TOPOLOGY_V2_CONFIG_SOURCE}" \
  "${PAVAC_FINE_TOPOLOGY_V3_CONFIG_SOURCE}" \
  "${PAVAC_FINE_TOPOLOGY_V3_FRAME8_CONFIG_SOURCE}" \
  "${UNIFIED_CELL_LUMEN_STAGE_V2_CONFIG_SOURCE}"
do
  if [ ! -f "${required_file}" ]; then
    echo "Missing required Cell Lumen source or resource: ${required_file}" >&2
    exit 1
  fi
done

verify_file_sha256() {
  local source_file="$1"
  local expected_hash="$2"
  local label="$3"
  local actual_hash
  actual_hash="$(shasum -a 256 "${source_file}" | awk '{print $1}')"
  if [ "${actual_hash}" != "${expected_hash}" ]; then
    echo "${label} has changed since the last verified Cell Lumen build." >&2
    echo "Expected SHA256: ${expected_hash}" >&2
    echo "Actual SHA256:   ${actual_hash}" >&2
    echo "Run the backend equivalence checks before accepting a new resource version." >&2
    exit 1
  fi
}

verify_file_sha256 "${DEFAULT_CONFIG_SOURCE}" "${EXPECTED_DEFAULT_CONFIG_SHA256}" "Default Cell Lumen YAML"
verify_file_sha256 "${FALLBACK_CONFIG_SOURCE}" "${EXPECTED_FALLBACK_CONFIG_SHA256}" "Fallback Cell Lumen YAML"
verify_file_sha256 "${INITIAL_PRIOR_SOURCE}" "${EXPECTED_INITIAL_PRIOR_SHA256}" "Cell Lumen initial prior"

if [ "${CELL_GENESIS_SKIP_CELL_LUMEN_EQUIVALENCE_CHECK:-0}" != "1" ]; then
  if [ ! -x "${REFERENCE_BACKEND}" ]; then
    echo "The reference Cell Lumen backend is missing or not executable: ${REFERENCE_BACKEND}" >&2
    echo "Build the normal C++ executable or set CELL_GENESIS_CELL_LUMEN_REFERENCE_BINARY." >&2
    exit 1
  fi
  if [ ! -f "${EQUIVALENCE_TIFF}" ]; then
    echo "The Cell Lumen equivalence TIFF is missing: ${EQUIVALENCE_TIFF}" >&2
    echo "Set CELL_GENESIS_CELL_LUMEN_EQUIVALENCE_TIFF to a verified TIFF frame." >&2
    exit 1
  fi
fi

hash_cpp_sources() {
  find "${CPP_ROOT}/src" "${CPP_ROOT}/includes" -type f -print0 \
    | sort -z \
    | xargs -0 shasum -a 256 \
    | shasum -a 256 \
    | awk '{print $1}'
}

CPP_SOURCE_HASH_BEFORE="$(hash_cpp_sources)"

if [ -n "${CELL_GENESIS_CELL_LUMEN_BINARY:-}" ]; then
  NATIVE_BINARY_SOURCE="${CELL_GENESIS_CELL_LUMEN_BINARY}"
  if [ ! -x "${NATIVE_BINARY_SOURCE}" ]; then
    echo "CELL_GENESIS_CELL_LUMEN_BINARY is not executable: ${NATIVE_BINARY_SOURCE}" >&2
    exit 1
  fi
else
  if ! command -v cmake >/dev/null 2>&1; then
    echo "CMake is required to build the unchanged Cell Lumen C++ source." >&2
    exit 1
  fi
  cmake \
    -S "${APP_DIR}/native" \
    -B "${NATIVE_BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="${MACOS_DEPLOYMENT_TARGET}" \
    -DCELLUNIVERSE_CPP_ROOT="${CPP_ROOT}"
  cmake --build "${NATIVE_BUILD_DIR}" --target celluniverse --parallel
  NATIVE_BINARY_SOURCE="${NATIVE_BUILD_DIR}/celluniverse"
fi

CPP_SOURCE_HASH_AFTER="$(hash_cpp_sources)"
if [ "${CPP_SOURCE_HASH_BEFORE}" != "${CPP_SOURCE_HASH_AFTER}" ]; then
  echo "The C++ source tree changed while building. The app bundle was stopped." >&2
  exit 1
fi

cp "${NATIVE_BINARY_SOURCE}" "${CELL_LUMEN_BACKEND}"
chmod +x "${CELL_LUMEN_BACKEND}"
cp "${DEFAULT_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/"
cp "${BIOPHYSICS_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/"
cp "${FALLBACK_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/"
cp "${INITIAL_PRIOR_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/${INITIAL_PRIOR_BUNDLE_NAME}"
cp "${CPP_ROOT}/scripts/run_cell_lumen_true_rolling_audit.py" "${CELL_LUMEN_SCRIPTS_DIR}/"
cp "${CPP_ROOT}/scripts/run_cell_lumen_pending_repair_audit.py" "${CELL_LUMEN_SCRIPTS_DIR}/"
cp "${CPP_ROOT}/scripts/export_fine_shape_masks_from_cells.py" "${CELL_LUMEN_SCRIPTS_DIR}/"
# FineTopology is an opt-in Studio review stage. Bundle the exact validated
# prototype so the packaged desktop app does not depend on the source tree.
cp "${FINE_TOPOLOGY_PROTOTYPE_SOURCE}" "${CELL_LUMEN_SCRIPTS_DIR}/"
# V2 is a separate default-off path.  Bundle it beside the frozen V1 script so
# an explicit dataset YAML can select physical-space growth without changing
# any previously validated FineShape or Cell Lumen behavior.
cp "${FINE_TOPOLOGY_V2_PROTOTYPE_SOURCE}" "${CELL_LUMEN_SCRIPTS_DIR}/"
# V4 reads only the automatic center from the CSV and derives its irregular
# body from measured slice contours. Keep it beside the frozen older scripts.
cp "${FINE_TOPOLOGY_CENTER_ONLY_PROTOTYPE_SOURCE}" "${CELL_LUMEN_SCRIPTS_DIR}/"
# V5 is another independent default-off path. Bundle its shrinkable automatic
# body upper bound implementation without replacing the preserved V1-V4 files.
cp "${FINE_TOPOLOGY_SOFT_BOUND_V5_PROTOTYPE_SOURCE}" "${CELL_LUMEN_SCRIPTS_DIR}/"
# The generic multi-instance path is independently gated and bundled beside the
# frozen A549 prototypes so future dataset YAMLs can use one stable Studio
# output protocol without another application-code edit.
cp "${FINE_TOPOLOGY_MULTI_INSTANCE_PROTOTYPE_SOURCE}" "${CELL_LUMEN_SCRIPTS_DIR}/"
# Keep the complete relative base_config chain beside the packaged V3 presets.
# This lets a packaged Studio select the safe diagnostic V3 or the explicit
# frame-8 reconciliation review without reaching back into the source tree.
cp "${PAVAC_BASE_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/"
cp "${PAVAC_FINE_TOPOLOGY_MULTI_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/"
cp "${PAVAC_FINE_TOPOLOGY_V2_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/"
cp "${PAVAC_FINE_TOPOLOGY_V3_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/"
cp "${PAVAC_FINE_TOPOLOGY_V3_FRAME8_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/"
# Bundle the fully expanded pixel-routed YAML as one portable file. It has no
# relative base_config dependency and remains selectable without exposing a
# developer source-tree path inside the packaged app.
cp "${UNIFIED_CELL_LUMEN_STAGE_V2_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/"
# Keep resource names independent of the selected YAML's location. Separate
# pinned release backends must retain their exact bytes, so do not relink them
# as if they were the application's default backend.
python3 "${APP_DIR}/scripts/bundle_cell_lumen_releases.py" \
  --cpp-root "${CPP_ROOT}" \
  --destination "${CELL_LUMEN_RESOURCES_DIR}"
cp -R "${APP_DIR}/src" "${APP_PAYLOAD_DIR}/src"
if [[ -d "${APP_DIR}/resources/intracktive" ]]; then
  mkdir -p "${APP_PAYLOAD_DIR}/resources"
  cp -R "${APP_DIR}/resources/intracktive" "${APP_PAYLOAD_DIR}/resources/intracktive"
fi
cp "${ICON_SOURCE}" "${RESOURCES_DIR}/CellGenesisStudio.png"
find "${APP_PAYLOAD_DIR}" -type d -name '__pycache__' -prune -exec rm -rf {} +
find "${APP_PAYLOAD_DIR}" -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
# Downloaded design assets can carry Finder quarantine into the generated app.
# The bundle is a fresh local build, so clear copied metadata before signing it.
clear_bundle_metadata() {
  if ! command -v xattr >/dev/null 2>&1; then
    return
  fi
  # On volumes using AppleDouble, clearing a real file's attributes removes
  # its ._* companion. Enumerate first and never recurse into those companions;
  # xattr -cr can otherwise fail while visiting a companion it just removed.
  # Every error on an actual bundle entry still stops the build.
  python3 - "$1" <<'PY'
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
entries = [root, *root.rglob("*")]
for entry in entries:
    if not entry.name.startswith("._"):
        subprocess.run(["xattr", "-c", str(entry)], check=True)
PY
}
clear_bundle_metadata "${BUNDLE_DIR}"

cmp "${DEFAULT_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/$(basename "${DEFAULT_CONFIG_SOURCE}")"
cmp "${BIOPHYSICS_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/$(basename "${BIOPHYSICS_CONFIG_SOURCE}")"
cmp "${FALLBACK_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/$(basename "${FALLBACK_CONFIG_SOURCE}")"
cmp "${INITIAL_PRIOR_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/${INITIAL_PRIOR_BUNDLE_NAME}"
cmp "${FINE_TOPOLOGY_PROTOTYPE_SOURCE}" "${CELL_LUMEN_SCRIPTS_DIR}/$(basename "${FINE_TOPOLOGY_PROTOTYPE_SOURCE}")"
cmp "${FINE_TOPOLOGY_V2_PROTOTYPE_SOURCE}" "${CELL_LUMEN_SCRIPTS_DIR}/$(basename "${FINE_TOPOLOGY_V2_PROTOTYPE_SOURCE}")"
cmp "${FINE_TOPOLOGY_CENTER_ONLY_PROTOTYPE_SOURCE}" "${CELL_LUMEN_SCRIPTS_DIR}/$(basename "${FINE_TOPOLOGY_CENTER_ONLY_PROTOTYPE_SOURCE}")"
cmp "${FINE_TOPOLOGY_SOFT_BOUND_V5_PROTOTYPE_SOURCE}" "${CELL_LUMEN_SCRIPTS_DIR}/$(basename "${FINE_TOPOLOGY_SOFT_BOUND_V5_PROTOTYPE_SOURCE}")"
cmp "${FINE_TOPOLOGY_MULTI_INSTANCE_PROTOTYPE_SOURCE}" "${CELL_LUMEN_SCRIPTS_DIR}/$(basename "${FINE_TOPOLOGY_MULTI_INSTANCE_PROTOTYPE_SOURCE}")"
cmp "${PAVAC_BASE_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/$(basename "${PAVAC_BASE_CONFIG_SOURCE}")"
cmp "${PAVAC_FINE_TOPOLOGY_MULTI_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/$(basename "${PAVAC_FINE_TOPOLOGY_MULTI_CONFIG_SOURCE}")"
cmp "${PAVAC_FINE_TOPOLOGY_V2_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/$(basename "${PAVAC_FINE_TOPOLOGY_V2_CONFIG_SOURCE}")"
cmp "${PAVAC_FINE_TOPOLOGY_V3_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/$(basename "${PAVAC_FINE_TOPOLOGY_V3_CONFIG_SOURCE}")"
cmp "${PAVAC_FINE_TOPOLOGY_V3_FRAME8_CONFIG_SOURCE}" "${CELL_LUMEN_CONFIG_DIR}/$(basename "${PAVAC_FINE_TOPOLOGY_V3_FRAME8_CONFIG_SOURCE}")"

python3 "${APP_DIR}/scripts/bundle_macos_native.py" bundle \
  --executable "${CELL_LUMEN_BACKEND}" \
  --frameworks-dir "${FRAMEWORKS_DIR}"

if ! command -v xcrun >/dev/null 2>&1; then
  echo "xcrun is required to build the native macOS glass bridge." >&2
  exit 1
fi
MACOS_SDK_PATH="$(xcrun --sdk macosx --show-sdk-path)"
MACOS_GLASS_CLANG="$(xcrun --sdk macosx --find clang)"
"${MACOS_GLASS_CLANG}" \
  -dynamiclib \
  -fobjc-arc \
  -O2 \
  -isysroot "${MACOS_SDK_PATH}" \
  -mmacosx-version-min="${MACOS_DEPLOYMENT_TARGET}" \
  -framework AppKit \
  -framework QuartzCore \
  "-Wl,-install_name,${MACOS_GLASS_INSTALL_NAME}" \
  -o "${MACOS_GLASS_LIBRARY}" \
  "${MACOS_GLASS_SOURCE}"

if [ ! -s "${MACOS_GLASS_LIBRARY}" ]; then
  echo "The native macOS glass bridge was not created: ${MACOS_GLASS_LIBRARY}" >&2
  exit 1
fi
for required_symbol in \
  _CGSGlassBridgeVersion \
  _CGSSystemUsesDarkAppearance \
  _CGSInstallGlass \
  _CGSRemoveGlass
do
  if ! /usr/bin/nm -gU "${MACOS_GLASS_LIBRARY}" \
    | /usr/bin/awk -v expected="${required_symbol}" \
      '$NF == expected { found = 1 } END { exit(found ? 0 : 1) }'
  then
    echo "The native macOS glass bridge is missing ${required_symbol}." >&2
    exit 1
  fi
done
if ! /usr/bin/otool -D "${MACOS_GLASS_LIBRARY}" \
  | /usr/bin/awk -v expected="${MACOS_GLASS_INSTALL_NAME}" \
    '$0 == expected { found = 1 } END { exit(found ? 0 : 1) }'
then
  echo "The native macOS glass bridge has the wrong install name." >&2
  exit 1
fi
python3 "${APP_DIR}/scripts/bundle_macos_native.py" verify \
  --executable "${MACOS_GLASS_LIBRARY}" \
  --frameworks-dir "${FRAMEWORKS_DIR}"

if ! command -v codesign >/dev/null 2>&1; then
  echo "codesign is required after changing native library paths." >&2
  exit 1
fi

CODESIGN_IDENTITY="${CELL_GENESIS_CODESIGN_IDENTITY:--}"
codesign_native() {
  local target="$1"
  if [ "${CODESIGN_IDENTITY}" = "-" ]; then
    /usr/bin/codesign --force --sign - "${target}"
  else
    /usr/bin/codesign --force --options runtime --timestamp --sign "${CODESIGN_IDENTITY}" "${target}"
  fi
}

while IFS= read -r -d '' native_library
do
  codesign_native "${native_library}"
done < <(find "${FRAMEWORKS_DIR}" -type f ! -name '._*' ! -name '.DS_Store' -print0)
codesign_native "${CELL_LUMEN_BACKEND}"

/usr/bin/codesign --verify --strict --verbose=2 "${CELL_LUMEN_BACKEND}"
while IFS= read -r -d '' native_library
do
  /usr/bin/codesign --verify --strict --verbose=2 "${native_library}"
done < <(find "${FRAMEWORKS_DIR}" -type f ! -name '._*' ! -name '.DS_Store' -print0)
/usr/bin/codesign --verify --strict --verbose=2 "${MACOS_GLASS_LIBRARY}"
python3 - "${MACOS_GLASS_LIBRARY}" <<'PY'
import ctypes
import os
import sys

library_path = os.path.abspath(sys.argv[1])
bridge = ctypes.CDLL(library_path)
bridge.CGSGlassBridgeVersion.argtypes = []
bridge.CGSGlassBridgeVersion.restype = ctypes.c_int
if bridge.CGSGlassBridgeVersion() != 10:
    raise SystemExit("The native macOS glass bridge returned an unexpected ABI version.")
for symbol in (
    "CGSSystemUsesDarkAppearance",
    "CGSInstallGlass",
    "CGSRemoveGlass",
    "CGSSynchronizeGlass",
    "CGSDumpGlassDiagnostics",
):
    if not hasattr(bridge, symbol):
        raise SystemExit(f"The native macOS glass bridge cannot load {symbol}.")
print(f"Validated native macOS glass bridge: {library_path}")
PY

if [ "${CELL_GENESIS_SKIP_CELL_LUMEN_EQUIVALENCE_CHECK:-0}" = "1" ]; then
  echo "WARNING: Cell Lumen backend equivalence check was skipped by request." >&2
else
  PYTHONDONTWRITEBYTECODE=1 python3 "${APP_DIR}/scripts/verify_cell_lumen_backend.py" \
    --reference "${REFERENCE_BACKEND}" \
    --packaged "${CELL_LUMEN_BACKEND}" \
    --tiff "${EQUIVALENCE_TIFF}" \
    --config "${DEFAULT_CONFIG_SOURCE}" \
    --initial-prior "${INITIAL_PRIOR_SOURCE}" \
    --seed "${EQUIVALENCE_SEED}" \
    --threads 1 \
    --absolute-tolerance 0 \
    --relative-tolerance 0 \
    --reference-working-directory "${CPP_ROOT}" \
    --packaged-working-directory "${CELL_LUMEN_RESOURCES_DIR}"
fi

(
  cd "${CONTENTS_DIR}"
  shasum -a 256 \
    "Helpers/celluniverse" \
    "Resources/CellLumen/config/$(basename "${DEFAULT_CONFIG_SOURCE}")" \
    "Resources/CellLumen/config/$(basename "${BIOPHYSICS_CONFIG_SOURCE}")" \
    "Resources/CellLumen/config/$(basename "${FALLBACK_CONFIG_SOURCE}")" \
    "Resources/CellLumen/config/${INITIAL_PRIOR_BUNDLE_NAME}" \
    "Resources/CellLumen/config/$(basename "${PAVAC_BASE_CONFIG_SOURCE}")" \
    "Resources/CellLumen/config/$(basename "${PAVAC_FINE_TOPOLOGY_MULTI_CONFIG_SOURCE}")" \
    "Resources/CellLumen/config/$(basename "${PAVAC_FINE_TOPOLOGY_V2_CONFIG_SOURCE}")" \
    "Resources/CellLumen/config/$(basename "${PAVAC_FINE_TOPOLOGY_V3_CONFIG_SOURCE}")" \
    "Resources/CellLumen/config/$(basename "${PAVAC_FINE_TOPOLOGY_V3_FRAME8_CONFIG_SOURCE}")" \
    "Resources/CellLumen/config/$(basename "${UNIFIED_CELL_LUMEN_STAGE_V2_CONFIG_SOURCE}")" \
    "Resources/CellLumen/scripts/run_cell_lumen_true_rolling_audit.py" \
    "Resources/CellLumen/scripts/run_cell_lumen_pending_repair_audit.py" \
    "Resources/CellLumen/scripts/export_fine_shape_masks_from_cells.py" \
    "Resources/CellLumen/scripts/prototype_a549_fine_shape.py" \
    "Resources/CellLumen/scripts/prototype_a549_fine_shape_v2.py" \
    "Resources/CellLumen/scripts/prototype_a549_fine_shape_center_only_v4.py" \
    "Resources/CellLumen/scripts/prototype_a549_fine_shape_soft_bound_v5.py" \
    "Resources/CellLumen/scripts/prototype_cell_lumen_fine_shape_multi_instance_v1.py"
) > "${CELL_LUMEN_RESOURCES_DIR}/SHA256SUMS"

cat > "${LAUNCHER_SCRIPT}" <<EOF
#!/bin/zsh
set -u

SCRIPT_DIR="\$(cd "\$(dirname "\$0")" && pwd)"
CONTENTS_DIR="\$(cd "\${SCRIPT_DIR}/.." && pwd)"
APP_DIR="\${CONTENTS_DIR}/Resources/app"
LOG_FILE="${LOG_FILE}"

export CELL_GENESIS_APP_CONTENTS="\${CONTENTS_DIR}"
export PYTHONPATH="\${APP_DIR}/src:\${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="/tmp/cell_genesis_studio_cache"
export NUMBA_CACHE_DIR="/tmp/cell_genesis_studio_numba_cache"
# Resolve this at launch time, not at build time. A hard-coded source checkout
# is neither portable nor a suitable destination for packaged user data.
export CELL_GENESIS_RECOVERY_DIR="\${HOME}/Library/Application Support/Cell Genesis Studio/recovery"
mkdir -p "\${XDG_CACHE_HOME}" "\${NUMBA_CACHE_DIR}" "\${CELL_GENESIS_RECOVERY_DIR}"
cd "\${APP_DIR}" || exit 1

find_napari_python() {
  for candidate in \
    "\${CELLUNIVERSE_PYTHON:-}" \
    "\${CONDA_PREFIX:-}/envs/napari/bin/python" \
    "/opt/anaconda3/envs/napari/bin/python" \
    "/opt/homebrew/Caskroom/miniconda/base/envs/napari/bin/python" \
    "\${HOME}/miniconda3/envs/napari/bin/python" \
    "\${HOME}/anaconda3/envs/napari/bin/python"
  do
    if [ -n "\${candidate}" ] && [ -x "\${candidate}" ]; then
      echo "\${candidate}"
      return 0
    fi
  done
  return 1
}

find_conda() {
  for candidate in \
    "\${CONDA_EXE:-}" \
    "/opt/anaconda3/bin/conda" \
    "/opt/homebrew/bin/conda" \
    "/usr/local/bin/conda" \
    "\${HOME}/miniconda3/bin/conda" \
    "\${HOME}/anaconda3/bin/conda" \
    "/opt/homebrew/Caskroom/miniconda/base/bin/conda"
  do
    if [ -n "\${candidate}" ] && [ -x "\${candidate}" ]; then
      echo "\${candidate}"
      return 0
    fi
  done
  return 1
}

{
  echo "[\$(date '+%Y-%m-%d %H:%M:%S')] launching Cell Universe Studio"
  PYTHON_BIN="\$(find_napari_python || true)"
  if [ -n "\${PYTHON_BIN}" ]; then
    echo "[launcher] using python=\${PYTHON_BIN}"
    exec "\${PYTHON_BIN}" -m celluniverse_napari_app.bootstrap "\$@"
  fi

  CONDA_BIN="\$(find_conda || true)"
  if [ -n "\${CONDA_BIN}" ]; then
    echo "[launcher] using conda=\${CONDA_BIN} env=napari"
    exec "\${CONDA_BIN}" run -n napari env XDG_CACHE_HOME="\${XDG_CACHE_HOME}" NUMBA_CACHE_DIR="\${NUMBA_CACHE_DIR}" python -m celluniverse_napari_app.bootstrap "\$@"
  fi

  LOGIN_CONDA="\$(/bin/zsh -lc 'command -v conda' 2>/dev/null || true)"
  if [ -n "\${LOGIN_CONDA}" ]; then
    echo "[launcher] using login shell conda=\${LOGIN_CONDA} env=napari"
    exec "\${LOGIN_CONDA}" run -n napari env XDG_CACHE_HOME="\${XDG_CACHE_HOME}" NUMBA_CACHE_DIR="\${NUMBA_CACHE_DIR}" python -m celluniverse_napari_app.bootstrap "\$@"
  fi

  echo "[launcher] conda was not found; falling back to python3"
  exec python3 -m celluniverse_napari_app.bootstrap "\$@"
} >> "${LOG_FILE}" 2>&1
EOF
chmod +x "${LAUNCHER_SCRIPT}"

LAUNCHER_COMPILER="$(xcrun --find clang)"
LAUNCHER_SDK="$(xcrun --sdk macosx --show-sdk-path)"
"${LAUNCHER_COMPILER}" \
  -Os \
  -isysroot "${LAUNCHER_SDK}" \
  -mmacosx-version-min="${MACOS_DEPLOYMENT_TARGET}" \
  "${MACOS_LAUNCHER_SOURCE}" \
  -o "${LAUNCHER}"
chmod +x "${LAUNCHER}"
if ! /usr/bin/file "${LAUNCHER}" | /usr/bin/grep -q "Mach-O"; then
  echo "The main application launcher is not a Mach-O executable." >&2
  exit 1
fi

cat > "${PLIST}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleExecutable</key>
  <string>CellGenesisStudio</string>
  <key>CFBundleIconFile</key>
  <string>CellGenesisStudio.icns</string>
  <key>CFBundleIdentifier</key>
  <string>com.celluniverse.cellgenesisstudio</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>${APP_NAME}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${APP_VERSION}</string>
  <key>CFBundleVersion</key>
  <string>${APP_BUILD_VERSION}</string>
  <key>LSMinimumSystemVersion</key>
  <string>${MACOS_DEPLOYMENT_TARGET}</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

create_icns_from_png() {
  local source_png="$1"
  local output_icns="$2"

  python3 - "${source_png}" "${output_icns}" <<'PY'
from pathlib import Path
import sys

from PIL import Image

source = Path(sys.argv[1])
output = Path(sys.argv[2])

image = Image.open(source).convert("RGBA")
side = max(image.size)
canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2), image)

resampling = getattr(Image, "Resampling", Image).LANCZOS
sizes = [
    (16, 16),
    (32, 32),
    (64, 64),
    (128, 128),
    (256, 256),
    (512, 512),
    (1024, 1024),
]
canvas.resize((1024, 1024), resampling).save(
    output,
    format="ICNS",
    sizes=sizes,
)
PY
}

if ! create_icns_from_png "${ICON_SOURCE}" "${RESOURCES_DIR}/CellGenesisStudio.icns"; then
  echo "Could not create CellGenesisStudio.icns from ${ICON_SOURCE}." >&2
  exit 1
fi
if command -v iconutil >/dev/null 2>&1; then
  ICON_VALIDATION_DIR="${RESOURCES_DIR}/CellGenesisStudioValidation.iconset"
  rm -rf "${ICON_VALIDATION_DIR}"
  if ! iconutil -c iconset "${RESOURCES_DIR}/CellGenesisStudio.icns" -o "${ICON_VALIDATION_DIR}"; then
    echo "iconutil could not read the completed CellGenesisStudio.icns." >&2
    exit 1
  fi
  if [ ! -s "${ICON_VALIDATION_DIR}/icon_512x512@2x.png" ]; then
    echo "The completed application icon does not contain its 1024 pixel image." >&2
    exit 1
  fi
  rm -rf "${ICON_VALIDATION_DIR}"
fi
if [ ! -s "${RESOURCES_DIR}/CellGenesisStudio.icns" ]; then
  echo "The application icon is missing from the completed bundle." >&2
  exit 1
fi

for workspace_number in {2..9}
do
  helper_bundle="${HELPERS_DIR}/Cell Universe Studio ${workspace_number}.app"
  helper_contents="${helper_bundle}/Contents"
  helper_macos="${helper_contents}/MacOS"
  helper_resources="${helper_contents}/Resources"
  helper_launcher="${helper_macos}/CellGenesisStudioWorkspace"
  helper_launcher_script="${helper_resources}/launcher.zsh"
  helper_plist="${helper_contents}/Info.plist"
  helper_icon="${helper_resources}/Workspace.icns"

  mkdir -p "${helper_macos}" "${helper_resources}"

  if (( workspace_number % 2 == 0 )); then
    helper_icon_source="${WORKSPACE_ENERGY_ICON_SOURCE}"
  else
    helper_icon_source="${WORKSPACE_RING_ICON_SOURCE}"
  fi
  if ! create_icns_from_png "${helper_icon_source}" "${helper_icon}"; then
    echo "Could not create the icon for workspace ${workspace_number}." >&2
    exit 1
  fi

  cat > "${helper_launcher_script}" <<EOF
#!/bin/zsh
set -u

SCRIPT_DIR="\$(cd "\$(dirname "\$0")" && pwd)"
HELPER_CONTENTS="\$(cd "\${SCRIPT_DIR}/.." && pwd)"
MAIN_CONTENTS="\$(cd "\${HELPER_CONTENTS}/../../.." && pwd)"

exec "\${MAIN_CONTENTS}/MacOS/CellGenesisStudio" \
  --workspace-only \
  --workspace-number "${workspace_number}" \
  "\$@"
EOF
  chmod +x "${helper_launcher_script}"
  cp "${LAUNCHER}" "${helper_launcher}"
  chmod +x "${helper_launcher}"
  if ! /usr/bin/file "${helper_launcher}" | /usr/bin/grep -q "Mach-O"; then
    echo "Workspace ${workspace_number} launcher is not a Mach-O executable." >&2
    exit 1
  fi

  cat > "${helper_plist}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>Cell Universe Studio ${workspace_number}</string>
  <key>CFBundleExecutable</key>
  <string>CellGenesisStudioWorkspace</string>
  <key>CFBundleIconFile</key>
  <string>Workspace.icns</string>
  <key>CFBundleIdentifier</key>
  <string>com.celluniverse.cellgenesisstudio.workspace${workspace_number}</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Cell Universe Studio ${workspace_number}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${APP_VERSION}</string>
  <key>CFBundleVersion</key>
  <string>${APP_BUILD_VERSION}</string>
  <key>LSMinimumSystemVersion</key>
  <string>${MACOS_DEPLOYMENT_TARGET}</string>
  <key>LSMultipleInstancesProhibited</key>
  <true/>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

  clear_bundle_metadata "${helper_bundle}"
  codesign_native "${helper_bundle}"
  /usr/bin/codesign --verify --strict --verbose=2 "${helper_bundle}"
done

CPP_SOURCE_HASH_FINAL="$(hash_cpp_sources)"
if [ "${CPP_SOURCE_HASH_BEFORE}" != "${CPP_SOURCE_HASH_FINAL}" ]; then
  echo "The C++ source tree changed while creating the app bundle. The app bundle was stopped." >&2
  exit 1
fi

clear_bundle_metadata "${BUNDLE_DIR}"
codesign_native "${BUNDLE_DIR}"
/usr/bin/codesign --verify --deep --strict --verbose=2 "${BUNDLE_DIR}"

# Refresh Launch Services after replacing an app at the same path. Otherwise
# Finder can keep the old launcher metadata and report kLSNoExecutableErr even
# though the rebuilt bundle already contains a valid Mach-O executable.
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [ "${CELL_GENESIS_REGISTER_APP:-0}" = "1" ] && [ -x "${LSREGISTER}" ]; then
  "${LSREGISTER}" -f "${BUNDLE_DIR}" || \
    echo "WARNING: Launch Services registration did not refresh." >&2
fi

echo "Created: ${BUNDLE_DIR}"
echo "Bundled Cell Lumen backend: ${CELL_LUMEN_BACKEND}"
echo "Bundled native macOS glass bridge: ${MACOS_GLASS_LIBRARY}"
echo "C++ source hash remained unchanged: ${CPP_SOURCE_HASH_FINAL}"
echo "Runtime log: ${LOG_FILE}"

# Normal builds publish only after every verification succeeds. An explicit
# bundle destination remains a staging build, never an implicit installation.
if [ -z "${CELL_GENESIS_BUNDLE_DIR:-}" ] && [ "${CELL_GENESIS_PUBLISH_APP:-1}" = "1" ]; then
  PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/envs/napari/bin/python \
    "${APP_DIR}/scripts/publish_latest_macos_app.py"
fi
