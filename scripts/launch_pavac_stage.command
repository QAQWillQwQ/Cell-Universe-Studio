#!/bin/zsh
# Run the current checkout UI and native backend, with the staged YAML selected.
set -eu
STUDIO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CPP_DIR="${CELLUNIVERSE_CPP_ROOT:-$(cd "${STUDIO_DIR}/.." && pwd)/C++}"
UI_PYTHON=""
for candidate in "${CELLUNIVERSE_PYTHON:-}" "/opt/anaconda3/envs/napari/bin/python" \
  "/opt/homebrew/Caskroom/miniconda/base/envs/napari/bin/python" \
  "${HOME}/miniconda3/envs/napari/bin/python" "${HOME}/anaconda3/envs/napari/bin/python"; do
  if [[ -n "${candidate}" && -x "${candidate}" ]]; then
    UI_PYTHON="${candidate}"
    break
  fi
done
if [[ -z "${UI_PYTHON}" ]]; then
  print -u2 "Set CELLUNIVERSE_PYTHON to your Studio Python environment."
  exit 1
fi
export CELL_GENESIS_CELL_LUMEN_BINARY="${CPP_DIR}/build/celluniverse"
[[ -x "${CELL_GENESIS_CELL_LUMEN_BINARY}" ]] || { print -u2 "Build the Cell Lumen backend first."; exit 1; }
export CELL_GENESIS_AUTO_CONFIG="$(${UI_PYTHON} -B -c '
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])/"config"
release=json.loads((root/"cell_lumen_neural_stage_release.json").read_text())
path=root/release["yaml"]
assert hashlib.sha256(path.read_bytes()).hexdigest()==release["yaml_sha256"], "Stage YAML changed; regenerate its release index."
print(path)
' "${CPP_DIR}")"
# Selecting a stage config is separate from the legacy default configuration:
# overriding that default would also attach its C. elegans initial prior.
unset CELL_GENESIS_APP_CONTENTS CELL_GENESIS_CELL_LUMEN_DEFAULT_CONFIG CELL_GENESIS_CELL_LUMEN_INITIAL_PRIOR
export CELLUNIVERSE_CPP_ROOT="${CPP_DIR}"
export PYTHONPATH="${STUDIO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export CELL_GENESIS_OUTPUT_DIR="${CELL_GENESIS_OUTPUT_DIR:-/Volumes/T9/🦠Cell Universe/🟣Output/🎯Goal Set_Cell Lumen Pavac高质量3D Segmentation/Studio_stage}"
[[ -d "$(dirname "${CELL_GENESIS_OUTPUT_DIR}")" ]] || { print -u2 "The configured output volume is unavailable."; exit 1; }
export CELL_GENESIS_AUTO_CACHE_DIR="${CELL_GENESIS_OUTPUT_DIR}/.auto_detection"
print "Stage YAML: ${CELL_GENESIS_AUTO_CONFIG}"
print "Backend: ${CELL_GENESIS_CELL_LUMEN_BINARY}"
print "Saved results: ${CELL_GENESIS_OUTPUT_DIR}"
print "Auto detection working files: ${CELL_GENESIS_AUTO_CACHE_DIR}"
cd "${STUDIO_DIR}"
exec "${UI_PYTHON}" -B -m celluniverse_napari_app.bootstrap "$@"
