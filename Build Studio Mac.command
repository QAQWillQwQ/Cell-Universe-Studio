#!/bin/zsh
set -eu
project="${0:A:h}"
build_root="${CELL_GENESIS_BUILD_ROOT:-/Volumes/T9/🦠Cell Universe/🟣Output/⎔Cell_Universe_Studio_App_Biuld}"
python_executable="${CELL_GENESIS_BUILD_PYTHON:-}"
if [[ -z "$python_executable" ]]; then
  if [[ -x "$project/.venv/bin/python" ]]; then
    python_executable="$project/.venv/bin/python"
  else
    python_executable="$build_root/Required_Build_Resources/Python_3.12_Studio_And_Algorithms/bin/python"
  fi
fi
if [[ ! -x "$python_executable" ]]; then
  print 'Choose the Python environment where you installed Studio with g2 and packaging dependencies.'
  read 'python_executable?Full path to Python: '
fi
if [[ ! -x "$python_executable" ]]; then
  print -u2 'Python is unavailable. See STANDALONE.md to create a complete environment.'
  exit 1
fi
if [[ ! -d "$build_root" ]]; then
  print 'Choose an existing dedicated build folder outside this repository (see STANDALONE.md).'
  read 'build_root?Full build folder path: '
fi
print '1. Local App: use shared environment, verify and install into Dist (default)'
print '2. Standalone App: include dependencies, prepare a separate distributable package'
read 'choice?Choose 1 or 2: '
if [[ "${choice:-1}" == 2 ]]; then
  "$python_executable" -B "$project/scripts/build_studio_macos.py" --python "$python_executable" --build-root "$build_root" --mode standalone
else
  "$python_executable" -B "$project/scripts/build_studio_macos.py" --python "$python_executable" --build-root "$build_root" --mode local --install
fi
read '?Finished. Press Return to close. '
