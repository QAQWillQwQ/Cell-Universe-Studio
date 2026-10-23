#!/bin/zsh
set -eu
project="${0:A:h}"
python_executable="${CELL_GENESIS_BUILD_PYTHON:-/Volumes/T9/🦠Cell Universe/🟣Output/⎔Cell_Universe_Studio_App_Biuld/Required_Build_Resources/Python_3.12_Studio_And_Algorithms/bin/python}"
print '1. Local App: use shared environment, verify and install into Dist (default)'
print '2. Standalone App: include dependencies, prepare a separate distributable package'
read 'choice?Choose 1 or 2: '
if [[ "${choice:-1}" == 2 ]]; then
  "$python_executable" -B "$project/scripts/build_studio_macos.py" --mode standalone
else
  "$python_executable" -B "$project/scripts/build_studio_macos.py" --mode local --install
fi
read '?Finished. Press Return to close. '
