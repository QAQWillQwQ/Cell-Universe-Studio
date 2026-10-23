#!/bin/zsh
set -eu

cd -- "$(dirname -- "$0")"
echo "Save your annotations and quit every Studio window before installing."
echo "The installer checks the prepared build first, then checks running Studio windows."
echo "An older build cannot install while source changes are still in progress."
python_executable="${CELL_GENESIS_BUILD_PYTHON:-/Volumes/T9/🦠Cell Universe/🟣Output/⎔Cell_Universe_Studio_App_Biuld/Required_Build_Resources/Python_3.12_Studio_And_Algorithms/bin/python}"
if "$python_executable" -B scripts/build_studio_macos.py --mode local --install; then
  echo "Latest verified Studio is installed in Dist."
else
  echo "Installation did not finish. Read the reason above; do not delete the existing app."
fi
read "?Press Return to close this window. "
