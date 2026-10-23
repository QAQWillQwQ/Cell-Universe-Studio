#!/bin/zsh
set -eu
APP_PROJECT="${0:A:h}"
echo 'Save your work and quit all Studio windows before updating.'
python_executable="${CELL_GENESIS_BUILD_PYTHON:-/Volumes/T9/🦠Cell Universe/🟣Output/⎔Cell_Universe_Studio_App_Biuld/Required_Build_Resources/Python_3.12_Studio_And_Algorithms/bin/python}"
if "$python_executable" -B "$APP_PROJECT/scripts/build_studio_macos.py" --mode local --install; then
  echo 'Update complete. Your existing Dock icon now opens the latest version.'
else
  echo 'Update did not complete. Read the message above; no running editor was stopped.'
fi
echo 'Press Enter to close this window.'
read -r
