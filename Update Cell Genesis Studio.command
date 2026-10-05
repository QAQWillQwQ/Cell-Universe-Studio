#!/bin/zsh
set -eu
APP_PROJECT="${0:A:h}"
echo 'Save your work and quit all Studio windows before updating.'
if /opt/anaconda3/envs/napari/bin/python "$APP_PROJECT/scripts/publish_latest_macos_app.py"; then
  echo 'Update complete. Your existing Dock icon now opens the latest version.'
else
  echo 'Update did not complete. Read the message above; no running editor was stopped.'
fi
echo 'Press Enter to close this window.'
read -r
