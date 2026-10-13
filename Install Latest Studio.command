#!/bin/zsh
set -eu

cd -- "$(dirname -- "$0")"
echo "Save your annotations and quit every Studio window before installing."
echo "The installer checks the prepared build first, then checks running Studio windows."
echo "An older build cannot install while source changes are still in progress."
if PYTHONDONTWRITEBYTECODE=1 python3 scripts/publish_latest_macos_app.py; then
  echo "Latest verified Studio is installed in Dist."
else
  echo "Installation did not finish. Read the reason above; do not delete the existing app."
fi
read "?Press Return to close this window. "
