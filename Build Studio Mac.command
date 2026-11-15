#!/bin/zsh
set -eu
project="${0:A:h}"
maintainer_root='/Volumes/T9/🦠Cell Universe/🟣Output/⎔Cell_Universe_Studio_App_Biuld'
build_root="${CELL_GENESIS_BUILD_ROOT:-}"
if [[ -z "$build_root" ]]; then
  if [[ "$project" == /Users/wangyiding/CellUniverse/Cell_Universe_Studio ]]; then
    build_root="$maintainer_root"
    for attempt in 1 2 3; do
      [[ -d "$build_root" ]] && break
      sleep 1
    done
    if [[ ! -d "$build_root" ]]; then
      print -u2 'Reconnect T9 before building. No system disk fallback is used.'
      exit 1
    fi
  else
    print 'Choose an existing dedicated build folder outside the repository.'
    print 'Python, downloaded dependencies, caches and candidates will be stored there.'
    read 'build_root?Full build folder path: '
  fi
fi
if [[ ! -d "$build_root" ]]; then
  print -u2 'The chosen build folder does not exist. Create it, then run this command again.'
  exit 1
fi
build_root="${build_root:A}"
# An unmounted /Volumes directory can remain on the system disk. Check the
# actual mount table before any cache directory or Homebrew operation.
if [[ "$build_root" == /Volumes/* ]]; then
  volume_relative="${build_root#/Volumes/}"
  build_volume="/Volumes/${volume_relative%%/*}"
  volume_ready=0
  for attempt in 1 2 3; do
    if [[ "$(/sbin/mount)" == *" on $build_volume ("* ]]; then
      volume_ready=1
      break
    fi
    sleep 1
  done
  if (( ! volume_ready )); then
    print -u2 -- "Reconnect $build_volume before building. No system disk fallback is used."
    exit 1
  fi
fi
if [[ "$build_root" == / || "$build_root" == "$project" || "$build_root" == "$project"/* || "$project" == "$build_root"/* ]]; then
  print -u2 'Choose a dedicated build folder outside the source checkout.'
  exit 1
fi
mac_version="$(/usr/bin/sw_vers -productVersion)"
if [[ "$(/usr/bin/uname -m)" != arm64 ]] || (( ${mac_version%%.*} < 26 )); then
  print -u2 'This release requires Apple Silicon and macOS 26 or newer (run outside Rosetta).'
  exit 1
fi
if ! /usr/bin/xcrun --sdk macosx --show-sdk-version >/dev/null 2>&1; then
  print 'Install Apple Command Line Tools in the system dialog, then run this command again.'
  /usr/bin/xcode-select --install || true
  exit 1
fi
python_executable="${CELL_GENESIS_BUILD_PYTHON:-}"
arguments=()
if [[ -n "$python_executable" ]]; then
  arguments+=(--python "$python_executable")
elif [[ "$build_root" == "$maintainer_root" ]]; then
  python_executable="$build_root/Required_Build_Resources/Python_3.12_Studio_And_Algorithms/bin/python"
else
  brew_executable="$(command -v brew || true)"
  [[ -n "$brew_executable" ]] || brew_executable=/opt/homebrew/bin/brew
  if [[ ! -x "$brew_executable" ]]; then
    print -u2 'Install Homebrew from https://brew.sh once, then rerun. System setup may need your password.'
    exit 1
  fi
  bootstrap_cache="$build_root/Required_Build_Resources/bootstrap_cache"
  mkdir -p "$bootstrap_cache/temp"
  TMPDIR="$bootstrap_cache/temp" HOMEBREW_TEMP="$bootstrap_cache/temp" HOMEBREW_CACHE="$bootstrap_cache/homebrew" "$brew_executable" install python@3.12
  python_executable="$("$brew_executable" --prefix python@3.12)/bin/python3.12"
fi
if [[ ! -x "$python_executable" ]]; then
  print -u2 'The selected Python is unavailable. Reconnect its volume or correct CELL_GENESIS_BUILD_PYTHON.'
  exit 1
fi
print '1. Local App: retain the Python environment and checkout; verify and install into Dist (default)'
print '2. Standalone App: bundle Python and dependencies for other computers'
read 'choice?Choose 1 or 2: '
mode=local
[[ "${choice:-1}" == 2 ]] && mode=standalone
"$python_executable" -B "$project/scripts/bootstrap_studio_macos.py" --build-root "$build_root" --mode "$mode" "${arguments[@]}"
read '?Finished. Press Return to close. '
