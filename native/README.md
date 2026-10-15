# Native Cell Lumen build

This target compiles the checked in snapshot at `algorithms/CellLumen`. It does not
look for a sibling CellUniverse repository. The import manifest records the
original source; local portability changes deliberately have different hashes.
A rebuilt backend must receive its own platform binding and scientific validation.
It must never be presented as the old binary just by skipping a SHA256 check.

Requirements: CMake 3.20+, C++17 compiler and OpenCV development libraries with
core, imgproc and imgcodecs. yaml-cpp is included. Python is needed for the process
contract test. The native binaries are a CLI used by Studio, not the graphical app.

```sh
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release --parallel 2
ctest --test-dir build/native -C Release --output-on-failure
```

Windows uses Visual Studio 2022 and the OpenCV CMake package (for example vcpkg
`opencv4[core,tiff]`). Point `CMAKE_TOOLCHAIN_FILE` at the vcpkg toolchain at the
first configure. MSVC builds embed a UTF-8 process manifest for Windows 10 1903+
and Windows 11, enabling paths containing non-ASCII characters. OpenMP is disabled
by default with MSVC: the legacy `/openmp` implementation cannot compile some
existing reductions. A compiler supporting OpenMP 3.1+ may explicitly enable
`CELL_LUMEN_ENABLE_OPENMP`. This changes parallel execution, not algorithm rules.

`celluniverse` runs Auto Detect; `standalone_candidate_ledger_audit` is also needed
by G2's ML runtime. `cmake --install` stages both in `bin`; it does not collect the
OpenCV, OpenMP or compiler DLLs. The app packaging step must bundle and sign all
required libraries. Build success alone does not establish store readiness.

The process contract test checks Unicode paths, exact argument boundaries,
nonzero exits, invalid requests, timeouts and descendant cleanup. Windows uses
CreateProcessW without a shell and assigns Python to a Job object before it starts.
macOS retains posix_spawn with process group termination.

`python scripts/native_portability_smoke.py --help` describes the synthetic TIFF
and candidate ledger I/O smoke. Use the standalone unified STAGE_v3 configuration.
That smoke exercises paths and executable loading; it does not establish accuracy,
that ML ran, or equivalence with a historical stable preset.

Windows execution must be checked on a Windows runner before publishing. Tests
run on macOS cannot verify the Windows process branch or DLL distribution.

For migration validation only, `scripts/native_portability_verify_migration.py`
compares a separately supplied original algorithm tree to this repository using a
real TIFF. Both presets are copied under new names outside either tree; Studio's
resource resolver must select every runtime and model from the explicit root.
G2 is a pass only if a model forward pass completes and the native bridge applies
its output. Exact CSV comparisons preserve row and column order. An optional
`--rebuilt-binary` measures a new compilation separately and does not modify any
stable preset or register a replacement backend. The original algorithm tree is
needed by this comparison tool only, never by the standalone app.
