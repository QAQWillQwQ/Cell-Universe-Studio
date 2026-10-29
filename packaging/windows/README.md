# Windows x64 candidate pipeline

## Double click build on Windows 11 x64

1. Clone or pull **Cell Universe Studio** into a checkout such as `Cell_Universe_Studio`, including its tracked algorithm source
   and model files. The separate parent CellUniverse repository is not needed.
   The history includes long filenames. In an existing checkout use
   `git -c core.longpaths=true pull`; for a new clone use
   `git -c core.longpaths=true clone <Studio-repo-URL> C:\CGS` (replace the URL).
   Enable Windows **Win32 long paths**, or choose **Disable path length limit**
   in the Python installer if necessary. The helper tests actual long file I/O
   before large dependency downloads and reports how to fix it; it does not
   silently change administrator policies. Restart Windows if you change them.
   If Git LFS is enabled in your checkout, finish `git lfs pull` as well; resource
   hash checks reject incomplete model downloads.
   Repository attributes preserve exact hashed algorithm bytes even when Git for
   Windows has `core.autocrlf=true`. If an older checkout already converted those
   files and reports resource hash failures, preserve local work and use a fresh
   clone with these attributes; do not reset or overwrite your edited files.
2. In Explorer, double click **`Build Studio Windows.cmd`** at the repo root.
   Choose a build folder, preferably a short local path such as `D:\StudioBuild`.
   Network access is needed for the first dependency installation. Keep the
   console open; the first C++ dependency build can take a long time.
3. Missing Python **3.11 x64** or **Visual Studio 2022 C++ Build Tools with the
   Windows SDK** is reported. The helper offers installation through Microsoft
   winget **only after you type `YES`**. You may install them yourself instead.
   Restart and rerun if the installer requests a restart. Git for Windows must
   already be installed. No global Python packages or permanent execution policy
   are changed. Tools and packages downloaded here retain their own licenses.
4. The helper creates an isolated environment, installs CPU Torch (not CUDA),
   builds OpenCV/TIFF with official Microsoft vcpkg, runs packaging regression
   tests, builds the native EXEs, collects their DLLs including the Microsoft
   C++ runtime, derives explicit experimental Windows presets, and packages the
   latest source. It then checks the frozen worker, offscreen GUI and native
   Unicode TIFF/CSV I/O without the developer PATH.
5. After all gates pass, accept the launch prompt or double click
   **`Run Studio Windows.cmd`** later. The checked build path is recorded in
   `output/windows/latest.json`. A failed attempt never updates that pointer.

Allow **at least 20 GiB free on the build drive at first setup**, plus separate
system-drive space for Visual Studio/Windows SDK (often another 10+ GB). These
are planning allowances, not guarantees. A drive with only 14 GB free is not a
safe choice for a fresh Windows toolchain build. Final CPU packages are expected
to be roughly **2-4 GB**, but the actual Windows report and folder size are
authoritative; no Windows artifact has been built on this Mac.

The app is at:

```text
<chosen folder>\run-<time>-<id>\package\dist\Cell Universe Studio\Cell Universe Studio.exe
```

**Distribute the entire `Cell Universe Studio` folder**, including `_internal`
and `CellGenesisWorker.exe`, not just the main EXE. After building, recipients
need neither this repository nor Python/Visual Studio. The reference CSVs verified by the GT manifest,
including A549 and unfinished work, are bundled. TIFF images and new private
annotations remain separate user files. The reference library is a versioned
snapshot, not automatic online team synchronization.

Each attempt keeps `build_report.json` and step logs. Dependency setup has a
`setup-*.log` in the chosen folder. Send those logs when reporting a failure.
Existing builds, `Dist`, user CSVs and historical presets are not deleted. Once
the new app is accepted, obsolete `run-*` folders may be removed deliberately;
keep the folder referenced by `latest.json`. Avoid two concurrent builds in the
same checkout, since they share the generated native staging folder.

Advanced options from a terminal (no admin shell required for the build):

```powershell
.\scripts\build_windows.ps1 -OutputRoot D:\StudioBuild -NoLaunch
.\scripts\build_windows.ps1 -OutputRoot D:\StudioBuild -AcceptanceManifest D:\Cases\acceptance.json
```

`-NonInteractive` refuses missing prerequisites instead of approving their
installation. `-Jobs 2` is the default to limit peak memory. An existing vcpkg
checkout is reused without silently pulling it; its exact commit, Studio commit,
working tree status and resolved Python dependencies are recorded for diagnosis.

This is a **native Windows x64 test candidate**, not a Mac-to-Windows cross
compiler or a Store-ready signed release. Automated gates do not prove normal
desktop rendering, driver compatibility, scientific output equivalence or every
editing workflow. Unless an explicit real acceptance manifest is supplied,
`real_detection_acceptance` remains `pending`. Historical Mac YAML/checkpoints
stay unchanged; generated Windows preset copies retain `UNVERIFIED` status.
First test: open your TIFF folder, choose the Windows candidate preset, run Auto
Detect including G2, import GT, edit, save/reopen CSV, and test sync lineage and
replay. Windows 10 needs its own subsequent test; ARM64 is not covered here.

## GitHub workflow

The manual `Standalone candidates` workflow builds the native EXE and ledger on
Windows Server 2022 x64, stages their app-local OpenCV/TIFF DLLs, and derives new
`UNVERIFIED` Windows preset copies. It deliberately packages only that selected
experiment. Historical Mac presets and checkpoints are not edited or relabeled.
The CPU PyTorch wheel avoids shipping an unnecessary CUDA runtime.

`verify_candidate.py` rejects wrong executable/DLL architectures, removes Python,
Qt, algorithm overrides and the developer PATH, runs the bundled worker self test
and checks native TIFF/CSV I/O with Unicode paths. The fixture-generating harness
still uses build Python. This is not a clean-machine GUI test, ML accuracy result,
or evidence that a Windows 10/11 graphics driver works.

## Explicit real detection comparisons

The workflow's optional `windows_acceptance_manifest` input is a tracked path in
the checkout. No dataset is downloaded or uploaded by this helper. Supply only
fixtures which may legally be included in that checkout. Paths in the JSON are
relative to its own directory and cannot escape it. Exact source hashes prevent
the wrong TIFF or a changed reference from silently passing:

```json
{
  "schema": "cell_genesis_windows_acceptance_v1",
  "cases": [
    {
      "preset": "Cell_illuminate_G2GeometrySelectionRelation_20261004.1522.yaml",
      "require_ml": true,
      "tiff": "eligible_frame.tif",
      "tiff_sha256": "REPLACE_WITH_REAL_SHA256",
      "reference_csv": "expected.csv",
      "reference_csv_sha256": "REPLACE_WITH_REAL_SHA256"
    }
  ]
}
```

G2 eligible input must set `require_ml: true`: completed model forward calls and
an applied bridge receipt must agree. Brightness-only cases must explicitly set
it false. The reference CSV is used only after inference, never to select cells.
Current comparisons require exact numeric output; do not relax a failing check
without a separately documented scientific tolerance decision. Without supplied
fixtures the report keeps `real_detection_acceptance: pending`. Passing supplied
cases does not approve all presets, lineage, replay or clean-machine GUI use.

Run the same probe from a native Windows build environment:

```powershell
python packaging/windows/verify_candidate.py --bundle "E:/Studio/dist/Cell Universe Studio" --candidate-relative runtime/platform_windows_x86_64_CONTENT_HASH --output E:/Studio/windows-evidence --acceptance-manifest tests/fixtures/acceptance.json
```

## Unsigned MSIX preparation

After the candidate passes its checks, use a Windows SDK shell and the actual
identity, publisher distinguished name and publisher display name from the
owner's certificate/Partner Center record. `MaxVersionTested` must be the actual
tested Windows OS build, not an assumed Windows 11 version. Replace all
placeholders and the example OS build with real validated metadata:

```powershell
./packaging/windows/make_msix.ps1 -AppFolder "E:/Studio/dist/Cell Universe Studio" -IdentityName "REAL_PARTNER_CENTER_IDENTITY" -Publisher "CN=REAL_PUBLISHER" -PublisherDisplayName "Real publisher" -MaxVersionTested "10.0.26100.0" -Output "E:/Studio/CellGenesisStudio.msix"
```

The script validates main, worker and default native PE architectures, keeps the
whole `_internal` dependency tree, rejects incomplete/external links, checks MSIX
version bounds, XML-escapes owner metadata, and refuses to overwrite an existing
package. Its large staging directory is on the output drive, not system TEMP.
The payload must remain present; an EXE alone is not the application.

This creates an **unsigned** package only. Owner signing, license approval,
Windows App Certification Kit, normal-user install/uninstall, real Windows 10/11
file access, GPU interaction, detection and replay remain separate release gates.
No certificate, Partner Center identity or Store approval is fabricated here.
The default manifest minimum is Windows 10 version 2004 (build 19041), not every
historical Windows 10 release. Windows ARM64 and Linux are not validated by this
x64 pipeline.
# Compressed data acceptance

Windows builds run the same mandatory LZW, Deflate, PackBits, Zstd and Blosc
decode checks as Mac builds. Studio no longer needs numcodecs for its own Zarr
reader; imagecodecs native modules are explicitly collected. The tested reader
is pinned to tifffile 2023.4.12 with NumPy 1.x compatible imagecodecs builds.

For real local datasets, pass `-DatasetReadCases C:\data\cases.json` to
`scripts/build_windows.ps1`. Prepare the JSON with
`python scripts/prepare_dataset_acceptance.py --output C:\data\cases.json`
after configuring Gallery, or provide an explicit cases file. The source and
frozen worker must decode identical pixels and GT values. This does not replace
native Windows UI, WACK, install/uninstall or Store certification checks.

See [desktop Store requirements](../STORE_READINESS.md) for official policies,
typical review timing, and current blockers. Neither the MSIX script nor a
passing portable build means Microsoft or Apple has approved the application.
