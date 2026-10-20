# Windows x64 candidate pipeline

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
python packaging/windows/verify_candidate.py --bundle "E:/Studio/dist/Cell Genesis Studio" --candidate-relative runtime/platform_windows_x86_64_CONTENT_HASH --output E:/Studio/windows-evidence --acceptance-manifest tests/fixtures/acceptance.json
```

## Unsigned MSIX preparation

After the candidate passes its checks, use a Windows SDK shell and the actual
identity, publisher distinguished name and publisher display name from the
owner's certificate/Partner Center record. `MaxVersionTested` must be the actual
tested Windows OS build, not an assumed Windows 11 version. Replace all
placeholders and the example OS build with real validated metadata:

```powershell
./packaging/windows/make_msix.ps1 -AppFolder "E:/Studio/dist/Cell Genesis Studio" -IdentityName "REAL_PARTNER_CENTER_IDENTITY" -Publisher "CN=REAL_PUBLISHER" -PublisherDisplayName "Real publisher" -MaxVersionTested "10.0.26100.0" -Output "E:/Studio/CellGenesisStudio.msix"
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
