# Video export

| File | Responsibility |
| --- | --- |
| `video_export_panel.py` | Choose a CSV, show the matched sequence, configure quality and run or cancel a worker |
| `video_source.py` | Resolve dataset references and exact TIFF frames, reuse the editor's CSV import and pin the input hash |
| `showcase.py` | Project TIFFs and ellipsoids through the same physical camera, draw saved lineage, stream and verify H.264 MP4 |
| `movie_pipeline.py` | Existing movie helpers and bundled FFmpeg resolution |
| `video.py` | Historical video entry points |

The page uses a separate process so rendering cannot block editing. Local mode
uses its shared Python; standalone mode uses `CellGenesisWorker`. Both dispatch
the same renderer. A cancellation marker works on macOS and Windows and lets the
worker remove its incomplete file before exiting.

The renderer produces a maximum intensity projection of the 3D TIFF and projects
the calibrated ellipsoid rings through the same camera. It is a presentation of
the saved ellipsoid annotations, not a voxel segmentation or new inference run.
The view bounds and intensity range stay fixed through a sequence. Family colors
come from the imported CSV. Explicitly unlinked observations never become tracks
because a detector reused a name. Needs Review remains visible in the output.
Saved automatic candidates use dashed edges; their manual confirmation flag
stays unchanged. Isolated observations appear separately from connected trees
so they cannot squeeze the lineage into a small corner.

The worker writes to a unique partial MP4, checks every encoded frame and the
source CSV hash, then replaces the destination. The adjacent JSON receipt records
the exact TIFF filenames, cell counts, calibration and CSV hash. The original
annotations and images are read only. No separate algorithm checkout is needed.

Tests: `tests/test_video_export.py`, `tests/test_first_run_sources.py` and
`tests/test_loader_integrations.py`. Real data and Windows package acceptance
remain separate from synthetic and dispatch tests.
