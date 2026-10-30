# Startup presentation

The Fancy startup writes **Cell Universe**, then **Studio**, following the
calligraphic pen routes. Loops run in both directions; dots and the t crossbar
are drawn after the word's main strokes. The finished lettering keeps the
original smooth outline and its letter holes.

| Change | Edit |
| --- | --- |
| Pen order, centerline or nib width | `resources/startup_growing/handwriting_strokes.json` |
| Finished letter shapes | `resources/startup_growing/glyph_paths.json` |
| Native material, display clock and vector cache | `native/macos_growing_glass.swift` |
| Portable vector drawing | `startup/handwriting.py` |
| Presentation window, fallback and ready handoff | `startup/startup_growing_glass.py` |
| Main application's helper lifecycle | `startup/startup_process.py` |

Paths in this table are relative to the application package, except `native/`,
which is at the repository root.

## Editing the pen routes

Coordinates use the artwork's 1672 by 941 canvas. Each route has a start point,
cubic Bezier segments, a nib width and a fixed region restricting it to the
intended letter. A segment lists two control points and an endpoint. Regions
do not move across the text: they prevent a wide pen from revealing a nearby
letter before its turn.

The native renderer uses 481 prepared vector stages. Rebuild them on macOS 26
with the installed Xcode command line tools after changing either JSON file:

```sh
python scripts/build_handwriting_paths.py --work \
  '/Volumes/T9/🦠Cell Universe/🟣Output/⎔Cell_Universe_Studio_App_Biuld/handwriting_vectors'
```

Commit both JSON files and `handwriting_paths.bin`. The binary includes a hash
of both inputs; stale vectors are rejected. The generator validates the
complete pen coverage, holes, drawing order and stored vectors before replacing
the cache. Both application package modes carry these same files.

These are vector shapes, not pictures of glass. On supported macOS releases,
SwiftUI applies the native glass material to the current shape against the
live desktop. Preparing the shapes once keeps complex path operations off the
animation thread. On other systems the same pen routes draw a neutral vector
fallback; they do not simulate macOS refraction.

The reveal takes about 2.7 seconds and follows the display clock, independently
of loading milestones. It can finish while a permission dialog waits for the
user; the helper remains open until the application reports readiness. Early
readiness does not skip the remaining handwriting.

`archives/startup_scan_v3` preserves the earlier horizontal reveal. Earlier
liquid versions and their resources remain archived separately.
