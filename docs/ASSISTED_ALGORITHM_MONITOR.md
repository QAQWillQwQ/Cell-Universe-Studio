# Run and review an algorithm sequence

Open **Algorithm Monitor > Run & review**. Choose the complete pipeline YAML,
TIFF folder, dataset name and frame range. Each run has its own session folder
on the external experiment drive. A reviewed CSV is optional: when supplied,
only records through the chosen starting frame are used as initialization.
Later CSV rows are not available to inference.

**Human assisted** pauses when the engine reports an ambiguous decision, an
unresolved image review, suspicious volume change or a missing identity.
**Automatic** records warnings and continues; confirmed category conflicts
still require attention. A warning means uncertainty, not proof of an error.
These checks cannot guarantee detection of every algorithm mistake.

The main view shows the raw 3D image and ellipsoids. Red outlines identify
objects associated with the review. A missing object's last known location is
shown as a red cross, explicitly distinguished from a current detection. The
recorded lineage below the image supports selecting a frame. The left panel
shows the current stage, accepted frame and review reasons.

When a frame needs review, Studio sounds an alert and requests a macOS
notification. System notification settings or Focus may suppress the banner.
The visible review panel remains available. Processing stops before that
frame can seed the next frame.

1. Choose **Inspect & correct in 3D editor**. This opens an independent draft
   with the existing geometry tools and lineage tree. The original algorithm
   result and the user's GT are preserved.
2. Correct the requested frame and its incoming lineage. Earlier accepted
   geometry and identities remain fixed. Use the normal editor tools to add,
   remove, resize, move or reconnect objects.
3. Choose **Save correction for Monitor**. This saves a new revision; saving
   does not resume the algorithm.
4. Return to Monitor and choose **Confirm correction & resume**. The engine
   validates the request version, geometry, identities and category links.
   Only an accepted revision becomes the next frame's input.

**Pause after frame** asks the worker to finish its current calculation and
stop at the next safe boundary. It does not discard an in-progress frame.
**Open saved session** reconnects to a durable session after restarting Studio.
The independent worker continues if the monitor page or Studio is closed;
keep Studio open to receive its sound and notification alerts. Use the safe
pause control before ejecting the experiment drive.

The final CSV is written to the selected destination. The session retains
algorithm candidates, review evidence, human revisions and delivery hashes.
Errors and incomplete reviews are not reported as successful deliveries.

## Engine and release scope

Studio is a client of the independent CellUniverse engine. It does not contain
a second implementation of tracking. The local installation discovers the
complete pipeline in the configured `CELL_GENESIS_PIPELINE_ROOT` or the
CellUniverse C++ tree selected by the YAML. Its existing bundled G2 single
frame detector remains available separately; selecting it is not equivalent
to running the complete sequence pipeline.

This integration uses the existing non-ML brightness segmentation and mixed
C++/Python tracking and review modules. It does not claim that the legacy
pipeline has been fully migrated to C++. The assisted variant runs the
complete downstream chain per transition, with accepted history available to
scene persistence. Offline refinement operates on that transition, so output
is not promised to equal a single offline batch over the full sequence.

All source snapshots and experiment logs stay on T9. Missing engine resources,
an unavailable drive or a failed computation produce an explicit error.
This local application requires its configured engine and shared Python;
it is not a self-contained distribution for another computer.
