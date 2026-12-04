# Run and review an algorithm sequence

Open **Algorithm Monitor > Main algorithm > Run**. Choose the complete pipeline YAML,
TIFF folder, dataset name and frame range. Each run has its own session folder
on the research installation’s experiment drive. A standalone build uses the
configured Studio output location or the run folder you choose. A reviewed CSV is optional: when supplied,
only records through the chosen starting frame are used as initialization.
Later CSV rows are not available to inference.

**Review alerts ON** pauses when the engine reports an ambiguous decision, an
unresolved image review, suspicious volume change or a missing identity.
**Review alerts OFF** is the default for new runs. The monitor skips these
uncertainty checks and continues to the next frame. A link between identities
with incompatible human-confirmed categories still requires review. A worker
failure stops the run and leaves the saved checkpoints available.

The workspace has collapsible tools on the left, a lineage tree and a CSV drop
area side by side, and live progress below. Drop a saved lineage CSV onto
**3D sync** to see the file, loading step and elapsed time in a separate window.
Choose **Open 3D views in full screen** to load the two synchronized editors.
Use **Lineage**, **3D sync** and **Live algorithm** above the workspace
to collapse and restore each panel independently. In **Live run log**, choose
**Full screen** to follow session and frame worker output. Press Esc to
return. The disk logs retain the full transcript. The right workspace scrolls vertically, so the views and timing
details do not have to fit into one screen. The full screen view uses the
existing editor controls and shared data.
Red outlines identify
objects associated with the review. A missing object's last known location is
shown as a red cross, explicitly distinguished from a current detection. The
lineage tree supports its original selection and navigation actions. The
bottom panel shows the actual processing sequence, completed frame count and
timing details. Segmentation is followed by perturbation and residual scoring,
initial assignment, scene review, temporal postprocessing, final volume review
and export. The six image models belong to scene review; residual evaluation
also occurs inside other operations. These nested times must not be added to
their enclosing operation a second time.

Use the timing frame selector to inspect individual completed frames while
the live status continues following the active calculation. Missing old
timing fields are shown as not recorded. A step with no measurable inner
percentage uses an indeterminate progress indicator; completed frame
percentage is not an estimate of remaining time. Timings describe observed
runtime, not a theoretical complexity bound.

**Own time** excludes work measured in nested steps. The percentage column
uses the sum of recorded own times. Selecting a row also shows the named
core call's inclusive time, with its measured scope in the tooltip. A group
may include other operations outside that core call, so the two values are
not directly comparable. Do not add the inclusive value to its children. These are wall times,
including process startup or waiting for a child process where applicable,
not CPU time. A reviewed starting frame is initialization data and is not
counted as a newly computed frame. The first automatically detected frame has
no previous frame, so its across-frame work is not applicable.

Live display reads compact current timing and completed-frame summaries.
It does not reread individual perturbation attempts or their large image
score logs on each update. Older sessions without these measurements retain
their original results; Studio does not invent missing stage times.

When a frame needs review, Studio sounds an alert and requests a macOS
notification, opens a review alert, and selects the problem frame. macOS can
display the notification on the lock screen, subject to Studio notification
permissions, lock screen settings, Focus and system volume. Studio cannot
bypass those settings. The visible review panel remains available. Processing stops before that
frame can seed the next frame.

1. Choose **Edit in 3D**. This loads an independent draft
   into the original synchronized editing tools. The original algorithm
   result and the user's GT are preserved.
2. Correct the requested frame and its incoming lineage. Earlier accepted
   geometry and identities remain fixed. Use the normal editor tools to add,
   remove, resize, move or reconnect objects.
3. Choose **Save correction**. This saves a new revision; saving
   does not resume the algorithm.
4. Choose **Confirm & continue**. The engine
   validates the request version, geometry, identities and category links.
   Only an accepted revision becomes the next frame's input.

If you edit again after saving, save the latest correction before confirming.
Switching runs or views with unsaved edits requires Save, Discard or Cancel;
background updates cannot silently replace the pending correction.

**Pause** asks the worker to finish its current calculation and
stop at the next safe boundary. It does not discard an in-progress frame.
**Open run** reconnects to a saved run after restarting Studio. **Run folder**
contains its results, logs and restart records. **Ready** means no calculation
is currently active. Processing continues when navigating to another page.
During computation, conflicting imports, auto detection, geometry edits and
lineage edits are locked in Monitor, including synchronized view shortcuts.
Camera movement and inspection remain available. Studio blocks window close
and normal application quit until the calculation has paused safely. This
does not prevent an operating system force quit or shutdown. Use the safe
pause control before ejecting the experiment drive.

The final CSV is written to the selected destination. The session retains
algorithm candidates, review evidence, human revisions and delivery hashes.
Errors and incomplete reviews are not reported as successful deliveries.

## Engine and release scope

Studio is a client of the independent CellUniverse engine. It does not contain
a second implementation of tracking. Studio uses its bundled complete pipeline by default. The research
installation can also use an explicitly configured `CELL_GENESIS_PIPELINE_ROOT`
or a YAML from a complete engine tree. Its existing bundled G2 single
frame detector remains available separately; selecting it is not equivalent
to running the complete sequence pipeline.

This integration uses the existing non-ML brightness segmentation and mixed
C++/Python tracking and review modules. It does not claim that the legacy
pipeline has been fully migrated to C++. The assisted variant runs the
complete downstream chain per transition, with accepted history available to
scene persistence. Offline refinement operates on that transition, so output
is not promised to equal a single offline batch over the full sequence.

Each session keeps its source snapshot, checkpoints and logs together.
A failed worker reports the error in Monitor. After dismissing the message,
inspect the log and use the last accepted CSV to initialize a new session
when an engine update is needed. Resuming an existing session uses its frozen code.
This local application requires its configured engine and shared Python;
it is not a self-contained distribution for another computer.
