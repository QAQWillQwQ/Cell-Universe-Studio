# Shared controls and appearance

This package contains reusable Qt presentation. It must not own a cell dataset,
lineage graph, edit history or CSV transaction. Pages connect widget signals to
their own operations. Import the specific module; `ui/__init__.py` stays light.

## Find the visible control

| What you see | File and starting symbols |
| --- | --- |
| Contrast, gamma, shell opacity, center size, color swatches | [`value_controls.py`](value_controls.py): `DatasetContrastRangeSlider`, `DatasetGammaSlider`, `MeasuredIntegerSlider`, `DisplayColorSwatchButton` |
| Numeric inputs that scroll the panel without changing a value | [`value_controls.py`](value_controls.py): `WheelSafeSpinBox`, `WheelSafeDoubleSpinBox`, `WheelSafeSlider`, `WheelSafeComboBox` |
| Frame slider, previous/next, play/pause or Z slice slider | [`sequence_controls.py`](sequence_controls.py): `SequenceTimelineSlider`, `SequenceStepButton`, `SequencePlayButton`, `SliceTimelineSlider` |
| System glass rail and numbered timeline handle | [`native_timeline.py`](native_timeline.py): `NativeTimelineMaterial`; shared by sequence, slice, synchronized review, monitor and replay timelines |
| Previous annotations at the bottom right of the canvas | [`annotation_available.py`](annotation_available.py): `PreviousAnnotationButton`; clear system glass and an upward inventory menu |
| Viewer corner actions, expandable sections or adjustable panel | [`viewer_controls.py`](viewer_controls.py): `ViewerHostFrame`, `CollapsibleSection`, `PanelHeightResizeHandle` and named `*ToolButton` classes |
| Fancy or minimal presentation | [`visual_style.py`](visual_style.py): shared style state; controls query `fancy_effects_enabled` |
| Dark, light or system appearance | [`theme.py`](theme.py): application palette and dialog styling |
| Save buttons with colored glow | [`glow_save_button.py`](glow_save_button.py) |
| Rounded action buttons, split actions and switches | [`sculpted_buttons.py`](sculpted_buttons.py), [`auto_detect_controls.py`](auto_detect_controls.py), [`holographic_toggle.py`](holographic_toggle.py) |
| Orb loader and thin progress bar | [`loading_indicators.py`](loading_indicators.py), [`loader_assets.py`](loader_assets.py) |
| Native macOS glass and its portable drawing path | [`native_glass.py`](native_glass.py), [`liquid_glass.py`](liquid_glass.py); native bridge source is in repository `native/` |

## Ownership rules

`sequence_controls.py` receives frame numbers from its caller. A slider index is
not a biological frame number: index 0 can refer to a TIFF named frame 1 or
frame 20. Frame selection, loading and matching GT remain editor operations.

Timeline rails and numbered handles use `NativeTimelineMaterial`: public
`NSGlassEffectView` regions on the existing Cocoa window in macOS 26 Fancy
mode. Do not create native Qt child windows around a Napari canvas, capture
backdrops, or reintroduce painted glass for these controls. Minimal mode and
systems without the native material use a plain flat control. Compact playback
buttons also use native regions with SF Symbols. Scientific value sliders keep
their separate presentation. The annotation plate uses a clear native region
with a cyan green hover glow, and its inventory reuses the existing native
popup menu material.

`FrameNumberInput` accepts exact TIFF frame numbers, including sparse sequences.
Return pauses playback and requests the matching slider index; missing frame
numbers never silently select a nearby frame. The synchronized range entry
uses the requested frame as its start, clamped to the final complete range.
The annotation plate floats in the viewer's bottom right above the timeline,
so adding inventory files does not reduce the timeline's width.

`value_controls.py` emits changed values and default-setting requests. It does
not decide which dataset is edited or persist settings. Editor settings code
keeps that responsibility.

`viewer_controls.py` emits actions such as opening another view. It does not
create Napari viewers or modify ellipsoids. Replay, Algorithm Monitor and the
editor reuse these controls rather than copying their appearance.

The extracted controls retain their existing editor import names for callers
and tests. New code should import from `ui.value_controls`,
`ui.sequence_controls` or `ui.viewer_controls` directly. These modules can load
without importing `editor.initial_state_tool` or Napari.

Keep functional behavior available in both Fancy and Minimal, Dark and Light,
macOS and Windows. Native glass is optional presentation; a widget's action or
value must not depend on that platform feature being available.

Fancy mode uses public `NSGlassEffectView` on macOS 26 for navigation, page
surfaces, the full control sidebar and transient dialogs, menus, combo lists
and tooltips. Qt keeps the original controls and event handling above that
material. Theme matched translucent paint reveals the verified native surface;
dialogs retain an opaque readable fallback when the bridge is unavailable.
The sidebar shares one native backing plane, so expanding and scrolling its
sections never creates a separate native window for each field. Native
attachments follow host visibility, clipping, reparenting and destruction.

Scientific OpenGL canvas overlays stay in Qt's composition tree: adding Cocoa
siblings there previously interrupted image redraws. The annotation plate uses
the shared region plane on the existing top-level window, leaving the canvas
hierarchy untouched. Other canvas controls retain their existing translucent
styling and glass lenses and are not reported as native `NSGlassEffectView`.
Offscreen tests verify controls and paint, while the native
smoke program in `native/verification/macos_glass_smoke.m` checks AppKit objects,
clipping and mouse passthrough; neither substitutes for a Cocoa visual check.

Relevant behavioral tests include `test_initializer_visual_style.py`,
`test_display_value_defaults.py`, `test_sequence_identity.py` and
`test_initializer_layout_controls.py`. `test_editor_widget_modules.py` guards
the independent imports and compatibility object identity.

The native `NativeGlassRegion` overlay is used by page navigation and its own
tooltips, timelines, compact playback controls and the annotation plate. Other
controls retain their original renderers and interaction effects. Navigation
work must not replace shared paint helpers, migrate editing
controls, or change startup and save presentation. The restoration baseline for
these controls is pushed commit `cca3917`; validation receipts retain exact
restored file hashes without freezing future explicitly requested UI changes.

`CellViewTools` adds independent number and history actions to every 3D entry
point. `#` toggles compact display numbers, off by default. Only the cell number
is drawn, in its cell color; mother identity stays in label metadata.
Scientific IDs, stored CSVs and family colors stay unchanged. Numbers are
allocated across the loaded workspace and retained as observations arrive;
reopening a different partial dataset can give different display numbers.

The history action and Ctrl/Command+Option+P cycle off, trajectories, earlier
dashed ellipsoids, then off. A selected tracked cell includes its ancestors;
without a selection the view shows all available history up to its own frame.
Only recorded identities and parent links create trajectories. Independent
unlinked detections still have historical ellipsoids, but never invented paths.
Missing frames are not synthesized. History visuals hide in 2D and cannot edit
or select scientific layers. Synchronized workspaces reuse InitialStateBuilder
controls with one shared cell, save and recovery session and separate cameras
whose orientation/zoom/pan are synchronized.

Trajectory mode follows current cells back through their recorded ancestors. It
marks starts and branching mothers with dashed ellipsoids, and excludes ended
branches with no current descendant. Sync panes use only the shared timeline.
