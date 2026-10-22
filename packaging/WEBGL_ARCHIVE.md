# WebGL Tracks archive

The inTRACKtive integration was an experimental viewer for track point clouds
and lineage paths stored in Zarr. It does not render raw TIFF volumes, produce
GT CSV, or participate in Cell Initializer editing and saving.

Normal navigation, the Home card and the page factory no longer expose it.
`open_page("webgl_tracks")` returns without constructing a widget, even if an
old callback or factory entry still exists. The Python implementation, bundled
frontend, licenses, local file server and loading logic remain in the repository.

The retained panel does not import QtWebEngine or construct QWebEngineView.
Its local static server can still be used explicitly with an external browser
during future development. The legacy embedding branch is retained for research,
not an enabled or verified user feature. Reinstalling a browser dependency does
not reenable it.

Reason: QtWebEngine initializes Chromium and native OpenGL resources in the same
process as napari/VisPy. Successful Python import is not proof that construction
is safe. A subprocess with Studio's shared GL setting and Qt's offscreen backend
reproduced a native exit 139 during the old panel construction; without the
shared GL setting Qt rejects the late import instead. This is evidence of an
unsafe native initialization path, not proof that a historical crash report has
the same exact stack. The available older Studio report shows Qt object cleanup
on exit and cannot establish the latest user's exact crash location.

Unit tests and the finished app GUI diagnostic construct the retained safe panel
and check old navigation without loading Chromium. Existing real data decoding,
GT inventory and loader acceptance remain mandatory. Restoring embedded browsing
requires an isolated process or a separately validated Qt integration, desktop
GPU and clean machine tests on macOS and Windows, and explicit UI reenablement.
