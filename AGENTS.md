# Studio collaboration preferences

- Give frequent, concise progress updates in plain Chinese. Report each meaningful small advance, test result, newly found issue, or plan change while continuing the main task. Keep the user informed during long builds; do not invent progress if nothing changed.
- Explain technical terms with concrete examples and do not imply the user configured something when it is an internal build detail.

## One installed Mac app, fixed location

- The sole installed and distributable latest Mac app must always be the full self contained bundle at `/Users/wangyiding/CellUniverse/Cell_Genesis_Studio/Dist/Cell Genesis Studio.app`. The user's Dock shortcut must keep targeting this path. Do not leave a launcher needing developer Python there, and do not use a symlink requiring the external drive.
- Build candidates outside `Dist` to protect the installed app. Once source identity, signature, resources and runtime checks pass, replace this fixed app path; then remove the candidate copy and old runnable Studio bundles. Do not keep dated app versions or loose app backup folders.
- Before replacement, automatically check whether Studio is still running. If it is running, send a message asking the user to save edits and close every Studio window manually, then wait for confirmation and verify that its processes have exited. Never close an editor yourself, force quit it, or replace its active bundle. Keep rollback material only until replacement checks finish; preserve any unique historical source in a non runnable archive before deleting an old app.
- Never delete user TIFF, GT, recovery drafts, original model files outside obsolete app bundles, or source repositories when cleaning build copies. Python inside the retained app is required runtime data, not backup clutter.
- Do not commit or push changes. The user handles Git pushes; provide only the short English title and description requested by the parent project instructions.
