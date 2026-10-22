"""Keep the already embedded WebGL page on the original CSS animation.

This does not edit the minified upstream React bundle or add a browser to
native views. It builds a small, locally served presentation adapter.
"""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]


def build():
    source = ROOT / "src/celluniverse_napari_app/resources/loader/orb.html"
    target = ROOT / "resources/intracktive"
    html = source.read_text(encoding="utf-8")
    css = re.search(r"<style>(.*?)</style>", html, re.S).group(1)
    css = css[css.index(".loader {"):]
    css = css.replace(".loader", ".studio-orb-animation").replace(".box", ".studio-orb-box")
    css = css.replace("#clipping", ".studio-orb-mask")
    for old, new in (("rotation", "studioOrbRotation"), ("roundness", "studioOrbRoundness"), ("colorize", "studioOrbColorize")):
        css = css.replace(old, new)
    body = re.search(r"<body>(.*?)</body>", html, re.S).group(1).strip()
    body = body.replace('class="loader"', 'class="studio-orb-animation"').replace('class="box"', 'class="studio-orb-box"')
    body = body.replace('id="clipping"', 'class="studio-orb-mask" id="STUDIO_CLIP_ID"')
    css += """
.studio-orb-web-host { display:flex;flex-direction:column;align-items:center;justify-content:center;width:190px;min-height:190px;pointer-events:none;opacity:1; }
.studio-orb-web-host.compact { width:76px;min-height:76px;height:76px;flex-shrink:0; }
.studio-orb-web-host.compact .studio-orb-animation { transform:scale(.45);margin:-22px; }
.studio-orb-web-track { position:relative;width:145px;height:4px;margin-top:38px;border-radius:4px;overflow:visible;background:rgba(150,130,150,.2);animation:studioOrbColorize 6s ease-in-out infinite; }
.compact .studio-orb-web-track { width:62px;margin-top:10px;height:3px; }
.studio-orb-web-fill { position:absolute;height:100%;width:28%;border-radius:4px;background:linear-gradient(90deg,#ffbf48,#be4a1d);box-shadow:0 0 9px #ffbf4780,0 4px 12px #bf4a1d80;animation:studioOrbTravel 2s ease-in-out infinite alternate; }
@keyframes studioOrbTravel { from { left:0; } to { left:72%; } }
.studio-orb-web-host[data-active="false"] * { animation-play-state:paused !important; }
.studio-upgraded-loading > :not(.studio-orb-web-host) { display:none !important; }
.studio-linear-progress { height:4px !important;border-radius:5px;overflow:visible !important;background:rgba(150,130,150,.2) !important;animation:studioOrbColorize 6s ease-in-out infinite; }
.studio-linear-progress .MuiLinearProgress-bar { border-radius:5px;background:linear-gradient(90deg,#ffbf48,#be4a1d) !important;box-shadow:0 0 9px #ffbf4780,0 4px 12px #bf4a1d80; }
"""
    prefix = "/* Original orb CSS: Uiverse.io by andrew-manzyk; local Studio adapter. */\n"
    generated = prefix + "window.__studioOrbTemplate=" + json.dumps(body, ensure_ascii=False) + ";\n"
    generated += "window.__studioOrbStyle=" + json.dumps(css, ensure_ascii=False) + ";\n"
    adapter = (ROOT / "scripts/loader_web_adapter.js").read_text(encoding="utf-8")
    output = target / "studio-loader.js"
    output.write_text(generated + adapter, encoding="utf-8")
    manifest_path = target / "ASSET_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    note = "Local loader adapter uses original Uiverse CSS while keeping real recording progress and cancel controls. Upstream JS unchanged."
    if note not in manifest["changes"]:
        manifest["changes"].append(note)
    for relative in ("index.html", "studio-loader.js"):
        data = (target / relative).read_bytes()
        manifest["files"][relative] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
