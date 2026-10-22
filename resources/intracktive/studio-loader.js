/* Original orb CSS: Uiverse.io by andrew-manzyk; local Studio adapter. */
window.__studioOrbTemplate="<div class=\"studio-orb-animation\"><svg width=\"100\" height=\"100\" viewBox=\"0 0 100 100\"><defs><mask class=\"studio-orb-mask\" id=\"STUDIO_CLIP_ID\">\n<polygon points=\"0,0 100,0 100,100 0,100\" fill=\"black\"></polygon>\n<polygon points=\"25,25 75,25 50,75\" fill=\"white\"></polygon>\n<polygon points=\"50,25 75,75 25,75\" fill=\"white\"></polygon>\n<polygon points=\"35,35 65,35 50,65\" fill=\"white\"></polygon>\n<polygon points=\"35,35 65,35 50,65\" fill=\"white\"></polygon>\n<polygon points=\"35,35 65,35 50,65\" fill=\"white\"></polygon>\n<polygon points=\"35,35 65,35 50,65\" fill=\"white\"></polygon>\n</mask></defs></svg><div class=\"studio-orb-box\"></div></div>";
window.__studioOrbStyle=".studio-orb-animation {\n  --color-one: #ffbf48;\n  --color-two: #be4a1d;\n  --color-three: #ffbf4780;\n  --color-four: #bf4a1d80;\n  --color-five: #ffbf4740;\n  --time-animation: 2s;\n  --size: 1;\n  position: relative;\n  border-radius: 50%;\n  transform: scale(var(--size));\n  box-shadow: 0 0 25px 0 var(--color-three), 0 20px 50px 0 var(--color-four);\n  animation: studioOrbColorize calc(var(--time-animation) * 3) ease-in-out infinite;\n}\n.studio-orb-animation::before {\n  content: \"\";\n  position: absolute;\n  top: 0; left: 0;\n  width: 100px; height: 100px;\n  border-radius: 50%;\n  border-top: solid 1px var(--color-one);\n  border-bottom: solid 1px var(--color-two);\n  background: linear-gradient(180deg, var(--color-five), var(--color-four));\n  box-shadow: inset 0 10px 10px 0 var(--color-three), inset 0 -10px 10px 0 var(--color-four);\n}\n.studio-orb-animation .studio-orb-box {\n  width: 100px; height: 100px;\n  background: linear-gradient(180deg, var(--color-one) 30%, var(--color-two) 70%);\n  mask: url(.studio-orb-mask);\n  -webkit-mask: url(.studio-orb-mask);\n}\n.studio-orb-animation svg { position: absolute; }\n.studio-orb-animation svg .studio-orb-mask {\n  filter: contrast(15);\n  animation: studioOrbRoundness calc(var(--time-animation) / 2) linear infinite;\n}\n.studio-orb-animation svg .studio-orb-mask polygon { filter: blur(7px); }\n.studio-orb-animation svg .studio-orb-mask polygon:nth-child(1) { transform-origin: 75% 25%; transform: rotate(90deg); }\n.studio-orb-animation svg .studio-orb-mask polygon:nth-child(2) { transform-origin: 50% 50%; animation: studioOrbRotation var(--time-animation) linear infinite reverse; }\n.studio-orb-animation svg .studio-orb-mask polygon:nth-child(3) { transform-origin: 50% 60%; animation: studioOrbRotation var(--time-animation) linear infinite; animation-delay: calc(var(--time-animation) / -3); }\n.studio-orb-animation svg .studio-orb-mask polygon:nth-child(4) { transform-origin: 40% 40%; animation: studioOrbRotation var(--time-animation) linear infinite reverse; }\n.studio-orb-animation svg .studio-orb-mask polygon:nth-child(5) { transform-origin: 40% 40%; animation: studioOrbRotation var(--time-animation) linear infinite reverse; animation-delay: calc(var(--time-animation) / -2); }\n.studio-orb-animation svg .studio-orb-mask polygon:nth-child(6) { transform-origin: 60% 40%; animation: studioOrbRotation var(--time-animation) linear infinite; }\n.studio-orb-animation svg .studio-orb-mask polygon:nth-child(7) { transform-origin: 60% 40%; animation: studioOrbRotation var(--time-animation) linear infinite; animation-delay: calc(var(--time-animation) / -1.5); }\n@keyframes studioOrbRotation { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }\n@keyframes studioOrbRoundness {\n  0% { filter: contrast(15); }\n  20% { filter: contrast(3); }\n  40% { filter: contrast(3); }\n  60% { filter: contrast(15); }\n  100% { filter: contrast(15); }\n}\n@keyframes studioOrbColorize {\n  0% { filter: hue-rotate(0deg); }\n  20% { filter: hue-rotate(-30deg); }\n  40% { filter: hue-rotate(-60deg); }\n  60% { filter: hue-rotate(-90deg); }\n  80% { filter: hue-rotate(-45deg); }\n  100% { filter: hue-rotate(0deg); }\n}\n\n.studio-orb-web-host { display:flex;flex-direction:column;align-items:center;justify-content:center;width:190px;min-height:190px;pointer-events:none;opacity:1; }\n.studio-orb-web-host.compact { width:76px;min-height:76px;height:76px;flex-shrink:0; }\n.studio-orb-web-host.compact .studio-orb-animation { transform:scale(.45);margin:-22px; }\n.studio-orb-web-track { position:relative;width:145px;height:4px;margin-top:38px;border-radius:4px;overflow:visible;background:rgba(150,130,150,.2);animation:studioOrbColorize 6s ease-in-out infinite; }\n.compact .studio-orb-web-track { width:62px;margin-top:10px;height:3px; }\n.studio-orb-web-fill { position:absolute;height:100%;width:28%;border-radius:4px;background:linear-gradient(90deg,#ffbf48,#be4a1d);box-shadow:0 0 9px #ffbf4780,0 4px 12px #bf4a1d80;animation:studioOrbTravel 2s ease-in-out infinite alternate; }\n@keyframes studioOrbTravel { from { left:0; } to { left:72%; } }\n.studio-orb-web-host[data-active=\"false\"] * { animation-play-state:paused !important; }\n.studio-upgraded-loading > :not(.studio-orb-web-host) { display:none !important; }\n.studio-linear-progress { height:4px !important;border-radius:5px;overflow:visible !important;background:rgba(150,130,150,.2) !important;animation:studioOrbColorize 6s ease-in-out infinite; }\n.studio-linear-progress .MuiLinearProgress-bar { border-radius:5px;background:linear-gradient(90deg,#ffbf48,#be4a1d) !important;box-shadow:0 0 9px #ffbf4780,0 4px 12px #bf4a1d80; }\n";
/* Presentation only: real progress, data readiness and cancellation stay upstream. */
(() => {
  "use strict";
  if (window.__studioOrbAdapterInstalled) return;
  window.__studioOrbAdapterInstalled = true;
  const style = document.createElement("style");
  style.textContent = window.__studioOrbStyle + `
    [data-studio-orb-glyph="true"] { display:none !important;animation-play-state:paused !important; }
    .studio-orb-circular { width:76px !important;height:76px !important;overflow:visible !important;animation:none !important; }
    .studio-linear-progress[data-studio-active="false"],
    .studio-linear-progress[data-studio-active="false"] .MuiLinearProgress-bar { animation-play-state:paused !important; }
  `;
  document.head.appendChild(style);
  let serial = 0;
  let running = true;
  let queued = false;
  // Sibling hosts must be removed when React detaches their source. Release
  // disconnected records on the next DOM update rather than retaining them.
  const hosts = new Map();
  const interactive = 'button,input,select,textarea,a[href],[role="button"]';
  function orb(compact, bar) {
    const host = document.createElement("div");
    host.className = "studio-orb-web-host" + (compact ? " compact" : "");
    host.setAttribute("role", "status");
    host.setAttribute("aria-label", "Loading");
    const id = "studioOrbClip" + (++serial);
    host.innerHTML = window.__studioOrbTemplate.replaceAll("STUDIO_CLIP_ID", id);
    host.querySelector(".studio-orb-box").style.cssText = `mask:url(#${id});-webkit-mask:url(#${id});`;
    if (bar) {
      const track = document.createElement("div");
      track.className = "studio-orb-web-track";
      const fill = document.createElement("div");
      fill.className = "studio-orb-web-fill";
      track.appendChild(fill);
      host.appendChild(track);
    }
    return host;
  }
  function visible(source) {
    if (document.hidden || !source.isConnected) return false;
    for (let node = source; node; node = node.parentElement) {
      const computed = getComputedStyle(node);
      if (node.hidden || computed.display === "none" || computed.visibility === "hidden"
          || computed.visibility === "collapse" || Number(computed.opacity) === 0) return false;
    }
    return true;
  }
  function active(record) {
    const show = running && visible(record.source);
    const value = show ? "true" : "false";
    const display = show ? "" : "none";
    if (record.host.dataset.active !== value) record.host.dataset.active = value;
    if (record.host.style.display !== display) record.host.style.display = display;
    if (record.kind === "linear" && record.source.dataset.studioActive !== value)
      record.source.dataset.studioActive = value;
  }
  function restoreGlyph(glyph, previous) {
    if (previous === null) glyph.removeAttribute("data-studio-orb-glyph");
    else glyph.setAttribute("data-studio-orb-glyph", previous);
  }
  function dispose(record) {
    record.host.remove();
    record.glyphs.forEach((previous, glyph) => restoreGlyph(glyph, previous));
    if (record.addedClass) record.source.classList.remove(record.addedClass);
    if (record.kind === "linear") record.source.removeAttribute("data-studio-active");
    hosts.delete(record.source);
  }
  function hideGlyphs(record) {
    record.glyphs.forEach((previous, glyph) => {
      if (!record.source.contains(glyph)) {
        restoreGlyph(glyph, previous);
        record.glyphs.delete(glyph);
      }
    });
    const candidates = new Set();
    for (const child of record.source.children) {
      if (child === record.host || child.matches(interactive) || child.querySelector(interactive)) continue;
      if (child.matches(".MuiLinearProgress-root") || child.querySelector(".MuiLinearProgress-root")) continue;
      if (child.matches("svg,.MuiCircularProgress-root") || child.querySelector("svg")) candidates.add(child);
    }
    // Cancel may share a wrapper with the original glyph. Hide only its SVG,
    // not the common wrapper, measured bar, caption or interactive control.
    record.source.querySelectorAll("svg").forEach(glyph => {
      if (!glyph.closest(interactive) && !record.host.contains(glyph)) candidates.add(glyph);
    });
    candidates.forEach(glyph => {
      if (!record.glyphs.has(glyph)) record.glyphs.set(glyph, glyph.getAttribute("data-studio-orb-glyph"));
      if (glyph.getAttribute("data-studio-orb-glyph") !== "true") glyph.setAttribute("data-studio-orb-glyph", "true");
    });
  }
  function loadingOwner(node) {
    for (let parent = node.parentElement; parent; parent = parent.parentElement) {
      const owner = hosts.get(parent);
      if (owner && owner.kind === "sds") return owner;
    }
    return null;
  }
  function ensure(source, kind) {
    let record = hosts.get(source);
    if (record) return record;
    const host = orb(kind !== "sds", kind !== "linear");
    const className = kind === "linear" ? "studio-linear-progress" :
      kind === "circular" ? "studio-orb-circular" : "studio-orb-source-loading";
    const addedClass = source.classList.contains(className) ? "" : className;
    if (addedClass) source.classList.add(addedClass);
    if (kind === "linear") source.insertAdjacentElement("beforebegin", host);
    else source.appendChild(host);
    record = {source, host, kind, addedClass, glyphs: new Map()};
    hosts.set(source, record);
    return record;
  }
  function upgrade() {
    hosts.forEach(record => {
      const selector = record.kind === "sds" ? '[aria-label="Loading"]' :
        record.kind === "circular" ? ".MuiCircularProgress-root" : ".MuiLinearProgress-root";
      if (!record.source.isConnected || !record.host.isConnected || !record.source.matches(selector)) dispose(record);
    });
    document.querySelectorAll('[aria-label="Loading"]').forEach(node => {
      if (node.classList.contains("studio-orb-web-host") || node.closest(".studio-orb-web-host")) return;
      if (node.matches(".MuiCircularProgress-root,.MuiLinearProgress-root")) return;
      if (!loadingOwner(node)) hideGlyphs(ensure(node, "sds"));
    });
    document.querySelectorAll(".MuiCircularProgress-root").forEach(node => {
      if (node.closest(".studio-orb-web-host")) return;
      const owner = loadingOwner(node);
      if (owner) {
        const previous = hosts.get(node);
        if (previous) dispose(previous);
        hideGlyphs(owner);
      } else hideGlyphs(ensure(node, "circular"));
    });
    document.querySelectorAll(".MuiLinearProgress-root").forEach(node => {
      if (!node.closest(".studio-orb-web-host")) ensure(node, "linear");
    });
    hosts.forEach(active);
  }
  function schedule(mutations) {
    if (!running || queued) return;
    if (mutations && mutations.length && mutations.every(change =>
      change.target.closest && change.target.closest(".studio-orb-web-host"))) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; if (running) upgrade(); });
  }
  const observer = new MutationObserver(schedule);
  function observe() {
    running = true;
    observer.observe(document.documentElement, {subtree:true,childList:true,attributes:true,
      attributeFilter:["style","class","hidden","aria-label","aria-valuenow"]});
    schedule();
  }
  document.addEventListener("visibilitychange", () => { hosts.forEach(active); schedule(); });
  window.addEventListener("pagehide", () => {
    running = false;
    observer.disconnect();
    hosts.forEach(active);
  });
  window.addEventListener("pageshow", observe);
  window.addEventListener("resize", schedule);
  observe();
})();
