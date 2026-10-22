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
