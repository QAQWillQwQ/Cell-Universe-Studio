"""Offline adapter lifecycle tests; no browser, GPU, network or npm needed.

The small DOM harness exercises ownership and observer behavior, not CSS raster
appearance. The separate rendered-orb assets and native UI tests cover visuals.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "scripts/loader_web_adapter.js"
ASSETS = ROOT / "resources/intracktive"

HARNESS = r'''
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const observers = [];
const frames = [];
let ticks = 0;
function notify(target, type, attributeName, addedNodes=[], removedNodes=[]) {
  for (const observer of observers) {
    if (!observer.running || !observer.root.contains(target)) continue;
    if (type === "attributes" && !observer.options.attributeFilter.includes(attributeName)) continue;
    observer.pending.push({target, type, attributeName, addedNodes, removedNodes});
  }
}
class Element {
  constructor(tag) {
    this.tagName = tag.toLowerCase(); this.parentElement = null; this.children = [];
    this.attributes = new Map(); this._className = ""; this.events = new Map();
    const node = this;
    this.classList = {
      contains(value) { return node._className.split(/\s+/).includes(value); },
      add(value) { if (!this.contains(value)) node.className = (node._className + " " + value).trim(); },
      remove(value) { node.className = node._className.split(/\s+/).filter(part => part !== value).join(" "); }
    };
    this.style = new Proxy({}, {
      get(target, name) { return target[name] || ""; },
      set(target, name, value) { if (target[name] !== value) { target[name] = value; notify(node,"attributes","style"); } return true; }
    });
    this.dataset = new Proxy({}, {
      get(target, name) { return node.getAttribute("data-" + String(name).replace(/[A-Z]/g, char => "-" + char.toLowerCase())) ?? undefined; },
      set(target, name, value) { node.setAttribute("data-" + String(name).replace(/[A-Z]/g, char => "-" + char.toLowerCase()), value); return true; }
    });
  }
  get className() { return this._className; }
  set className(value) { if (this._className !== value) { this._className = value; notify(this,"attributes","class"); } }
  get hidden() { return this.attributes.has("hidden"); }
  set hidden(value) { if (value) this.setAttribute("hidden",""); else this.removeAttribute("hidden"); }
  get isConnected() { return this === document.documentElement || Boolean(this.parentElement && this.parentElement.isConnected); }
  setAttribute(name,value) {
    if (name === "class") { this.className=String(value); return; }
    value=String(value);
    if (this.attributes.get(name) !== value) { this.attributes.set(name,value); notify(this,"attributes",name); }
  }
  getAttribute(name) { return name === "class" ? this.className || null : this.attributes.get(name) ?? null; }
  removeAttribute(name) { if (name === "class") this.className=""; else if (this.attributes.delete(name)) notify(this,"attributes",name); }
  appendChild(child) {
    child.remove(); child.parentElement=this; this.children.push(child);
    notify(this,"childList",null,[child]); return child;
  }
  insertAdjacentElement(position,child) {
    if (!this.parentElement) return null;
    const parent=this.parentElement; child.remove();
    const index=parent.children.indexOf(this)+(position === "afterend" ? 1 : 0);
    child.parentElement=parent; parent.children.splice(index,0,child); notify(parent,"childList",null,[child]);
    return child;
  }
  remove() {
    const parent=this.parentElement;
    if (parent) { parent.children.splice(parent.children.indexOf(this),1); this.parentElement=null; notify(parent,"childList",null,[],[this]); }
  }
  contains(node) { return node === this || this.children.some(child => child.contains(node)); }
  matches(selector) {
    return selector.split(",").some(value => {
      value=value.trim();
      if (value.startsWith(".")) return this.classList.contains(value.slice(1));
      const parsed=value.match(/^([\w-]+)?(?:\[([^=\]]+)(?:="([^"]*)")?\])?$/);
      return Boolean(parsed && (!parsed[1] || this.tagName === parsed[1]) &&
        (!parsed[2] || (this.getAttribute(parsed[2]) !== null && (parsed[3] === undefined || this.getAttribute(parsed[2]) === parsed[3]))));
    });
  }
  querySelectorAll(selector) {
    const result=[];
    for (const child of this.children) { if (child.matches(selector)) result.push(child); result.push(...child.querySelectorAll(selector)); }
    return result;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  closest(selector) { for (let node=this;node;node=node.parentElement) if (node.matches(selector)) return node; return null; }
  set innerHTML(value) {
    this.html=value;
    const svg=new Element("svg"), mask=new Element("mask"), box=new Element("div");
    const id=value.match(/id="([^"]+)"/);
    if (id) mask.setAttribute("id",id[1]);
    svg.appendChild(mask); box.className="studio-orb-box"; this.appendChild(svg); this.appendChild(box);
  }
  addEventListener(name,callback) { if (!this.events.has(name)) this.events.set(name,[]); this.events.get(name).push(callback); }
  dispatch(name) { for (const callback of this.events.get(name) || []) callback(); }
}
global.document = {
  hidden:false, events:new Map(),
  createElement(tag) { return new Element(tag); },
  querySelectorAll(selector) { return this.documentElement.querySelectorAll(selector); },
  addEventListener:Element.prototype.addEventListener,
  dispatch:Element.prototype.dispatch
};
document.documentElement=new Element("html"); document.head=new Element("head"); document.body=new Element("body");
document.documentElement.appendChild(document.head); document.documentElement.appendChild(document.body);
global.window={events:new Map(),addEventListener:Element.prototype.addEventListener,dispatch:Element.prototype.dispatch};
window.__studioOrbStyle=".studio-orb-web-host { display:flex; }";
window.__studioOrbTemplate='<svg><mask id="STUDIO_CLIP_ID"></mask></svg><div class="studio-orb-box"></div>';
global.getComputedStyle = node => ({
  display:node.style.display || (node.getAttribute("data-studio-orb-glyph") === "true" ? "none" : "block"),
  visibility:node.style.visibility || "visible", opacity:node.style.opacity || "1"
});
global.requestAnimationFrame = callback => frames.push(callback);
global.MutationObserver = class {
  constructor(callback) { this.callback=callback; this.pending=[]; this.running=false; observers.push(this); }
  observe(root,options) { this.root=root; this.options=options; this.running=true; }
  disconnect() { this.running=false; this.pending=[]; }
};
function flush(limit=30) {
  let count=0;
  while (frames.length || observers.some(observer => observer.pending.length)) {
    if (++count > limit) throw new Error("Adapter caused a mutation or animation-frame loop");
    for (const observer of observers) { const changes=observer.pending.splice(0); if (changes.length && observer.running) observer.callback(changes); }
    const current=frames.splice(0); for (const callback of current) { ticks++; callback(); }
  }
  return count;
}
function append(tag,parent=document.body,attributes={}) {
  const node=document.createElement(tag); for (const [key,value] of Object.entries(attributes)) node.setAttribute(key,value);
  parent.appendChild(node); return node;
}
function hosts() { return document.querySelectorAll(".studio-orb-web-host"); }
function load() { vm.runInThisContext(fs.readFileSync(process.argv[1],"utf8")); flush(); }
'''


class WebLoaderAssetTests(unittest.TestCase):
    def test_generated_adapter_matches_source_and_is_loaded_once(self):
        generated = (ASSETS / "studio-loader.js").read_text(encoding="utf-8")
        self.assertTrue(generated.endswith(ADAPTER.read_text(encoding="utf-8")))
        self.assertIn("studioOrbRoundness", generated)
        self.assertIn("STUDIO_CLIP_ID", generated)
        self.assertEqual((ASSETS / "index.html").read_text().count('src="/studio-loader.js"'), 1)

    def test_every_packaged_web_asset_still_matches_its_manifest(self):
        manifest = json.loads((ASSETS / "ASSET_MANIFEST.json").read_text(encoding="utf-8"))
        for relative, record in manifest["files"].items():
            data = (ASSETS / relative).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), record["sha256"], relative)
            self.assertEqual(len(data), record["size"], relative)

    def test_generator_is_repeatable_without_changing_upstream_assets(self):
        spec = importlib.util.spec_from_file_location("sync_loader_assets", ROOT / "scripts/sync_loader_web_assets.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for relative in ("scripts/loader_web_adapter.js", "src/celluniverse_napari_app/resources/loader/orb.html",
                             "resources/intracktive/index.html", "resources/intracktive/ASSET_MANIFEST.json"):
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, target)
            with patch.object(module, "ROOT", root):
                module.build()
                target = root / "resources/intracktive"
                first = ((target / "studio-loader.js").read_bytes(), (target / "ASSET_MANIFEST.json").read_bytes())
                module.build()
                self.assertEqual(first, ((target / "studio-loader.js").read_bytes(), (target / "ASSET_MANIFEST.json").read_bytes()))
                original = json.loads((ASSETS / "ASSET_MANIFEST.json").read_bytes())
                rebuilt = json.loads((target / "ASSET_MANIFEST.json").read_bytes())
                for relative, record in original["files"].items():
                    if relative not in ("index.html", "studio-loader.js"):
                        self.assertEqual(record, rebuilt["files"][relative])


@unittest.skipUnless(shutil.which("node"), "Node is needed for offline JavaScript lifecycle tests")
class WebLoaderDomTests(unittest.TestCase):
    def run_dom(self, scenario):
        result = subprocess.run([shutil.which("node"), "-e", HARNESS + "\n" + scenario, str(ADAPTER)],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_circular_host_is_owned_by_source_and_removed_with_it(self):
        self.run_dom(r'''
const parent=append("div");
const source=append("span",parent,{class:"MuiCircularProgress-root"}); const glyph=append("svg",source);
load(); assert.equal(hosts().length,1); const host=hosts()[0];
assert.equal(host.parentElement,source); assert.equal(source.style.display,"");
assert.equal(glyph.getAttribute("data-studio-orb-glyph"),"true");
source.remove(); flush(); assert.equal(hosts().length,0); assert.equal(parent.isConnected,true);
''')

    def test_linear_progress_values_and_cancel_survive_and_sibling_host_is_cleaned(self):
        self.run_dom(r'''
const parent=append("div"); const source=append("div",parent,{class:"MuiLinearProgress-root","aria-valuenow":"37","aria-valuemin":"0","aria-valuemax":"100"});
const fill=append("span",source,{class:"MuiLinearProgress-bar"}); fill.style.transform="translateX(-63%)";
const cancel=append("button",parent); let cancelled=0; cancel.addEventListener("click",()=>cancelled++);
load(); assert.equal(hosts().length,1); assert.equal(hosts()[0].parentElement,parent);
assert.equal(source.getAttribute("aria-valuenow"),"37"); assert.equal(fill.style.transform,"translateX(-63%)");
assert.equal(source.style.display,""); cancel.dispatch("click"); assert.equal(cancelled,1);
source.remove(); flush(); assert.equal(hosts().length,0); assert.equal(cancel.isConnected,true);
parent.appendChild(source); flush(); assert.equal(hosts().length,1);
''')

    def test_sds_nested_circular_gets_one_orb_and_does_not_hide_cancel(self):
        self.run_dom(r'''
const source=append("div",document.body,{"aria-label":"Loading"});
const shared=append("div",source); const circle=append("span",shared,{class:"MuiCircularProgress-root"}); const glyph=append("svg",circle);
const cancel=append("button",shared); const icon=append("svg",cancel);
load(); assert.equal(hosts().length,1); assert.equal(hosts()[0].parentElement,source);
assert.equal(source.classList.contains("studio-upgraded-loading"),false);
assert.equal(shared.getAttribute("data-studio-orb-glyph"),null);
assert.equal(glyph.getAttribute("data-studio-orb-glyph"),"true");
assert.equal(cancel.getAttribute("data-studio-orb-glyph"),null); assert.equal(icon.getAttribute("data-studio-orb-glyph"),null);
''')

    def test_own_and_ancestor_hidden_states_pause_and_resume_host(self):
        self.run_dom(r'''
const parent=append("div"); const source=append("div",parent,{class:"MuiLinearProgress-root"});
load(); const host=hosts()[0]; assert.equal(host.dataset.active,"true");
for (const change of [()=>parent.style.display="none",()=>parent.hidden=true,()=>source.style.display="none",()=>parent.style.visibility="hidden",()=>parent.style.opacity="0"]) {
  change(); flush(); assert.equal(host.dataset.active,"false"); assert.equal(host.style.display,"none");
  parent.style.display=""; parent.hidden=false; source.style.display=""; parent.style.visibility=""; parent.style.opacity="";
  flush(); assert.equal(host.dataset.active,"true"); assert.equal(host.style.display,"");
}
document.hidden=true; document.dispatch("visibilitychange"); assert.equal(host.dataset.active,"false");
document.hidden=false; document.dispatch("visibilitychange"); flush(); assert.equal(host.dataset.active,"true");
''')

    def test_bfcache_hide_pauses_and_restore_cleans_disconnected_source(self):
        self.run_dom(r'''
const source=append("div",document.body,{class:"MuiLinearProgress-root"}); load();
const host=hosts()[0]; window.dispatch("pagehide"); assert.equal(host.dataset.active,"false");
assert.equal(observers[0].running,false); source.remove(); flush();
window.dispatch("pageshow"); flush(); assert.equal(hosts().length,0); assert.equal(observers[0].running,true);
''')

    def test_repeated_mutations_and_duplicate_script_do_not_duplicate_hosts_or_loop(self):
        self.run_dom(r'''
const source=append("div",document.body,{class:"MuiLinearProgress-root","aria-valuenow":"0"}); load();
for(let value=1;value<20;value++) { source.setAttribute("aria-valuenow",String(value)); assert.ok(flush()<5); assert.equal(hosts().length,1); }
const count=ticks; load(); assert.equal(ticks,count); assert.equal(document.head.children.length,1);
assert.equal(source.getAttribute("aria-valuenow"),"19");
''')

    def test_react_replacement_and_semantic_reuse_release_old_glyphs_and_hosts(self):
        self.run_dom(r'''
const source=append("span",document.body,{class:"MuiCircularProgress-root"}); const old=append("svg",source);
load(); const host=hosts()[0]; old.remove(); const replacement=append("svg",source); flush();
assert.equal(hosts().length,1); assert.equal(hosts()[0],host);
assert.equal(old.getAttribute("data-studio-orb-glyph"),null); assert.equal(replacement.getAttribute("data-studio-orb-glyph"),"true");
source.classList.remove("MuiCircularProgress-root"); flush(); assert.equal(hosts().length,0);
assert.equal(replacement.getAttribute("data-studio-orb-glyph"),null);
''')

    def test_existing_circular_upgrade_is_removed_when_sds_parent_takes_ownership(self):
        self.run_dom(r'''
const source=append("span",document.body,{class:"MuiCircularProgress-root"}); append("svg",source); load();
const old=hosts()[0]; const sds=append("div",document.body,{"aria-label":"Loading"}); sds.appendChild(source); flush();
assert.equal(hosts().length,1); assert.notEqual(hosts()[0],old); assert.equal(hosts()[0].parentElement,sds); assert.equal(old.isConnected,false);
''')


if __name__ == "__main__":
    unittest.main()
