// Each entry is [horizontal rem, vertical rem, degrees, delay in seconds].
// The first eight paths and all six Studio paths follow the reference letters.
// Four more trajectories extend the same alternating directions for Universe.
const mainFlights = [
  [-8, -7, -45, .1], [-4, 8, 30, .4], [0, -9, -15, .2], [4, 7, 60, .6],
  [7, -5, -25, .3], [5, 9, 40, .7], [8, -7, -50, .5], [9, 4, 10, .8],
  [4, -9, -15, .2], [6, 7, 60, .6], [8, -5, -25, .3], [9, 4, 10, .8],
];
const subFlights = [
  [-6, 5, 20, .8], [-4, -4, -30, 1.1], [-1, 6, 45, .9],
  [2, -6, -15, 1.3], [4, 5, 35, 1.0], [6, -5, -40, 1.4],
];
const glyphs = window.floatingGlyphs.letters;
const artBox = document.querySelector('.wordmark');
const NS = 'http://www.w3.org/2000/svg';
const svg = name => document.createElementNS(NS, name);
const extent = glyphs.reduce(([left, top, right, bottom], glyph) => {
  const [x, y, w, h] = glyph.bounds;
  return [Math.min(left, x), Math.min(top, y), Math.max(right, x + w), Math.max(bottom, y + h)];
}, [Infinity, Infinity, -Infinity, -Infinity]);
const [artLeft, artTop] = extent;
const width = extent[2] - artLeft, height = extent[3] - artTop;
artBox.style.setProperty('--wordmark-height', height / width * 100 + '%');

const vectorArt = svg('svg');
vectorArt.setAttribute('width', '0');
vectorArt.setAttribute('height', '0');
vectorArt.style.position = 'absolute';
const definitions = svg('defs');
vectorArt.append(definitions);
document.body.prepend(vectorArt);

const letters = glyphs.map((glyph, index) => {
  const main = index < mainFlights.length;
  const row = artBox.querySelector(main ? '.main-title' : '.sub-title');
  const [dx, dy, angle, delay] = main ? mainFlights[index] : subFlights[index - mainFlights.length];
  const [x, y, w, h] = glyph.bounds;
  const letter = document.createElement('span');
  letter.className = 'letter';
  letter.dataset.char = glyph.char;
  letter.style.left = (x - artLeft) / width * 100 + '%';
  letter.style.top = (y - artTop) / height * 100 + '%';
  letter.style.width = w / width * 100 + '%';
  letter.style.height = h / height * 100 + '%';
  letter.style.setProperty('--x', dx + 'rem');
  letter.style.setProperty('--y', dy + 'rem');
  letter.style.setProperty('--r', angle + 'deg');
  letter.style.setProperty('--d', delay + 's');

  const path = svg('path');
  path.id = 'glyph-' + index;
  path.setAttribute('d', glyph.d);
  path.setAttribute('fill-rule', 'evenodd');
  path.setAttribute('vector-effect', 'non-scaling-stroke');
  definitions.append(path);

  for (const name of ['halo-far', 'halo-mid', 'halo-near', 'sketch-one', 'sketch-two', 'ink']) {
    const layer = svg('svg');
    layer.classList.add(name);
    layer.setAttribute('viewBox', glyph.bounds.join(' '));
    layer.setAttribute('preserveAspectRatio', 'none');
    const use = svg('use');
    use.setAttribute('href', '#' + path.id);
    layer.append(use);
    letter.append(layer);
  }
  row.append(letter);
  return letter;
});

// The atlas was painted with WebKit at the wordmark's maximum CSS width.
// Other sizes keep their original vectors and fixed blur radii.
let requestedAtlas;
function loadGlows() {
  const style = getComputedStyle(artBox);
  const filename = devicePixelRatio > 1 ? 'glows2x.png' : 'glows1x.png';
  const supported = parseFloat(style.width) === 896 && style.getPropertyValue('--glow-atlas-size').trim();
  const next = supported ? filename : null;
  if (next === requestedAtlas) return;
  requestedAtlas = next;
  artBox.classList.remove('glows-ready');
  if (!next) return;
  const image = new Image();
  image.decoding = 'async';
  image.src = next;
  image.decode().then(() => {
    if (requestedAtlas === next) {
      artBox.style.setProperty('--glow-atlas', 'url("' + next + '")');
      artBox.classList.add('glows-ready');
    }
  }).catch(() => { /* Keep all three original SVG glows when loading fails. */ });
}
loadGlows();
if (window.ResizeObserver) new ResizeObserver(loadGlows).observe(artBox);
window.addEventListener('resize', loadGlows);

// The monitor reads the time of the first letter's undelayed ten-second
// animation. Resolve it after styles are applied and again if WebKit replaces it.
const firstStyle = getComputedStyle(letters[0]);
let blink;
let styledAt;
function sceneSeconds(now = document.timeline.currentTime) {
  if (!Number.isFinite(now)) return -1;
  if (!blink || blink.playState === 'idle' || !blink.effect) {
    blink = letters[0].getAnimations().find(a => a.animationName === 'neonFlicker');
  }
  if (blink) {
    const elapsed = blink.currentTime;
    if (blink.playState === 'running' && Number.isFinite(blink.startTime)) {
      // rAF and CSS startTime share the document timeline, including when
      // the compositor owns the animation and its JS currentTime is stale.
      return Math.max(0, now - blink.startTime) / 1000;
    }
    if (Number.isFinite(elapsed)) {
      if (blink.playState !== 'running') return elapsed / 1000;
      styledAt ??= now - elapsed;
      return Math.max(elapsed, now - styledAt) / 1000;
    }
  }
  if (!firstStyle.animationName.split(',').some(name => name.trim() === 'neonFlicker')) {
    styledAt = undefined;
    return -1;
  }
  // Some web views publish CSSAnimation objects later than computed styles.
  // Count from the first styled sample, so late loading cannot shorten entry.
  styledAt ??= now;
  return (now - styledAt) / 1000;
}
window.floatingSceneSeconds = sceneSeconds;

// SwiftUI draws the actual lenses behind this transparent, animated web view.
// Read WebKit's sampled transforms, including the interpolated hover scale.
// This keeps the native lens and the foreground strokes on one clock.
const bridge = window.webkit?.messageHandlers?.floatingGlass;
if (bridge) {
  let sendShapes = true;
  window.refreshGlassShapes = () => { sendShapes = true; };

  const flights = mainFlights.concat(subFlights);
  const styles = letters.map(letter => getComputedStyle(letter));
  const poses = new Array(letters.length * 10);
  const artStyle = getComputedStyle(artBox);
  function sample(timestamp) {
    requestAnimationFrame(sample);
    const time = sceneSeconds(timestamp);
    if (time < 0) return;
    const layoutWidth = parseFloat(artStyle.width);
    if (!(layoutWidth > 0)) return;
    const artScale = layoutWidth / width;
    const stageScale = artBox.getBoundingClientRect().width / layoutWidth;
    const opacity = Number(styles[0].opacity);
    for (let i = 0; i < letters.length; i++) {
      // CSS animates blur, travel, rotation and scale with the same easing.
      // Sample its live blur so WebKit owns the clock, delays and easing.
      const blur = parseFloat(styles[i].filter.slice(5)) || 0;
      const travel = blur / 12;
      const degrees = flights[i][2];
      const angle = degrees * Math.PI / 180 * travel;
      const scale = stageScale * (1 + .5 * travel);
      const a = scale * Math.cos(angle), b = scale * Math.sin(angle);
      const box = letters[i].getBoundingClientRect();
      const bounds = glyphs[i].bounds;
      const j = i * 10;
      poses[j] = box.left + box.width / 2;
      poses[j + 1] = box.top + box.height / 2;
      poses[j + 2] = bounds[2] * artScale;
      poses[j + 3] = bounds[3] * artScale;
      poses[j + 4] = a;
      poses[j + 5] = b;
      poses[j + 6] = -b;
      poses[j + 7] = a;
      poses[j + 8] = opacity;
      poses[j + 9] = blur;
    }
    const frame = {
      width: innerWidth, height: innerHeight,
      time, timestamp: timestamp / 1000,
      poses,
    };
    if (sendShapes) {
      frame.glyphs = glyphs;
      sendShapes = false;
    }
    bridge.postMessage(frame);
  }
  requestAnimationFrame(sample);
}
