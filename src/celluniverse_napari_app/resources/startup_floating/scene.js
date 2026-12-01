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
const stage = document.querySelector('.title-stage');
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

// SwiftUI draws the actual lenses behind this transparent, animated web view.
// Read WebKit's sampled transforms, including the interpolated hover scale.
// This keeps the native lens and the foreground strokes on one clock.
const bridge = window.webkit?.messageHandlers?.floatingGlass;
if (bridge) {
  const blink = letters[0].getAnimations().find(a => a.animationName === 'neonFlicker');
  let sendShapes = true;
  window.refreshGlassShapes = () => { sendShapes = true; };

  function sample() {
    const stageStyle = getComputedStyle(stage);
    const stageMatrix = new DOMMatrixReadOnly(stageStyle.transform);
    const artScale = parseFloat(getComputedStyle(artBox).width) / width;
    const poses = letters.map((letter, index) => {
      const style = getComputedStyle(letter);
      const localMatrix = new DOMMatrixReadOnly(style.transform);
      const matrix = stageMatrix.multiply(localMatrix);
      // The affine image of a rectangle stays centrally symmetric, so its
      // screen-space bounding box gives the exact rotated ink center.
      const box = letter.getBoundingClientRect();
      const bounds = glyphs[index].bounds;
      return {
        char: glyphs[index].char,
        x: box.left + box.width / 2, y: box.top + box.height / 2,
        inkWidth: bounds[2] * artScale, inkHeight: bounds[3] * artScale,
        a: matrix.a, b: matrix.b, c: matrix.c, d: matrix.d,
        opacity: Number(style.opacity),
        blur: Number.parseFloat(style.filter.replace('blur(', '')) || 0,
      };
    });
    const frame = {
      width: innerWidth, height: innerHeight,
      time: Number(blink?.currentTime ?? 0) / 1000,
      letters: poses,
    };
    if (sendShapes) {
      frame.glyphs = glyphs;
      sendShapes = false;
    }
    bridge.postMessage(frame);
    requestAnimationFrame(sample);
  }
  requestAnimationFrame(sample);
}
