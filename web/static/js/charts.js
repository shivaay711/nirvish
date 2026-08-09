// Small SVG chart helpers. No chart library - these are the only two plots we need.

const NS = 'http://www.w3.org/2000/svg';

function el(tag, attrs = {}, parent = null) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function frame(width, height, pad) {
  const svg = el('svg', {
    viewBox: `0 0 ${width} ${height}`,
    preserveAspectRatio: 'xMidYMid meet',
    role: 'img',
    style: 'width:100%;height:auto;display:block'
  });
  const plot = {
    x0: pad.l, y0: pad.t,
    w: width - pad.l - pad.r,
    h: height - pad.t - pad.b
  };
  return { svg, plot };
}

function axes(svg, plot, xTicks, yTicks, fmtX, fmtY) {
  const grid = css('--grid'), axis = css('--axis'), muted = css('--muted');
  yTicks.forEach(t => {
    const y = plot.y0 + plot.h - t.p * plot.h;
    el('line', { x1: plot.x0, x2: plot.x0 + plot.w, y1: y, y2: y, stroke: grid, 'stroke-width': 1 }, svg);
    const lab = el('text', { x: plot.x0 - 8, y: y + 4, fill: muted, 'font-size': 11, 'text-anchor': 'end' }, svg);
    lab.textContent = fmtY(t.v);
  });
  xTicks.forEach(t => {
    const x = plot.x0 + t.p * plot.w;
    const lab = el('text', { x, y: plot.y0 + plot.h + 18, fill: muted, 'font-size': 11, 'text-anchor': 'middle' }, svg);
    lab.textContent = fmtX(t.v);
  });
  el('line', {
    x1: plot.x0, x2: plot.x0 + plot.w, y1: plot.y0 + plot.h, y2: plot.y0 + plot.h,
    stroke: axis, 'stroke-width': 1
  }, svg);
}

function ticks(n) {
  return Array.from({ length: n + 1 }, (_, i) => ({ v: i / n, p: i / n }));
}

// --- risk vs coverage ------------------------------------------------------
function riskCoverage(data, host) {
  const W = 560, H = 300;
  const { svg, plot } = frame(W, H, { l: 52, r: 18, t: 14, b: 42 });
  const maxRisk = Math.max(0.05, Math.max(...data.risk) * 1.15);

  axes(svg, plot, ticks(5), ticks(4).map(t => ({ v: t.v * maxRisk, p: t.p })),
    v => `${Math.round(v * 100)}%`, v => `${(v * 100).toFixed(0)}%`);

  const pts = data.coverage
    .map((c, i) => [plot.x0 + c * plot.w, plot.y0 + plot.h - (data.risk[i] / maxRisk) * plot.h])
    .sort((a, b) => a[0] - b[0]);

  el('path', {
    d: 'M' + pts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('L'),
    fill: 'none', stroke: css('--series-1'), 'stroke-width': 2,
    'stroke-linejoin': 'round', 'stroke-linecap': 'round'
  }, svg);

  // hover crosshair
  const hov = el('g', { opacity: 0 }, svg);
  const vline = el('line', { stroke: css('--axis'), 'stroke-width': 1, y1: plot.y0, y2: plot.y0 + plot.h }, hov);
  const dot = el('circle', { r: 5, fill: css('--series-1'), stroke: css('--surface'), 'stroke-width': 2 }, hov);
  const tipBg = el('rect', { rx: 6, fill: css('--surface'), stroke: css('--border'), width: 150, height: 40 }, hov);
  const tip1 = el('text', { 'font-size': 12, fill: css('--ink') }, hov);
  const tip2 = el('text', { 'font-size': 12, fill: css('--ink-2') }, hov);

  el('rect', {
    x: plot.x0, y: plot.y0, width: plot.w, height: plot.h, fill: 'transparent', style: 'cursor:crosshair'
  }, svg).addEventListener('mousemove', ev => {
    const box = svg.getBoundingClientRect();
    const mx = (ev.clientX - box.left) / box.width * W;
    let best = 0, bd = Infinity;
    pts.forEach((p, i) => { const d = Math.abs(p[0] - mx); if (d < bd) { bd = d; best = i; } });
    const [px, py] = pts[best];
    const cov = (px - plot.x0) / plot.w;
    const risk = (plot.y0 + plot.h - py) / plot.h * maxRisk;
    vline.setAttribute('x1', px); vline.setAttribute('x2', px);
    dot.setAttribute('cx', px); dot.setAttribute('cy', py);
    const tx = Math.min(px + 10, plot.x0 + plot.w - 155);
    tipBg.setAttribute('x', tx); tipBg.setAttribute('y', py - 46);
    tip1.setAttribute('x', tx + 9); tip1.setAttribute('y', py - 28);
    tip2.setAttribute('x', tx + 9); tip2.setAttribute('y', py - 12);
    tip1.textContent = `coverage ${(cov * 100).toFixed(0)}%`;
    tip2.textContent = `error among answered ${(risk * 100).toFixed(1)}%`;
    hov.setAttribute('opacity', 1);
  });
  svg.addEventListener('mouseleave', () => hov.setAttribute('opacity', 0));

  host.appendChild(svg);
}

// --- reliability diagram ---------------------------------------------------
function reliability(curve, host) {
  const W = 560, H = 300;
  const { svg, plot } = frame(W, H, { l: 52, r: 18, t: 14, b: 42 });
  axes(svg, plot, ticks(5), ticks(5), v => v.toFixed(1), v => v.toFixed(1));

  // perfect-calibration reference
  el('line', {
    x1: plot.x0, y1: plot.y0 + plot.h, x2: plot.x0 + plot.w, y2: plot.y0,
    stroke: css('--muted'), 'stroke-width': 2, 'stroke-dasharray': '5 5'
  }, svg);

  const total = curve.count.reduce((a, b) => a + b, 0);
  const bw = plot.w / 15;

  curve.confidence.forEach((conf, i) => {
    const acc = curve.accuracy[i];
    const x = plot.x0 + conf * plot.w;
    const y = plot.y0 + plot.h - acc * plot.h;
    const r = Math.max(4, Math.sqrt(curve.count[i] / total) * 26);
    el('circle', {
      cx: x, cy: y, r,
      fill: css('--series-1'), 'fill-opacity': .75,
      stroke: css('--surface'), 'stroke-width': 2
    }, svg).appendChild(
      Object.assign(document.createElementNS(NS, 'title'), {
        textContent: `predicted ${conf.toFixed(2)} · observed ${acc.toFixed(2)} · n=${curve.count[i]}`
      })
    );
  });

  const lg = el('g', {}, svg);
  el('line', { x1: plot.x0 + 8, x2: plot.x0 + 28, y1: plot.y0 + 12, y2: plot.y0 + 12, stroke: css('--muted'), 'stroke-width': 2, 'stroke-dasharray': '5 5' }, lg);
  const t1 = el('text', { x: plot.x0 + 34, y: plot.y0 + 16, 'font-size': 11.5, fill: css('--ink-2') }, lg);
  t1.textContent = 'perfect calibration';
  el('circle', { cx: plot.x0 + 18, cy: plot.y0 + 32, r: 5, fill: css('--series-1'), 'fill-opacity': .75 }, lg);
  const t2 = el('text', { x: plot.x0 + 34, y: plot.y0 + 36, 'font-size': 11.5, fill: css('--ink-2') }, lg);
  t2.textContent = 'observed (area = bin size)';

  host.appendChild(svg);
}

window.Charts = { riskCoverage, reliability };
