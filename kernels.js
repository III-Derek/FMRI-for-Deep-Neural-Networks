// Keep shared parameters separate from activation nodes and the inference graph.
const kernelBanks = new WeakMap();
function kernelBank(l) {
  if (l.op !== "conv2d") return null;
  // A residual branch may read an earlier layer. Use the slot directly before
  // this convolution for display, and its actual parent for the input shape.
  const prev = net.graph[l.index - 1];
  const x = (prev.x + prev.width / 2 + l.x - l.width / 2) / 2;
  const cached = kernelBanks.get(l);
  if (cached?.x === x) return cached;
  const w = net.cnn ? null : net.spec.layers[l.index - 1].weight;
  const O = l.dims[0],
    C = net.cnn ? net.graph[l.parents[0]].dims[0] : prev.dims[0],
    R = net.cnn ? l.R : w[0][0].length,
    S = net.cnn ? l.S : w[0][0][0].length;
  const count = Math.min(16, O * C);
  const cols = Math.ceil(count / 4), rows = Math.ceil(count / cols);
  const pitch = Math.min(32, 172 / (cols * (S + 1)), 416 / (rows * (R + 1.3)));
  const dx = 180 / cols;
  let dy = Math.min(416 / rows, Math.max(80, (R + 2) * pitch));
  // In small, single-channel diagrams, align each group with its feature map.
  if (!net.cnn && C === 1 && cols === 1 && O > 1) {
    const step = l.nodes[l.dims[1] * l.dims[2]].y - l.nodes[0].y;
    if (step >= (R + 1) * pitch && (O - 1) * step + R * pitch <= 420)
      dy = step;
  }
  const slices = Array.from({ length: count }, (_, n) => ({
    n,
    filter: Math.floor(n / C) + 1,
    channel: n % C + 1,
    x: x + (n % cols - (cols - 1) / 2) * dx,
    y: (Math.floor(n / cols) - (rows - 1) / 2) * dy,
  }));
  const bank = {
    x, O, C, R, S, pitch, cols, slices,
    weights: cached?.weights ?? l.weight ?? w.flat(3),
    peak: cached?.peak,
  };
  kernelBanks.set(l, bank);
  return bank;
}

function kernelHit(l, x, y) {
  const k = kernelBank(l);
  if (!k || k.pitch * scale < 2 || Math.abs(x - k.x) > 90) return null;
  const { pitch, R, S } = k;
  for (const s of k.slices) {
    const u = (x - s.x) / pitch + S / 2, v = (y - s.y) / pitch + R / 2;
    if (u < 0 || u >= S || v < 0 || v >= R) continue;
    const row = Math.floor(v), col = Math.floor(u);
    if (Math.hypot(u - col - 0.5, v - row - 0.5) > 0.385) return null;
    const j = (s.n * R + row) * S + col;
    for (const item of [selected, hover])
      if (item?.kernel && item.layer === l && item.j === j) return item;
    return { kernel: s, layer: l, j, row, col, value: k.weights[j] };
  }
  return null;
}

function visibleBank(l) {
  const k = kernelBank(l);
  if (!k || k.pitch * scale < 2 || cx + (k.x + 120) * scale < 0 ||
      cx + (k.x - 120) * scale > W) return null;
  return k;
}

// Lighten the background wiring while leaving the canvas grid visible.
function softenKernelLinks(l) {
  const k = visibleBank(l);
  if (!k) return;
  const span = k.cols === 1 ? Math.min(105, k.S * k.pitch / 2 + 66) : 110;
  const fade = ctx.createLinearGradient(k.x - span, 0, k.x + span, 0);
  fade.addColorStop(0, "transparent");
  fade.addColorStop(0.21, "rgba(0,0,0,.86)");
  fade.addColorStop(0.79, "rgba(0,0,0,.86)");
  fade.addColorStop(1, "transparent");
  ctx.save();
  ctx.globalCompositeOperation = "destination-out";
  ctx.fillStyle = fade;
  ctx.fillRect(k.x - span, -214, span * 2, 428);
  ctx.restore();
}

function drawKernelBank(l) {
  const k = visibleBank(l);
  if (!k) return;
  const { O, C, R, S, x, pitch, weights, slices } = k;
  if (k.peak === undefined) {
    k.peak = 0;
    for (const w of weights) k.peak = Math.max(k.peak, Math.abs(w));
  }
  const y = net.cnn ? -280 : box.top + 27;
  const font = Math.min(18 / scale, Math.max(17, 12 / scale), 21);
  const item = selected || hover;
  const focus = item?.kernel && item.layer === l ? item : null;
  if (scale >= 0.32) {
    textAt("Kernels", x, y, font, "#243f62", 650);
    textAt([O, C, R, S].join(" × "), x, y + 1.42 * font, font * 0.76, "#667f9e");
    if (slices.length < O * C)
      textAt("First " + slices.length + " of " + O * C, x, 219, font * 0.68, "#667f9e");
  }
  const r = pitch * 0.385;
  for (const s of slices) {
    const left = s.x - S * pitch / 2, top = s.y - R * pitch / 2;
    const label = "F" + s.filter + (C > 1 ? " C" + s.channel : "");
    const side = k.cols === 1 && S * pitch <= 108;
    const size = Math.min(14 / scale, side ? 14 : Math.min(11, pitch * 0.9));
    if (size * scale >= 7)
      textAt(label, side ? left - 20 : s.x, side ? s.y : top - pitch * 0.55,
        size, focus?.kernel.n === s.n ? "#1764ee" : "#617896", 600);

    // Only iterate the visible portion, including when zoomed into a large kernel.
    const c0 = Math.max(0, Math.floor((-cx / scale - left) / pitch));
    const c1 = Math.min(S, Math.ceil(((W - cx) / scale - left) / pitch));
    const r0 = Math.max(0, Math.floor((-cy / scale - top) / pitch));
    const r1 = Math.min(R, Math.ceil(((H - cy) / scale - top) / pitch));
    for (let row = r0; row < r1; row++)
      for (let col = c0; col < c1; col++) {
        const j = (s.n * R + row) * S + col, value = weights[j];
        const px = left + (col + 0.5) * pitch, py = top + (row + 0.5) * pitch;
        const level = signedLevel(value, k.peak), color = activationColor(level);
        if (focus?.j === j)
          disc(px, py, r + 4 / scale, "#ecf6ff", "#237af1", 1.5 / scale);
        const outline = Math.abs(level) < 0.08 ? "#cbd9ea" : color;
        disc(px, py, r, color, outline, Math.min(1 / scale, r * 0.1));
        if (r * scale >= 14) {
          const label = value && (Math.abs(value) < 0.005 || Math.abs(value) >= 100)
            ? value.toExponential(1) : value.toFixed(2);
          textAt(label, px, py, Math.min(20 / scale, r * 0.56, r * 2.85 / label.length),
            Math.abs(level) > 0.53 ? "white" : "#113569", 600);
        }
      }
  }
}
