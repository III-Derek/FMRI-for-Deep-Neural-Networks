// Lay out channels as a grid of maps. One atlas pixel per scalar until circles fit.
function layoutCNN() {
  const gap = net.graph.length > 8 ? 130 : 184;
  let left = 0;
  for (const l of net.graph) {
    const n = l.nodes.length, vector = l.dims.length === 1;
    const [C, h, w] = vector
      ? [1, n > 16 ? Math.ceil(Math.sqrt(n * 2)) : n, 1]
      : l.dims.length === 2 ? [1, ...l.dims] : l.dims;
    const grouped = l.attention && l.op !== "multihead_attention";
    const nc = vector || C === 1 || (grouped && C <= 4) ? 1
      : Math.min(C, Math.ceil(Math.sqrt(((C * h) / w) * 0.45)));
    const across = vector ? Math.ceil(n / h) : w;
    const rows = vector ? Math.ceil(n / across) : h;
    const gutter = vector ? 0 : grouped ? Math.max(2, Math.ceil(Math.min(w, h) * 0.25))
      : Math.max(1, Math.floor(w * 0.08));
    const cols = nc * (across + gutter) - gutter,
      lines = Math.ceil(C / nc) * (rows + gutter) - gutter;
    if (l.op === "conv2d") left += 120;
    const pitch = Math.min(208 / cols, 420 / lines, vector ? 76 : 46);
    const width = cols * pitch,
      height = lines * pitch,
      x = left + 104;
    Object.assign(l, {
      nc,
      cols,
      lines,
      across,
      rows,
      gutter,
      width,
      height,
      x,
      pitch,
      r: pitch * 0.375,
      ox: x - width / 2,
      oy: -height / 2,
    });
    left += 208 + gap;
  }
  box = { left: -50, right: net.graph.at(-1).x + 166, top: -320, bottom: 280 };
}
function gridAt(l, j) {
  const a = Math.floor(j / (l.rows * l.across));
  return [
    (a % l.nc) * (l.across + l.gutter) + (j % l.across),
    Math.floor(a / l.nc) * (l.rows + l.gutter) +
      (Math.floor(j / l.across) % l.rows),
  ];
}
function indexAt(l, x, y) {
  if (x < 0 || y < 0 || x >= l.cols || y >= l.lines) return -1;
  const c =
    Math.floor(y / (l.rows + l.gutter)) * l.nc +
    Math.floor(x / (l.across + l.gutter));
  const row = y % (l.rows + l.gutter),
    col = x % (l.across + l.gutter);
  const j = (c * l.rows + row) * l.across + col;
  return row < l.rows && col < l.across && j < l.nodes.length ? j : -1;
}
function point(l, j) {
  const [x, y] = gridAt(l, j);
  const o = Math.floor(j / (l.nodes.length / l.dims[0]));
  return {
    x: l.ox + (x + 0.5) * l.pitch,
    y: l.oy + (y + 0.5) * l.pitch,
    r: l.r,
    layer: l,
    j,
    value: l.values?.[j] ?? 0,
    bias: l.bias?.[o] ?? 0,
  };
}
function adjacentCNN(l, j, incoming, visit) {
  // Enumerate the incident edges by solving the convolution index equations in either direction.
  const targets = incoming ? [l] : l.children.map((k) => net.graph[k]);
  for (const b of targets) {
    for (const idx of b.parents) {
      const a = net.graph[idx];
      if (!incoming && a !== l) continue;
      const emit = (k, w) => {
        if (w !== 0) visit(incoming ? a : b, k, w);
      };
      if (b.norm) {
        // Each feature contributes to the same group's shared statistics.
        const start = j - j % b.norm.size;
        for (let i = 0; i < b.norm.size; i++) emit(start + i, null);
        continue;
      }
      if (b.attention) {
        adjacentAttention(a, b, j, incoming, emit);
        continue;
      }
      if (b.op === "add") {
        emit(j, 1);
        continue;
      }
      if (b.op === "dense") {
        for (let k = 0; k < (incoming ? a : b).nodes.length; k++)
          emit(
            k,
            b.weight[(incoming ? j : k) * a.nodes.length + (incoming ? k : j)],
          );
        continue;
      }
      const [C, H, W] = a.dims,
        [O, h, w] = b.dims;
      const { sy, sx, py, px, dy, dx, R, S } = b,
        conv = b.op === "conv2d";
      const hh = incoming ? h : H,
        ww = incoming ? w : W;
      const chan = Math.floor(j / (hh * ww)),
        y = Math.floor(j / ww) % hh,
        x = j % ww;
      for (
        let c = conv ? 0 : chan;
        c < (conv ? (incoming ? C : O) : chan + 1);
        c++
      )
        for (let r = 0; r < R; r++)
          for (let t = 0; t < S; t++) {
            const iy = incoming ? y * sy - py + r * dy : (y + py - r * dy) / sy;
            const ix = incoming ? x * sx - px + t * dx : (x + px - t * dx) / sx;
            if (
              !Number.isInteger(ix) ||
              !Number.isInteger(iy) ||
              iy < 0 ||
              ix < 0 ||
              iy >= (incoming ? H : h) ||
              ix >= (incoming ? W : w)
            )
              continue;
            const k = (c * (incoming ? H : h) + iy) * (incoming ? W : w) + ix;
            emit(
              k,
              conv
                ? b.weight[
                    (((incoming ? chan : c) * C + (incoming ? c : chan)) * R +
                      r) *
                      S +
                      t
                  ]
                : b.op === "maxpool2d"
                  ? 1
                  : 1 / (R * S),
            );
          }
    }
  }
}
function cnnHit(x, y) {
  for (const l of net.graph) {
    if (x < l.ox || x >= l.ox + l.width || y < l.oy || y >= l.oy + l.height)
      continue;
    const j = indexAt(
      l,
      Math.floor((x - l.ox) / l.pitch),
      Math.floor((y - l.oy) / l.pitch),
    );
    if (j < 0) return null;
    for (const existing of [selected, hover])
      if (!existing?.kernel && existing?.layer === l && existing.j === j) return existing;
    const v = point(l, j);
    if (l.r * scale > 4 && Math.hypot(x - v.x, y - v.y) > v.r) return null;
    v.incoming = [];
    v.outgoing = [];
    adjacentCNN(l, j, true, (a, k, w) =>
      v.incoming.push({ a: point(a, k), b: v, w }),
    );
    adjacentCNN(l, j, false, (b, k, w) =>
      v.outgoing.push({ a: v, b: point(b, k), w }),
    );
    return v;
  }
  return null;
}
function displayLevel(l, value) {
  return l.op === "mha_scores" ? value : signedLevel(value, net.peak);
}
function atlas(l, on) {
  const cache = on ? "lit" : "unlit";
  if (l[cache]) return l[cache];
  const c = document.createElement("canvas");
  c.width = l.cols;
  c.height = l.lines;
  const g = c.getContext("2d"),
    pixels = g.createImageData(c.width, c.height),
    data = pixels.data;
  for (let j = 0; j < l.nodes.length; j++) {
    const [x, y] = gridAt(l, j),
      pos = (y * c.width + x) * 4;
    const rgb = on ? activationRGB(displayLevel(l, l.values[j])) : [241,241,241];
    for (let k = 0; k < 3; k++) data[pos+k] = rgb[k];
    data[pos + 3] = 255;
  }
  g.putImageData(pixels, 0, 0);
  l[cache] = c;
  return c;
}
function drawPointValue(v, level) {
  const matrix = v.layer.attention || v.layer.dims.length === 2;
  if (v.r * scale < (matrix ? 12 : 14)) return;
  const s = Math.abs(v.value) < 10 ? v.value.toFixed(2) : fmt(v.value);
  textAt(s, v.x, v.y,
    Math.min(18 / scale, v.r * (matrix ? 0.62 : 0.47), (v.r * 2.8) / s.length),
    level > 0.55 ? "white" : "#173862", 600);
}
function drawCNN() {
  const focus = selected || hover;
  const tiny = scale < 0.32;
  for (const l of net.graph) {
    const i = l.index,
      done = progress >= i && net.ready,
      active = Math.floor(progress) === i;
    for (const p of l.parents) {
      const a = net.graph[p],
        x1 = a.x + a.width / 2 + 4,
        x2 = l.ox - 4;
      const skip = p !== i - 1;
      ctx.lineWidth = (tiny ? 0.95 : 1.4) / scale;
      ctx.strokeStyle = done ? "#4089ef" : "#a1b4cc";
      if (l.attention && drawAttentionPaths(a, l, x1, x2)) continue;
      const startY = l.op === "mha_mix" && a.op === "mha_qkv"
        ? a.oy + (2.5 * a.rows + 2 * a.gutter) * a.pitch : 0;
      ctx.beginPath();
      ctx.moveTo(x1, startY);
      if (skip) {
        const lane = 234 + (p % 3) * 12;
        ctx.bezierCurveTo(x1 + 44, startY, x1 + 32, lane, x1 + 86, lane);
        ctx.lineTo(x2 - 86, lane);
        ctx.bezierCurveTo(x2 - 32, lane, x2 - 44, 0, x2, 0);
      } else ctx.lineTo(x2, 0);
      ctx.stroke();
      const sz = Math.min(13, 6 / scale);
      ctx.beginPath();
      ctx.moveTo(x2 - sz, -sz * 0.5);
      ctx.lineTo(x2, 0);
      ctx.lineTo(x2 - sz, sz * 0.5);
      ctx.stroke();
      if (!skip && progress > i - 1 && progress < i)
        disc(x1 + (x2 - x1) * (progress - i + 1), 0, 3 / scale, "#1764ee");
    }
    if (cx + scale * (l.x + 150) < 0 || cx + scale * (l.x - 150) > W) continue;
    const name = l.norm ? normNames[l.op] : l.index === 0 ? "Input"
      : l.index === end() && !l.attention ? "Output" : l.key;
    drawHeadLabels(l);
    const font = Math.min(
      18 / scale,
      Math.max(19, 11 / scale),
      250 / (0.57 * name.length),
    );
    const compactSequence = tiny && net.spec.shape.length === 2 && scale > 0.18;
    if (!tiny || compactSequence || active || !i || i === end()) {
      textAt(
        compactSequence ? (l.op === "mha_qkv" ? "Q K V" :
          l.op === "mha_mix" ? "Heads" : l.op === "multihead_attention" ? "Output" : name.slice(0, 9))
          : tiny ? String(i + 1) : name,
        l.x,
        -280,
        tiny ? 10 / scale : font,
        active ? "#1764ee" : "#243f62",
        650,
      );
      if (!tiny)
        textAt(
          describe(l),
          l.x,
          -280 + font * 1.5,
          Math.min(font * 0.78, 24),
          "#617896",
        );
    }
    const smallGroup = l.attention && l.nodes.length <= 512;
    if (smallGroup ? l.r * scale < 1.4 :
        l.r * scale < 2.1 || l.width * l.height * scale * scale < 400) {
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(atlas(l, done), l.ox, l.oy, l.width, l.height);
      ctx.strokeStyle = active ? "#1764ee" : "#acc4e4";
      ctx.lineWidth = (active ? 1.8 : 0.65) / scale;
      ctx.strokeRect(l.ox, l.oy, l.width, l.height);
    } else {
      const x0 = Math.max(0, Math.floor((-cx / scale - l.ox) / l.pitch)),
        x1 = Math.min(l.cols, Math.ceil(((W - cx) / scale - l.ox) / l.pitch));
      const y0 = Math.max(0, Math.floor((-cy / scale - l.oy) / l.pitch)),
        y1 = Math.min(l.lines, Math.ceil(((H - cy) / scale - l.oy) / l.pitch));
      for (let y = y0; y < y1; y++)
        for (let x = x0; x < x1; x++) {
          const j = indexAt(l, x, y);
          if (j < 0) continue;
          const v = point(l, j),
            signed = displayLevel(l, v.value), level = Math.abs(signed);
          disc(
            v.x,
            v.y,
            v.r,
            done ? activationColor(signed) : "white",
            done ? activationColor(signed) : "#94b1cd",
            Math.min(v.r * 0.09, 1.4 / scale),
          );
          if (done) drawPointValue(v, level);
          if (
            l.index === end() &&
            l.dims.length === 1 &&
            l.nodes.length <= 12 &&
            v.r * scale > 6
          )
            textAt(
              net.spec.labels?.[j]?.slice(0, 9) ?? String(j),
              v.x + v.r + 34,
              v.y,
              Math.min(15 / scale, 16),
              "#466383",
            );
        }
    }
  }
  for (const l of net.graph) softenKernelLinks(l);
  if (focus && !focus.kernel) {
    ctx.save();
    const edges = focus.incoming.concat(focus.outgoing);
    ctx.lineWidth = 1.1 / scale;
    ctx.strokeStyle = edges.length > 120 ? "#1764ee36" : "#1560cdb0";
    for (const e of edges) {
      if (e.b.layer.norm) {
        // Group members share statistics. Mark them without drawing a bundle
        // of fictitious weighted connections across other activation maps.
        const member = e.a === focus ? e.b : e.a;
        const r = member.r;
        if (r * scale >= 3) {
          ctx.beginPath();
          ctx.arc(member.x, member.y, r + Math.min(2 / scale, r * 0.23), 0, TAU);
          ctx.stroke();
        } else {
          ctx.fillStyle = "#1764eea0";
          ctx.fillRect(member.x - r, member.y - r, r * 2, r * 2);
        }
        continue;
      }
      ctx.beginPath();
      ctx.moveTo(e.a.x, e.a.y);
      ctx.lineTo(e.b.x, e.b.y);
      ctx.stroke();
    }
    disc(
      focus.x,
      focus.y,
      Math.max(focus.r, 3 / scale),
      progress >= focus.layer.index && net.ready
        ? activationColor(displayLevel(focus.layer, focus.value))
        : "white",
      "#103ea8",
      2 / scale,
    );
    if (progress >= focus.layer.index && net.ready)
      drawPointValue(focus, Math.abs(displayLevel(focus.layer, focus.value)));
    ctx.restore();
  }
  for (const l of net.graph) drawKernelBank(l);
}
