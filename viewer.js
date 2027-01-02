const $ = (id) => document.getElementById(id);
const paths = {
  nodes:
    "M6 6l12 6-12 6V6m0 0a2 2 0 1 0 0 .1M18 12a2 2 0 1 0 0 .1M6 18a2 2 0 1 0 0 .1",
  down: "m6 9 6 6 6-6",
  load: "M12 16V3m-5 5 5-5 5 5M4 14v6h16v-6",
  minus: "M5 12h14",
  plus: "M5 12h14M12 5v14",
  fit: "M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6",
  close: "M5 5l14 14M5 19 19 5",
  run: "M6 4l13 8-13 8z",
  play: "M7 4l13 8-13 8z",
  pause: "M6 5h3v14H6zM15 5h3v14h-3z",
  prev: "M5 5v14M18 5 8 12l10 7z",
  next: "M19 5v14M6 5l10 7-10 7z",
  restart: "M4 10a8 8 0 1 1 1 7M4 4v6h6",
  drag: "M3 12h18M12 3v18M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3",
};
function icon(k) {
  return (
    '<svg class="icon" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" fill="' +
    (["play", "pause", "run"].includes(k) ? "currentColor" : "none") +
    '" aria-hidden="true"><path d="' +
    paths[k] +
    '"/></svg>'
  );
}
document
  .querySelectorAll("[data-i]")
  .forEach((el) => (el.outerHTML = icon(el.dataset.i)));
const canvas = $("canvas"),
  ctx = canvas.getContext("2d");
const fmt = (n) => Number(n.toPrecision(5)).toString();
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const TAU = Math.PI * 2;
let net,
  selected,
  hover,
  inputs,
  progress = 0,
  playing = false,
  frame,
  last = 0;
let W,
  H,
  ratio,
  cx,
  cy,
  scale,
  base,
  box,
  bounds,
  chosen = 0;
let noticeTimer;
function notice(e) {
  $("notice").hidden = false;
  $("notice").textContent = e.message || String(e);
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => ($("notice").hidden = true), 5500);
}
function end() {
  return net.graph.length - 1;
}
function title(i) {
  return i === 0 ? "Input layer" : i === end() ? "Output layer" : "Hidden " + i;
}
function describe(l) {
  if (l.norm) return normCaption(l);
  if (l.attention) return attentionCaption(l);
  if (l.dims.length === 2) return l.dims[0] + " tokens × " + l.dims[1] + " features";
  const op = {
    conv2d: "Conv2D",
    avgpool2d: "Avg pool",
    globalavg: "Global avg",
    maxpool2d: "Max pool",
    add: "Add",
    dense: "Dense",
    input: "Input",
  }[l.op];
  let dims = l.dims.join(" × ");
  if (!l.index)
    return (
      dims +
      (l.dims.length === 1
        ? l.nodes.length === 1
          ? " feature"
          : " features"
        : "")
    );
  return (
    (l.op === "conv2d" ? "Conv2D" + (l.activation === "linear" ? "" : " + " + l.activation.toUpperCase()) : net.cnn || l.activation === "linear"
      ? op
      : { relu: "ReLU", sigmoid: "Sigmoid", softmax: "Softmax", tanh: "Tanh" }[
          l.activation
        ]) +
    " · " +
    dims
  );
}
function layout() {
  if (net.cnn) return layoutCNN();
  let left = 0,
    height = 0;
  const compact = canvas.clientWidth < 600 && net.graph.length <= 5;
  for (const layer of net.graph) {
    const n = layer.nodes.length,
      spatial = layer.dims.length === 3;
    let cols = 1,
      rows = n;
    if (spatial) {
      const [C, h, w] = layer.dims;
      cols = w;
      rows = h * C;
    } else if (n > 16) {
      cols = Math.ceil(Math.sqrt(n / 2));
      rows = Math.ceil(n / cols);
    }
    const pitch =
      cols > 1 ? clamp(400 / rows, 7, 51) : clamp(425 / rows, 38, 110);
    const r = cols > 1 ? pitch * 0.385 : Math.min(36, pitch * 0.335);
    const size = (cols - 1) * pitch + 2 * r;
    if (layer.op === "conv2d") {
      left += 120;
      height = Math.max(height, 212);
    }
    const x = left + size / 2;
    layer.x = x;
    layer.r = r;
    layer.width = size;
    for (const v of layer.nodes) {
      const row = Math.floor(v.j / cols);
      v.x = x + ((v.j % cols) - (cols - 1) / 2) * pitch;
      v.y = (row - (rows - 1) / 2) * pitch;
      v.r = r;
      if (spatial) {
        const [C, h, w] = layer.dims;
        v.y += (Math.floor(row / h) - (C - 1) / 2) * pitch * 0.8;
      }
      height = Math.max(height, Math.abs(v.y) + r);
    }
    left += size + (compact ? 97 : net.graph.length > 5 ? 149 : 222);
  }
  const lastLayer = net.graph.at(-1);
  box = {
    left: -85,
    right: lastLayer.x + lastLayer.width / 2 + 100,
    top: -height - 85,
    bottom: height + 25,
  };
}
function resize() {
  layout();
  W = canvas.clientWidth;
  H = canvas.clientHeight;
  ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(W * ratio);
  canvas.height = Math.round(H * ratio);
  const rect = canvas.getBoundingClientRect();
  const y1 = $("top").getBoundingClientRect().bottom - rect.top + 10;
  const y2 = $("bottom").getBoundingClientRect().top - rect.top - 10;
  bounds = { x: W / 2, y: (y1 + y2) / 2 };
  base = Math.min(
    1.35,
    Math.max(30, W - 40) / (box.right - box.left),
    Math.max(35, y2 - y1) / (box.bottom - box.top),
  );
  fit();
}
function fit() {
  scale = base;
  cx = bounds.x - (scale * (box.right + box.left)) / 2;
  cy = bounds.y - (scale * (box.bottom + box.top)) / 2;
  draw();
}
function zoom(f, x = bounds.x, y = bounds.y) {
  const z = clamp(
    scale * f,
    base * 0.2,
    Math.max(net.cnn ? 1600 : 20, base * 50),
  );
  cx = x - ((x - cx) * z) / scale;
  cy = y - ((y - cy) * z) / scale;
  scale = z;
  draw();
}
$("plus").onclick = () => zoom(1.3);
$("minus").onclick = () => zoom(1 / 1.3);
$("percent").onclick = $("fit").onclick = fit;
const negativeStops = [[244,244,244],[165,207,255],[67,154,250],[23,99,233],[7,52,159]];
const positiveStops = [[244,244,244],[255,181,174],[246,107,96],[220,48,47],[165,15,21]];
function signedLevel(value, peak) {
  return peak > 0 ? Math.max(-1, Math.min(1, value / peak)) : 0;
}
function activationRGB(t) {
  const stops = t < 0 ? negativeStops : positiveStops;
  const q = Math.min(1, Math.abs(t)) * 4, i = Math.min(3, Math.floor(q));
  return stops[i].map((v,k)=>Math.round(v+(stops[i+1][k]-v)*(q-i)));
}
function activationColor(t, a=1) {
  return "rgba("+activationRGB(t).join(",")+","+a+")";
}

function textAt(str, x, y, size, color, bold = 500) {
  ctx.fillStyle = color;
  ctx.font =
    bold +
    " " +
    size +
    'px -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(str, x, y);
}
function disc(x, y, r, fill, stroke, width) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, TAU);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = width;
    ctx.stroke();
  }
}
function edge(e, highlight, dim) {
  const { a, b } = e;
  if (cx + scale * (b.x + b.r) < 0 || cx + scale * (a.x - a.r) > W) return;
  const skip = b.layer.index - a.layer.index > 1;
  const dx = b.x - a.x,
    dy = b.y - a.y,
    len = Math.hypot(dx, dy);
  const ux = dx / len,
    uy = dy / len;
  let x = a.x + ux * a.r,
    y = a.y + uy * a.r,
    tx = b.x - ux * (b.r + Math.min(2 / scale, b.r * 0.2)),
    ty = b.y - uy * (b.r + Math.min(2 / scale, b.r * 0.2));
  const done = progress >= b.layer.index,
    frac = clamp(progress - b.layer.index + 1, 0, 1);
  const dense = net.edges.length > 150,
    large = net.edges.length > 2500;
  const opacity = dim
    ? 0.045
    : highlight
      ? 0.9
      : large
        ? 0.055
        : dense
          ? 0.19
          : done
            ? 0.6
            : 0.48;
  const lane = box.bottom + 10 + a.j * 3,
    bend = Math.min(90, dx / 4);
  if (skip) {
    x = a.x + a.r;
    y = a.y;
    tx = b.x - b.r - 2 / scale;
    ty = b.y;
  }
  function path() {
    ctx.beginPath();
    ctx.moveTo(x, y);
    if (skip) {
      ctx.bezierCurveTo(x + bend, y, x + bend, lane, x + 2 * bend, lane);
      ctx.lineTo(tx - 2 * bend, lane);
      ctx.bezierCurveTo(tx - bend, lane, tx - bend, ty, tx, ty);
    } else ctx.lineTo(tx, ty);
  }
  ctx.strokeStyle = highlight ? "#0b56d4" : done ? "#477bc2" : "#91a5bf";
  ctx.lineWidth = (highlight ? 2.2 : dense ? 0.95 : 1.5) / scale;
  ctx.globalAlpha = opacity;
  path();
  ctx.stroke();
  if (frac > 0 && frac < 1 && !dim) {
    ctx.strokeStyle = "#146afa";
    ctx.globalAlpha = highlight ? 0.96 : opacity;
    ctx.lineWidth = (highlight ? 2.8 : 2) / scale;
    if (!skip) {
      const px = x + (tx - x) * frac,
        py = y + (ty - y) * frac;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(px, py);
      ctx.stroke();
      if (!dense || highlight) disc(px, py, 3.3 / scale, "#095cff");
    } else {
      ctx.setLineDash([Math.max(0.01, frac * dx), 1000000]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  if ((!dense || highlight) && b.r * scale >= 9) {
    const u = skip ? 1 : ux,
      v = skip ? 0 : uy,
      sz = Math.min(8 / scale, b.r * 0.34);
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(tx - sz * (u + 0.47 * v), ty - sz * (v - 0.47 * u));
    ctx.lineTo(tx - sz * (u - 0.47 * v), ty - sz * (v + 0.47 * u));
    ctx.closePath();
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}
function draw() {
  if (!net || !W) return;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  if (net.cnn) drawCNN();
  else {
    const item = selected || hover;
    const focus = item?.kernel ? null : item;
    const links = focus ? [...focus.incoming, ...focus.outgoing] : [];
    const adjacent = new Set(links.flatMap((e) => [e.a, e.b]));
    if (net.edges.length <= 20000)
      for (const e of net.edges) edge(e, false, !!focus);
    for (const l of net.graph) softenKernelLinks(l);
    for (const e of links) edge(e, true, false);
    for (const l of net.graph) drawKernelBank(l);
    const y = box.top + 27;
    for (const l of net.graph) {
      const i = l.index,
        done = progress >= i,
        active = Math.floor(progress) === i;
      const labelSize = Math.min(
        19 / scale,
        Math.max(17, 12 / scale),
        (l.width + 105) / 6,
      );
      const labelColor = active ? "#155ed9" : done ? "#243f62" : "#617896";
      if (l.x * scale + cx > -110 && l.x * scale + cx < W + 110) {
        textAt(title(i), l.x, y, labelSize, labelColor, 650);
        textAt(
          describe(l),
          l.x,
          y + labelSize * 1.42,
          labelSize * 0.76,
          "#667f9e",
        );
      }
      for (const n of l.nodes) {
        const { x, y, r } = n,
          sx = x * scale + cx,
          sy = y * scale + cy,
          sr = r * scale;
        if (sx + sr < 0 || sx - sr > W || sy + sr < 0 || sy - sr > H) continue;
        const signed = signedLevel(n.value, net.peak), value = Math.abs(signed);
        const hot = n === focus;
        if (focus && !hot && !adjacent.has(n)) ctx.globalAlpha = 0.38;
        if (hot || adjacent.has(n))
          disc(x, y, r + 4 / scale, "#ecf6ff", "#237af1", 1.5 / scale);
        if (done && sr > 11) {
          ctx.shadowColor = activationColor(signed, 0.07 + 0.22 * value);
          ctx.shadowBlur = active ? 16 : 9;
          if (active && playing) disc(x, y, r + 5 / scale, activationColor(signed, 0.13));
        }
        disc(
          x,
          y,
          r,
          done ? activationColor(signed) : "#fff",
          done ? activationColor(signed) : "#90a6c0",
          Math.min(1.8 / scale, r * 0.12),
        );
        ctx.shadowBlur = 0;
        if (sr >= 12) {
          const label = done
            ? Math.abs(n.value) < 10
              ? n.value.toFixed(2)
              : Number(n.value.toPrecision(3)).toString()
            : "";
          const font = Math.min(
            20 / scale,
            r * 0.48,
            (r * 2.75) / Math.max(label.length, 1),
          );
          textAt(label, x, y, font, value > 0.53 ? "white" : "#113569", 600);
        }
        if (
          sr >= 6 &&
          l.dims.length === 1 &&
          l.nodes.length <= 16 &&
          (i === 0 || i === end())
        ) {
          const name =
            i === 0
              ? "x" + String(n.j + 1).replace(/\d/g, (k) => "₀₁₂₃₄₅₆₇₈₉"[k])
              : (net.spec.labels?.[n.j] ?? "y" + (n.j + 1));
          textAt(
            name.slice(0, 12),
            i === 0
              ? x - r - 29
              : x + r + Math.max(34, Math.min(50, 8 * name.length)),
            y,
            Math.min(16 / scale, Math.max(14, 10 / scale), r * 1.6),
            "#527094",
            550,
          );
        }
        ctx.globalAlpha = 1;
      }
    }
  }
  $("percent").textContent = Math.round((100 * scale) / base) + "%";
  $("slider").value = progress;
  $("slider").style.background =
    "linear-gradient(90deg,#1764ee " +
    (100 * progress) / end() +
    "%, #e0e9f5 0)";
  const i = Math.floor(progress);
  $("stage").textContent = net.graph[i].norm ? normNames[net.graph[i].op] : net.cnn
    ? i === 0
      ? "Input"
      : net.graph[i].key.slice(0, 24)
    : title(i);
  $("prediction").hidden = !(
    net.cnn &&
    net.ready &&
    i === end() &&
    net.result &&
    !selected
  );
  if (!$("prediction").hidden) $("prediction").textContent = net.result;
  $("step").textContent = i + 1 + " / " + net.graph.length;
  $("prev").disabled = progress === 0;
  $("next").disabled = progress >= end();
  inspect();
}
function inspect() {
  const panel = $("inspect"),
    v = selected;
  panel.hidden = !v;
  if (!v) return;
  const l = v.layer,
    i = l.index;
  const key = (v.kernel ? "weight-" : "") + i + "-" + v.j + "-" + (progress >= i);
  if (panel.dataset.key === key) return;
  panel.dataset.key = key;
  panel.replaceChildren();
  function line(s, t) {
    const row = document.createElement("div"),
      label = document.createElement("span"),
      val = document.createElement("code");
    row.className = "row";
    label.textContent = s;
    val.textContent = t;
    row.append(label, val);
    panel.append(row);
  }
  const row = document.createElement("div"),
    titleEl = document.createElement("strong"),
    close = document.createElement("button");
  row.className = "row";
  titleEl.textContent = v.kernel ? "Kernel weight" :
    l.norm ? normNames[l.op] : l.attention ? l.key : title(i) + " · #" + (v.j + 1);
  close.className = "plain";
  close.innerHTML = icon("close");
  close.ariaLabel = "Close inspector";
  close.onclick = () => {
    selected = null;
    draw();
  };
  row.append(titleEl, close);
  panel.append(row);
  if (v.kernel) {
    line("Weight", String(v.value));
    line("Layer", net.cnn ? l.key : title(i));
    line("Filter", v.kernel.filter);
    line("Input channel", v.kernel.channel);
    line("Row, column", [v.row + 1, v.col + 1].join(", "));
    return;
  }
  if (l.norm) {
    inspectNorm(v, line, progress >= i && (!net.cnn || net.ready));
    return;
  }
  if (l.attention) {
    inspectAttention(v, line, panel, net.ready && progress >= i);
    if (l.op === "mha_scores" || l.op === "mha_mix") return;
  } else {
    line(
      "Activation",
      progress >= i && (!net.cnn || net.ready) ? fmt(v.value) : "Pending",
    );
    if (net.cnn && i) line("Layer", l.key);
    if (l.bn) line("Batch norm", "Inference");
    line(
      "Operation",
      l.op + (l.activation === "linear" ? "" : " / " + l.activation),
    );
    if (l.dims.length === 3) {
      const [, h, w] = l.dims;
      line(
        "Channel, row, col",
        [Math.floor(v.j / h / w), Math.floor(v.j / w) % h, v.j % w].join(", "),
      );
    }
    if (["dense", "conv2d"].includes(l.op)) line("Bias", fmt(v.bias));
    if (l.dims.length === 2)
      line("Token, feature", [Math.floor(v.j / l.dims[1]) + 1, v.j % l.dims[1] + 1].join(", "));
  }
  line("Incoming", v.incoming.length);
  line("Outgoing", v.outgoing.length);
  if (i && v.incoming.length) {
    const details = document.createElement("details");
    const sum = document.createElement("summary");
    sum.textContent = l.op === "maxpool2d" ? "Pool inputs" : "Incoming weights";
    details.append(sum);
    if (v.incoming.length > 2000) sum.textContent += " (first 2,000)";
    details.ontoggle = () => {
      if (!details.open || details.children.length > 1) return;
      for (const e of v.incoming.slice(0, 2000)) {
        const code = document.createElement("code");
        code.style.display = "block";
        code.textContent =
          title(e.a.layer.index) +
          " #" +
          (e.a.j + 1) +
          (l.op === "maxpool2d" ? "" : "  →  " + fmt(e.w));
        details.append(code);
      }
    };
    panel.append(details);
  }
}
function play(on) {
  if (on && net.cnn && !net.ready) {
    notice(net.spec.shape.length === 2 ? "Enter embeddings and press Run." : "Upload an image or edit the input before playing.");
    return;
  }
  cancelAnimationFrame(frame);
  playing = on;
  if (on && progress >= end()) progress = 0;
  $("play").innerHTML = icon(on ? "pause" : "play");
  $("play").title = $("play").ariaLabel = on ? "Pause" : "Play";
  if (on) {
    last = performance.now();
    frame = requestAnimationFrame(tick);
  }
  draw();
}
function tick(now) {
  if (!playing) return;
  progress = Math.min(
    end(),
    progress + (clamp(now - last, 0, 90) * Number($("speed").value)) / 1250,
  );
  last = now;
  if (progress >= end()) {
    play(false);
    return;
  }
  draw();
  frame = requestAnimationFrame(tick);
}
function seek(t) {
  progress = clamp(t, 0, end());
  play(false);
}
$("play").onclick = () => play(!playing);
$("restart").onclick = () => seek(0);
$("prev").onclick = () => seek(Math.ceil(progress) - 1);
$("next").onclick = () => seek(Math.floor(progress) + 1);
$("slider").oninput = (e) => seek(+e.target.value);
window.addEventListener("keydown", (e) => {
  if (
    document.querySelector("dialog[open]") ||
    e.metaKey ||
    e.ctrlKey ||
    ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)
  )
    return;
  const action = {
    " ": () => play(!playing),
    ArrowLeft: $("prev").onclick,
    ArrowRight: $("next").onclick,
    Home: () => seek(0),
    End: () => seek(end()),
    "+": () => zoom(1.3),
    "-": () => zoom(1 / 1.3),
    Escape: () => {
      selected = null;
      draw();
    },
  }[e.key];
  if (action) {
    e.preventDefault();
    action();
  }
});
function hit(x, y) {
  const xx = (x - cx) / scale,
    yy = (y - cy) / scale;
  for (const l of net.graph) {
    const weight = kernelHit(l, xx, yy);
    if (weight) return weight;
  }
  if (net.cnn) return cnnHit(xx, yy);
  for (const l of net.graph) {
    if (Math.abs(l.x - xx) > l.width / 2) continue;
    for (const v of l.nodes)
      if ((v.x - xx) ** 2 + (v.y - yy) ** 2 <= v.r * v.r) return v;
  }
  return null;
}
const pointers = new Map();
let moved = false,
  origin;
function locationOf(e) {
  const r = canvas.getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}
canvas.onpointerdown = (e) => {
  const p = locationOf(e);
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, p);
  origin = p;
  moved = pointers.size > 1;
  canvas.classList.add("grabbing");
};
canvas.onpointermove = (e) => {
  const [x, y] = locationOf(e),
    p = pointers.get(e.pointerId);
  if (!p) {
    const next = hit(x, y);
    if (hover !== next) {
      hover = next;
      canvas.style.cursor = next ? "pointer" : "grab";
      draw();
    }
    return;
  }
  if (Math.hypot(x - origin[0], y - origin[1]) > 3) moved = true;
  hover = null;
  const other = [...pointers.entries()].find(([id]) => id !== e.pointerId)?.[1];
  if (other) {
    const [a, b] = other;
    cx += (x - p[0]) / 2;
    cy += (y - p[1]) / 2;
    zoom(
      Math.hypot(x - a, y - b) / Math.max(1, Math.hypot(p[0] - a, p[1] - b)),
      (x + a) / 2,
      (y + b) / 2,
    );
  } else {
    cx += x - p[0];
    cy += y - p[1];
    draw();
  }
  pointers.set(e.pointerId, [x, y]);
};
canvas.onpointerup = canvas.onpointercancel = (e) => {
  pointers.delete(e.pointerId);
  if (!moved && e.type === "pointerup") {
    const node = hit(...locationOf(e));
    selected = selected === node ? null : node;
    if (selected) play(false);
  }
  if (!pointers.size) canvas.classList.remove("grabbing");
  draw();
};
canvas.onpointerleave = () => {
  hover = null;
  draw();
};
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    zoom(
      Math.exp(-0.0016 * clamp(e.deltaY * (e.deltaMode ? 16 : 1), -250, 250)),
      ...locationOf(e),
    );
  },
  { passive: false },
);
function isImage() {
  const [c, h, w] = net.spec.shape;
  return (c === 1 || c === 3) && h > 0 && w > 0 && h * w <= 1048576;
}
function bitmap(el, values) {
  const [c, h, w] = net.spec.shape;
  el.width = w;
  el.height = h;
  const g = el.getContext("2d"),
    data = g.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    for (let k = 0; k < 3; k++)
      data.data[4 * i + k] = 255 * values[(c === 1 ? 0 : k) * w * h + i];
    data.data[4 * i + 3] = 255;
  }
  g.putImageData(data, 0, 0);
}
function fields() {
  const group = $("inline");
  group.replaceChildren();
  if (inputs.length <= 4 && net.spec.shape.length === 1) {
    inputs.forEach((x, i) => {
      const label = document.createElement("label"),
        span = document.createElement("span"),
        input = document.createElement("input");
      span.textContent = "x" + "₁₂₃₄"[i];
      input.type = "number";
      input.step = "any";
      input.required = true;
      input.value = Number(x.toPrecision(7));
      input.ariaLabel = "Input " + (i + 1);
      label.append(span, input);
      group.append(label);
    });
  } else {
    if (isImage()) {
      const mini = document.createElement("canvas");
      mini.id = "mini";
      bitmap(mini, inputs);
      group.append(mini);
    }
    const button = document.createElement("button");
    button.type = "button";
    button.textContent =
      "Edit " + net.spec.shape.join(" × ") + (isImage() ? " image" : " values");
    button.onclick = openEditor;
    if (isImage()) {
      const thumb = $("mini");
      thumb.title = "Edit input values or draw an image";
      thumb.tabIndex = 0;
      thumb.setAttribute("role", "button");
      thumb.ariaLabel = "Edit image";
      thumb.onclick = openEditor;
      thumb.onkeydown = (e) => {
        if (e.key === "Enter") openEditor();
      };
      button.textContent = "Upload image";
      button.onclick = () => $("uploadImage").click();
    }
    group.append(button);
  }
}
function run(values) {
  if (net.cnn) return runCNN(values);
  forward(net, values);
  inputs = values;
  selected = hover = null;
  progress = 0;
  $("inspect").dataset.key = "";
  $("notice").hidden = true;
  play(true);
}
$("inputs").onsubmit = (e) => {
  e.preventDefault();
  const boxes = Array.from($("inline").querySelectorAll("input"));
  try {
    run(boxes.length ? boxes.map((el) => el.valueAsNumber) : inputs);
  } catch (e) {
    notice(e);
  }
};
const pad = $("drawing");
let draft;
function draftValues(values) {
  draft = values.slice();
  $("numbers").value =
    draft.length > 16384
      ? ""
      : Array.from(draft, (x) => Number(x.toPrecision(8))).join(", ");
  $("numbers").placeholder =
    "Input ready. Paste " + draft.length + " numbers here to replace it.";
  if (net.spec.shape.length === 2 && draft.length <= 16384) {
    const [tokens, width] = net.spec.shape;
    $("numbers").value = Array.from({length: tokens}, (_, i) =>
      Array.from(draft.slice(i * width, (i + 1) * width)).join(", ")).join("\n");
  }
  if (isImage()) bitmap(pad, draft);
  $("dialogError").textContent = "";
}
function parseValues() {
  const s = $("numbers").value.trim();
  if (!s && draft.length > 16384) return draft.slice();
  check(s, "Enter some values first.");
  const values = s.startsWith("[")
    ? JSON.parse(s).flat(Infinity)
    : s.split(/[\s,]+/).map(Number);
  check(
    tensor(values, [net.inputSize]),
    "Expected " + net.inputSize + " finite values, got " + values.length + ".",
  );
  return values;
}
function openEditor() {
  play(false);
  $("sample").hidden = !net.spec.sample;
  $("image").hidden = pad.hidden = !isImage();
  pad.style.aspectRatio = net.spec.shape[2] + "/" + net.spec.shape[1];
  $("desc").textContent =
    "Shape [" +
    net.spec.shape.join(", ") +
    "]. " +
    (isImage()
      ? "Draw in white or load a cropped image. Pixel values range from 0 to 1 in channel-first order."
      : net.spec.shape.length === 2
        ? "Enter one row per token, with " + net.spec.shape[1] + " features per row. You can also paste a JSON matrix."
        : "Paste " + net.inputSize + " numbers or a JSON array.");
  draftValues(inputs);
  $("edit").showModal();
}
$("clear").onclick = () => draftValues(inputs.map(() => 0));
$("sample").onclick = () => draftValues(net.spec.sample || inputs.map(() => 0));
$("numbers").oninput = () => {
  try {
    draft = parseValues();
    if (isImage()) bitmap(pad, draft);
  } catch {}
};
$("close").onclick = () => $("edit").close();
$("apply").onclick = () => {
  try {
    run(parseValues());
    fields();
    $("edit").close();
  } catch (e) {
    $("dialogError").textContent = e.message;
  }
};
$("image").onclick = () => $("picture").click();
$("picture").onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  try {
    const model = net;
    const data = await imageValues(file, model);
    if (net === model && $("edit").open) draftValues(data);
  } catch (err) {
    $("dialogError").textContent = err.message;
  }
};
let prevPixel;
function paint(e) {
  const [c, h, w] = net.spec.shape,
    r = pad.getBoundingClientRect();
  const x = clamp(Math.floor(((e.clientX - r.left) / r.width) * w), 0, w - 1),
    y = clamp(Math.floor(((e.clientY - r.top) / r.height) * h), 0, h - 1);
  const [a, b] = prevPixel || [x, y],
    n = Math.max(1, Math.abs(a - x), Math.abs(b - y));
  for (let i = 0; i <= n; i++)
    for (let k = 0; k < c; k++) {
      draft[
        k * w * h +
          Math.round(b + ((y - b) * i) / n) * w +
          Math.round(a + ((x - a) * i) / n)
      ] = 1;
    }
  prevPixel = [x, y];
  draftValues(draft);
}
pad.onpointerdown = (e) => {
  prevPixel = null;
  pad.setPointerCapture(e.pointerId);
  paint(e);
};
pad.onpointermove = (e) => {
  if (pad.hasPointerCapture(e.pointerId)) paint(e);
};
function loadModel(index, animate = true) {
  const model = examples[index],
    next = model.cnn ? newCNN(model) : build(model);
  const sample = model.sample || new Array(next.inputSize).fill(0);
  if (!model.cnn) forward(next, sample);
  selected = hover = null;
  chosen = index;
  net = next;
  inputs = sample.slice();
  $("models").value = index;
  $("slider").max = end();
  $("inspect").dataset.key = "";
  $("count").innerHTML =
    "<b>" +
    net.count.toLocaleString() +
    "</b> neurons <span>·</span> <b>" +
    (net.cnn ? net.connections : net.edges.length).toLocaleString() +
    (net.cnn ? "</b> paths" : "</b> connections");
  $("notice").hidden = true;
  if (!net.cnn && net.edges.length > 20000)
    notice(
      "Large graph. Select or hover over a neuron to see its exact connections.",
    );
  if (net.cnn) animate = false;
  progress = net.cnn || animate ? 0 : end();
  fields();
  resize();
  play(animate);
  if (net.cnn && net.spec.shape.length === 2) {
    if (net.spec.sample) runCNN(inputs);
    else openEditor();
  } else if (net.cnn)
    notice(
      net.spec.sample
        ? "CNN ready. Press Run for the sample or choose Upload image."
        : "CNN ready. Choose Upload image or click the input thumbnail to edit.",
    );
}
examples.forEach((m, i) => $("models").add(new Option(m.name, i)));
$("models").onchange = (e) => {
  try {
    loadModel(+e.target.value);
  } catch (err) {
    $("models").value = chosen;
    notice(err);
  }
};
$("load").onclick = () => $("file").click();
$("file").onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  try {
    if (/\.(?:pth|pt)$/i.test(file.name)) {
      await reviewCNN(file);
      return;
    }
    check(file.size < 32 * 1024 * 1024, "File exceeds 32 MiB.");
    let model = JSON.parse(await file.text());
    model.name = String(model.name || file.name);
    delete model.cnn;
    if (model.shape?.length === 2 && !model.state_dict) model.state_dict = {};
    if (model.state_dict) model = tensorModel(model);
    const i = examples.length;
    examples.push(model);
    $("models").add(new Option(model.name, i));
    try {
      loadModel(i);
    } catch (error) {
      examples.pop();
      $("models").remove(i);
      $("models").value = chosen;
      throw error;
    }
  } catch (err) {
    notice("Could not load model. " + err.message);
  }
};
function startViewer() {
  const demo = new URLSearchParams(location.search).get("model");
  const demos = { attention: "multihead_attention", normalization: "layernorm" };
  const index = demo && Object.hasOwn(demos, demo)
    ? examples.findIndex(m => m.plan?.layers[0]?.type === demos[demo]) : 0;
  loadModel(Math.max(0, index), false);
}
window.addEventListener("resize", resize);
