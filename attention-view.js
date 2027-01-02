// Browser adapter for portable tensor JSON. Use the same compiler as checkpoints.
function tensorModel(spec) {
  const { name, shape, layers, sample, labels, state_dict } = spec;
  check(Array.isArray(shape) && (shape.length === 2 || shape.length === 3) &&
    shape.every(positive), "Expected a token matrix or image shape.");
  check(state_dict && typeof state_dict === "object", "Include the model's state_dict.");
  const weights = new Map();
  for (const [key, value] of Object.entries(state_dict)) {
    const dims = [];
    let row = value;
    while (Array.isArray(row) && dims.length < 4) {
      dims.push(row.length);
      row = row[0];
    }
    check(dims.length && dims.every(positive) && tensor(value, dims), "Invalid tensor " + key);
    weights.set(key, { shape: dims, data: Float32Array.from(value.flat(3)) });
  }
  check(sample == null || tensor(sample, [sizeOf(shape)]), "Check the sample length and values.");
  const plan = { shape, layers, labels, normalization: spec.normalization || "unit" };
  if (shape.length === 3) normalization(plan);
  return { name, shape, sample, labels, plan, weights, cnn: true };
}

function attentionCaption(l) {
  const { H, D, T, E, causal } = l.attention;
  switch (l.op) {
    case "mha_qkv": return "Q, K, V · " + T + " × " + E;
    case "mha_scores": return H + (H === 1 ? " head" : " heads") + (causal ? " · causal" : " · query × key");
    case "mha_mix": return "A × V · " + D + " per head";
    case "multihead_attention": return "Concat + linear · " + l.dims.join(" × ");
  }
}

// Labels share the feature-map grid transform, so hit tests and zoom stay in sync.
function drawHeadLabels(l) {
  if (!l.attention || l.op === "multihead_attention") return;
  const size = Math.min(14 / scale, 15, l.gutter * l.pitch * 0.7);
  if (size * scale < 7) return;
  for (let i = 0; i < l.dims[0]; i++) {
    const [x, y] = gridAt(l, i * l.rows * l.across);
    const name = l.op === "mha_qkv" ? ["Query", "Key", "Value"][i] : "Head " + (i + 1);
    textAt(name, l.ox + (x + l.across / 2) * l.pitch,
      l.oy + y * l.pitch - Math.min(14, l.gutter * l.pitch / 2), size, "#526c8d", 600);
  }
}

// Display the operands of a selected score, rather than inventing fixed weights
// for a dot product or drawing the entire softmax denominator on every click.
function adjacentAttention(a, b, j, incoming, emit) {
  const { T, E, D, causal, image } = b.attention;
  const input = (t, e) => image ? e * T + t : t * E + e;
  const head = (t, e) => (Math.floor(e / D) * T + t) * D + e % D;
  if (b.op === "mha_qkv" || b.op === "multihead_attention") {
    const first = b.op === "mha_qkv";
    // At either end of the block, the external tensor can be CHW or token-major.
    const flat = first ? !incoming : incoming;
    const t = flat && image ? j % T : Math.floor(j / (flat || first ? E : D)) % T;
    const e = flat ? (image ? Math.floor(j / T) : j % E)
      : Math.floor(j / (T * (first ? E : D))) * (first ? E : D) + j % (first ? E : D);
    if (incoming) {
      for (let i = 0; i < E; i++)
        emit(first ? input(t, i) : head(t, i), b.weight[e * E + i]);
    } else {
      for (let o = 0; o < (first ? 3 : 1) * E; o++)
        emit(first ? (Math.floor(o / E) * T + t) * E + o % E : input(t, o),
          b.weight[o * E + e]);
    }
    return;
  }
  if (b.op === "mha_scores") {
    if (incoming) {
      const h = Math.floor(j / (T * T)), q = Math.floor(j / T) % T, k = j % T;
      if (causal && k > q) return;
      for (let d = h * D; d < (h + 1) * D; d++) {
        emit(q * E + d, null);
        emit((T + k) * E + d, null);
      }
    } else {
      const part = Math.floor(j / (T * E)), t = Math.floor(j / E) % T;
      const h = Math.floor((j % E) / D);
      if (part === 2) return;
      for (let i = 0; i < T; i++) {
        const q = part === 0 ? t : i, k = part === 0 ? i : t;
        if (!causal || k <= q) emit((h * T + q) * T + k, null);
      }
    }
    return;
  }
  const scores = a.op === "mha_scores";
  if (incoming) {
    const h = Math.floor(j / (T * D)), q = Math.floor(j / D) % T;
    for (let k = 0; k < (causal ? q + 1 : T); k++)
      emit(scores ? (h * T + q) * T + k : (2 * T + k) * E + h * D + j % D, null);
  } else if (scores) {
    const row = Math.floor(j / T);
    if (causal && j % T > row % T) return;
    for (let d = 0; d < D; d++) emit(row * D + d, null);
  } else if (j >= 2 * T * E) {
    const h = Math.floor(j % E / D), k = Math.floor(j / E) % T;
    for (let q = causal ? k : 0; q < T; q++) emit((h * T + q) * D + j % D, null);
  }
}

function inspectAttention(v, line, panel, ready) {
  const { layer: l, j } = v;
  const { T, E, D, causal, image, name } = l.attention;
  line("Module", name);
  if (l.op === "mha_scores") {
    const row = Math.floor(j / T), q = row % T, k = j % T;
    line("Head", Math.floor(row / T) + 1);
    line("Query → key", (q + 1) + " → " + (k + 1));
    line("Probability", ready ? fmt(v.value) : "Pending");
    if (causal && k > q) line("Mask", "Future token");
    if (!ready) return;
    const keys = Array.from({length: T}, (_, i) => i);
    if (T > 8) keys.sort((a, b) => l.values[row * T + b] - l.values[row * T + a]);
    const heading = document.createElement("strong");
    heading.textContent = (T > 8 ? "Top 8 keys" : "Key weights") + " · query " + (q + 1);
    panel.append(heading);
    for (const i of keys.slice(0, 8)) {
      const value = l.values[row * T + i];
      const button = document.createElement("button");
      button.className = "attention-key";
      button.setAttribute("aria-pressed", String(i === k));
      button.setAttribute("aria-label", "Key " + (i + 1) + ", " + fmt(value));
      const bar = document.createElement("span");
      bar.style.setProperty("--amount", 100 * value + "%");
      button.append("K" + (i + 1), bar, (100 * value).toFixed(1) + "%");
      button.onclick = () => {
        const target = point(l, row * T + i);
        selected = cnnHit(target.x, target.y);
        draw();
      };
      panel.append(button);
    }
    return;
  }
  line("Activation", ready ? fmt(v.value) : "Pending");
  if (l.op === "mha_qkv") {
    line("Projection", ["Query", "Key", "Value"][Math.floor(j / (T * E))]);
    line("Head", Math.floor(j % E / D) + 1);
    line("Token, feature", [Math.floor(j / E) % T + 1, j % D + 1].join(", "));
    line("Bias", fmt(l.bias?.[Math.floor(j / (T * E)) * E + j % E] ?? 0));
  } else if (l.op === "mha_mix") {
    line("Head", Math.floor(j / (T * D)) + 1);
    line("Token, feature", [Math.floor(j / D) % T + 1, j % D + 1].join(", "));
  } else {
    const e = image ? Math.floor(j / T) : j % E;
    line("Token, feature", [(image ? j % T : Math.floor(j / E)) + 1, e + 1].join(", "));
    line("Bias", fmt(l.bias?.[e] ?? 0));
  }
}

// Preserve the individual Q, K, V and per-head routes when the groups fit in
// one column. A wide model uses the usual layer-level arrows at overview scale.
function drawAttentionPaths(a, l, x1, x2) {
  const { H } = l.attention;
  if (H > 4) return false;
  const values = a.op === "mha_qkv" && l.op === "mha_mix";
  if (!values && a.index !== l.index - 1) return false;
  const center = (layer, i) =>
    layer.oy + (i * (layer.rows + layer.gutter) + layer.rows / 2) * layer.pitch;
  const mid = (x1 + x2) / 2, size = Math.min(10, 5 / scale);
  function path(y1, y2) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    if (values) {
      const lane = 234;
      ctx.bezierCurveTo(x1 + 44, y1, x1 + 32, lane, x1 + 86, lane);
      ctx.lineTo(x2 - 96, lane);
      ctx.bezierCurveTo(x2 - 44, lane, x2 - 65, y2, x2, y2);
    } else ctx.bezierCurveTo(mid, y1, mid, y2, x2, y2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x2 - size, y2 - size / 2);
    ctx.lineTo(x2, y2);
    ctx.lineTo(x2 - size, y2 + size / 2);
    ctx.stroke();
    const t = progress - l.index + 1;
    if (!values && t > 0 && t < 1) {
      const u = 1 - t;
      disc(x1 * u ** 3 + 3 * mid * u * t + x2 * t ** 3,
        y1 + (y2 - y1) * t * t * (3 - 2 * t), 3 / scale, "#1764ee");
    }
  }
  if (l.op === "mha_qkv") {
    for (let i = 0; i < 3; i++) path(0, center(l, i));
  } else for (let i = 0; i < H; i++) {
    if (l.op === "mha_scores") {
      path(center(a, 0), center(l, i) - 5);
      path(center(a, 1), center(l, i) + 5);
    } else if (values) path(center(a, 2), center(l, i) + 5);
    else if (l.op === "mha_mix") path(center(a, i), center(l, i) - 5);
    else path(center(a, i), 0);
  }
  return true;
}
