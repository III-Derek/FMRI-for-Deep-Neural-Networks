// One logical self-attention operation expands into four inspectable trace entries.
// Sequences are [tokens, embedding]. Images keep CHW storage at both boundaries.
function compileAttention({ s, p, get, col, connect }) {
  const image = p.dims.length === 3;
  check(image || p.dims.length === 2, "Attention needs token embeddings or a feature map.");
  const [T, E] = image ? [p.dims[1] * p.dims[2], p.dims[0]] : p.dims;
  const H = s.num_heads;
  check(positive(H) && E % H === 0, "Head count must be a positive divisor of embedding width " + E + ".");
  check(T <= 4096 && E <= 4096, "Attention supports at most 4,096 tokens and 4,096 features.");
  check(s.causal === undefined || typeof s.causal === "boolean", "Use true or false for causal attention.");
  check(!s.bn, "Batch normalization cannot be fused into attention.");
  const D = E / H, causal = s.causal ?? false;
  const pairs = causal ? T * (T + 1) / 2 : T * T;
  const work = 4 * T * E * E + 2 * E * pairs;
  check(work < 12e9, "Attention exceeds the browser compute limit. Reduce the token count.");
  connect(work);

  const prefix = s.key ? s.key + "." : "";
  function param(name, dims, optional = false) {
    const t = get(prefix + name, optional);
    if (!t) return;
    check(t.shape.join() === dims.join() && t.data.length === sizeOf(dims),
      prefix + name + " must have shape [" + dims.join(", ") + "].");
    return t.data;
  }
  const attention = { T, E, H, D, causal, image, name: s.key || "Self-attention" };
  function stage(dims, op, key, activation) {
    const l = col(dims, op, {key, activation});
    l.attention = attention;
    return l;
  }
  const qkv = stage([3, T, E], "mha_qkv", "Projections");
  qkv.weight = param("in_proj_weight", [3 * E, E]);
  qkv.bias = param("in_proj_bias", [3 * E], true);
  stage([H, T, T], "mha_scores", "Attention");
  const mix = stage([H, T, D], "mha_mix", "Head outputs");
  mix.parents.push(qkv.index); // V also feeds the weighted sum directly.
  const out = stage(p.dims, "multihead_attention", "Output projection", s.activation);
  out.weight = param("out_proj.weight", [E, E]);
  out.bias = param("out_proj.bias", [E], true);
  return out;
}

function projectQKV({ l, a, out }) {
  const { T, E, image } = l.attention;
  for (let t = 0; t < T; t++)
    for (let o = 0; o < 3 * E; o++) {
      let sum = l.bias?.[o] ?? 0;
      for (let e = 0; e < E; e++)
        sum += l.weight[o * E + e] * a[image ? e * T + t : t * E + e];
      out[(Math.floor(o / E) * T + t) * E + o % E] = sum;
    }
}

function attentionScores({ l, a, out }) {
  const { T, E, H, D, causal } = l.attention;
  const scale = 1 / Math.sqrt(D);
  for (let h = 0; h < H; h++)
    for (let q = 0; q < T; q++) {
      const row = (h * T + q) * T, end = causal ? q + 1 : T;
      const qi = q * E + h * D;
      let peak = -Infinity;
      for (let k = 0; k < end; k++) {
        const ki = (T + k) * E + h * D;
        let dot = 0;
        for (let d = 0; d < D; d++) dot += a[qi + d] * a[ki + d];
        out[row + k] = dot * scale;
        peak = Math.max(peak, out[row + k]);
      }
      // Normalize over keys within this query and head. Masked entries stay zero.
      let sum = 0;
      for (let k = 0; k < end; k++)
        sum += out[row + k] = Math.exp(out[row + k] - peak);
      for (let k = 0; k < end; k++) out[row + k] /= sum;
    }
}

function mixValues({ l, a, b, out }) {
  const { T, E, H, D, causal } = l.attention;
  for (let h = 0; h < H; h++)
    for (let q = 0; q < T; q++)
      for (let d = 0; d < D; d++) {
        let sum = 0;
        for (let k = 0; k < (causal ? q + 1 : T); k++)
          sum += a[(h * T + q) * T + k] * b[(2 * T + k) * E + h * D + d];
        out[(h * T + q) * D + d] = sum;
      }
}

function projectHeads({ l, a, out }) {
  const { T, E, D, image } = l.attention;
  for (let t = 0; t < T; t++)
    for (let o = 0; o < E; o++) {
      let sum = l.bias?.[o] ?? 0;
      for (let e = 0; e < E; e++)
        sum += l.weight[o * E + e] * a[(Math.floor(e / D) * T + t) * D + e % D];
      out[image ? o * T + t : t * E + o] = sum;
    }
}

attachTensorOperation("mha_qkv", null, projectQKV);
attachTensorOperation("mha_scores", null, attentionScores);
attachTensorOperation("mha_mix", null, mixValues);
attachTensorOperation("multihead_attention", compileAttention, projectHeads);
