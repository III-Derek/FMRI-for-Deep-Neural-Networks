// LayerNorm and RMSNorm share contiguous groups over trailing dimensions.
// The tensor runner computes statistics once per group. The inspector can
// recompute just the selected group without storing extra activation buffers.
const normNames = { layernorm: "LayerNorm", rmsnorm: "RMSNorm" };
function normDefaultEps(op) {
  return op === "layernorm" ? 1e-5 : 2 ** -23;
}

function normConfig(s, dims, get) {
  const centered = s.type === "layernorm";
  const requested = s.normalized_shape ?? dims.at(-1);
  const shape = Array.isArray(requested) ? requested : [requested];
  check(shape.length && shape.length <= dims.length && shape.every(positive) &&
    shape.every((n, i) => n === dims[dims.length - shape.length + i]),
    "normalized_shape must match the trailing dimensions of [" + dims.join(", ") + "].");
  const size = sizeOf(shape);
  const eps = s.eps ?? normDefaultEps(s.type);
  check(finite(eps) && eps > 0, "Normalization epsilon must be positive and finite.");
  check(s.bn === undefined, "BatchNorm cannot be fused into a normalization layer.");
  check(!s.key || get, "Named normalization parameters require a state_dict.");
  function parameter(name) {
    const path = s.key ? s.key + "." + name : name;
    const saved = get?.(path, true);
    const inline = s[name];
    if (inline !== undefined) {
      check(!saved && tensor(inline, shape),
        "Supply " + path + " once with shape [" + shape.join(", ") + "].");
      return inline.flat(shape.length - 1);
    }
    if (saved) {
      check(saved.shape.join() === shape.join() && saved.data.length === size,
        path + " must have shape [" + shape.join(", ") + "].");
      return saved.data;
    }
  }
  const weight = parameter("weight"), bias = parameter("bias");
  check(centered || !bias, "RMSNorm uses scale only. Remove the bias.");
  check(!s.key || weight, "Missing parameter " + s.key + ".weight");
  return { centered, shape, size, eps, weight, bias };
}

function normStats(norm, values, start) {
  const end = start + norm.size;
  let mean = 0;
  if (norm.centered) {
    for (let j = start; j < end; j++) mean += values[j];
    mean /= norm.size;
  }
  // Use centered differences to avoid cancellation at large offsets.
  let moment = 0;
  for (let j = start; j < end; j++) {
    const diff = values[j] - mean;
    moment += diff * diff;
  }
  moment /= norm.size;
  const divisor = Math.sqrt(moment + norm.eps);
  check(finite(divisor), "Non-finite normalization statistics.");
  return { mean, moment, divisor };
}

function normValue(norm, stats, input, i) {
  return (input - stats.mean) / stats.divisor * (norm.weight?.[i] ?? 1)
    + (norm.bias?.[i] ?? 0);
}

function compileNorm({ s, p, op, get, col, connect }) {
  const norm = normConfig(s, p.dims, get);
  const layer = col(p.dims, op, s);
  layer.norm = norm;
  layer.key = s.key || normNames[op];
  connect(p.nodes.length * norm.size);
  return layer;
}

function forwardNorm({ l, a, out }) {
  const { norm } = l;
  for (let start = 0; start < a.length; start += norm.size) {
    const stats = normStats(norm, a, start);
    for (let i = 0; i < norm.size; i++)
      out[start + i] = normValue(norm, stats, a[start + i], i);
  }
}

function buildNorm({ s, prev, op, act, column, link }) {
  const layer = column(prev.dims, op, act);
  const norm = layer.norm = normConfig(s, prev.dims);
  for (const node of layer.nodes) {
    const start = node.j - node.j % norm.size;
    for (let i = 0; i < norm.size; i++)
      link(prev.nodes[start + i], node, null);
  }
}

function reduceNorm(node, trace) {
  const { norm, index } = node.layer;
  const a = trace[index - 1], i = node.j % norm.size;
  return normValue(norm, normStats(norm, a, node.j - i), a[node.j], i);
}

for (const op of Object.keys(normNames)) {
  registerOperation(op, {build: buildNorm, reduce: reduceNorm});
  attachTensorOperation(op, compileNorm, forwardNorm);
}

// A plain vector state_dict has no record of its operation or epsilon.
// A bias distinguishes LayerNorm from RMSNorm, but scale alone is ambiguous.
function normPlan(weights) {
  const keys = [...weights.keys()];
  const weight = keys.find(k => /(^|\.)weight$/.test(k));
  if (!weight || weights.get(weight).shape.length !== 1) return null;
  const prefix = weight.slice(0, -"weight".length);
  const bias = prefix + "bias";
  if (keys.some(k => k !== weight && k !== bias)) return null;
  const shape = weights.get(weight).shape;
  const type = weights.has(bias) ? "layernorm" : "choose_norm";
  const layer = { type, key: prefix.replace(/\.$/, ""), normalized_shape: shape };
  return {mode: "Normalization weights", plan: {shape: [4, shape[0]], layers: [layer]}};
}
