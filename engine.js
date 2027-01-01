// Every incoming link is used both for evaluation and for drawing.
function check(ok, message) {
  if (!ok) throw new Error(message);
}
const finite = (x) => Number.isFinite(x);
const sizeOf = (dims) => dims.reduce((a, b) => a * b, 1);
const positive = (x) => Number.isInteger(x) && x >= 1 && x <= 100000;
const acts = {
  linear: (x) => x,
  relu: (x) => Math.max(x, 0),
  sigmoid: (x) => 1 / (1 + Math.exp(-x)),
  tanh: Math.tanh,
  softmax: (x) => x,
};
function tensor(x, dims) {
  if (!dims.length) return finite(x);
  return (
    Array.isArray(x) &&
    x.length === dims[0] &&
    x.every((row) => tensor(row, dims.slice(1)))
  );
}
// Extensible operation registry for scalar graphs.
const operationRegistry = new Map();
function registerOperation(name, handler) {
  check(typeof name === "string" && name.length && !operationRegistry.has(name), "Invalid or duplicate operation " + name);
  check(typeof handler.build === "function" && typeof handler.reduce === "function", "Operation requires build and reduce");
  operationRegistry.set(name, Object.freeze({...handler}));
}
function getOperation(name) {
  const handler = operationRegistry.get(name);
  check(handler, "Unsupported layer " + name);
  return handler;
}
function weightedSum(v, values) {
  let z = v.bias;
  for (const {a,w} of v.incoming) z += values[a.layer.index][a.j] * w;
  return z;
}
function maximum(v, values) {
  let z = -Infinity;
  for (const {a,w} of v.incoming) z = Math.max(z, values[a.layer.index][a.j] * w);
  return z;
}
function buildDense(context) { const {s,prev,graph,column,link,op,act}=context; const {weight:w,bias:b}=s;
      const n = w?.length;
      check(
        positive(n) && tensor(w, [n, prev.nodes.length]),
        "Dense weights must be [outputs, inputs] at layer " +
          graph.length +
          ".",
      );
      check(
        b === undefined || tensor(b, [n]),
        "Wrong bias length at layer " + graph.length + ".",
      );
      const dst = column([n], op, act);
      dst.nodes.forEach((v, i) => {
        v.bias = b?.[i] ?? 0;
        w[i].forEach((x, j) => link(prev.nodes[j], v, x));
      });

}
function buildAdd(context) { const {s,prev,graph,column,link,op,act}=context; const {weight:w,bias:b}=s;
      const other = graph[s.from];
      check(
        Number.isInteger(s.from) &&
          other &&
          other !== prev &&
          other.dims.join() === prev.dims.join(),
        "Add requires a matching earlier source layer.",
      );
      column(prev.dims, op, act).nodes.forEach((v, i) => {
        link(prev.nodes[i], v, 1);
        link(other.nodes[i], v, 1);
      });

}
function buildSpatial(context, config) { const {s,prev,graph,column,link,op,act}=context; const {weight:w,bias:b}=s;
      check(prev.dims.length === 3, "Spatial operations need [C,H,W] input.");
      const [C, H, W] = prev.dims,
        conv = config.convolution;
      const O = conv ? w?.length : C;
      const kernel = conv
        ? [w?.[0]?.[0]?.length, w?.[0]?.[0]?.[0]?.length]
        : s.kernel;
      const stride = s.stride ?? (conv ? [1, 1] : kernel),
        pad = s.padding ?? [0, 0],
        dil = s.dilation ?? [1, 1];
      check(
        [kernel, stride, dil].every(
          (x) => Array.isArray(x) && x.length === 2 && x.every(positive),
        ) && positive(O),
        "Use positive pairs for spatial sizes.",
      );
      check(
        tensor(pad, [2]) &&
          pad.every((x) => Number.isInteger(x) && x >= 0 && x <= 10000),
        "Invalid padding.",
      );
      check(
        conv || (!pad.some(Boolean) && dil.every((d) => d === 1)),
        "Pool padding and dilation are unsupported.",
      );
      const [R, S] = kernel;
      if (conv)
        check(
          tensor(w, [O, C, R, S]) && (b === undefined || tensor(b, [O])),
          "Expected [out, in, height, width] kernels and one bias per output channel.",
        );
      const [oh, ow] = [H, W].map(
        (x, k) =>
          Math.floor(
            (x + 2 * pad[k] - dil[k] * (kernel[k] - 1) - 1) / stride[k],
          ) + 1,
      );
      check(positive(oh) && positive(ow), "Kernel is larger than its input.");
      check(
        O * oh * ow * R * S * (conv ? C : 1) <= 5e6,
        "Too many kernel applications for this viewer.",
      );
      const dst = column([O, oh, ow], op, act);
      for (let o = 0; o < O; o++)
        for (let y = 0; y < oh; y++)
          for (let x = 0; x < ow; x++) {
            const v = dst.nodes[(o * oh + y) * ow + x];
            v.bias = conv ? (b?.[o] ?? 0) : 0;
            for (let c = conv ? 0 : o; c < (conv ? C : o + 1); c++)
              for (let r = 0; r < R; r++)
                for (let k = 0; k < S; k++) {
                  const iy = y * stride[0] - pad[0] + r * dil[0],
                    ix = x * stride[1] - pad[1] + k * dil[1];
                  if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                    link(
                      prev.nodes[(c * H + iy) * W + ix],
                      v,
                      conv
                        ? w[o][c][r][k]
                        : config.weight(R,S),
                    );
                }
          }
}
registerOperation("dense", {build:buildDense, reduce:weightedSum});
registerOperation("add", {build:buildAdd, reduce:weightedSum});
registerOperation("conv2d", {build:c=>buildSpatial(c,{convolution:true}),reduce:weightedSum});
registerOperation("avgpool2d", {build:c=>buildSpatial(c,{convolution:false,weight:(r,s)=>1/(r*s)}),reduce:weightedSum});
registerOperation("maxpool2d", {build:c=>buildSpatial(c,{convolution:false,weight:()=>1}),reduce:maximum});

function build(spec) {
  const { shape, layers } = spec;
  check(
    Array.isArray(shape) &&
      [1, 3].includes(shape.length) &&
      shape.every(positive),
    "Input shape must be [features] or [channels, height, width].",
  );
  check(
    Array.isArray(layers) && layers.length > 0 && layers.length <= 512,
    "Choose a network with 1 to 512 layers.",
  );
  const graph = [],
    edges = [];
  let count = 0;
  function column(dims, op, activation = "linear") {
    const n = sizeOf(dims);
    count += n;
    check(
      count <= 50000,
      "Network exceeds 50,000 neurons. Use a smaller model.",
    );
    check(
      Object.hasOwn(acts, activation),
      "Unsupported activation " + activation,
    );
    const layer = { dims, op, activation, index: graph.length, nodes: [] };
    for (let j = 0; j < n; j++)
      layer.nodes.push({
        layer,
        j,
        incoming: [],
        outgoing: [],
        bias: 0,
        value: 0,
      });
    graph.push(layer);
    return layer;
  }
  function link(a, b, w) {
    if (w === 0) return;
    check(
      edges.length < 500000,
      "Network exceeds 500,000 nonzero connections.",
    );
    const edge = { a, b, w };
    a.outgoing.push(edge);
    b.incoming.push(edge);
    edges.push(edge);
  }
  column(shape, "input");
  for (const s of layers) {
    const prev = graph.at(-1),
      op = s.type,
      act = s.activation ?? "linear";
    getOperation(op).build({s,prev,graph,column,link,op,act});
  }
  const inputSize = graph[0].nodes.length;
  check(
    spec.sample == null || tensor(spec.sample, [inputSize]),
    "Sample must be a flat array matching the input size.",
  );
  check(
    spec.labels == null ||
      (Array.isArray(spec.labels) &&
        spec.labels.length === graph.at(-1).nodes.length &&
        spec.labels.every((x) => typeof x === "string")),
    "Supply one text label per output.",
  );
  return { spec, graph, edges, count, inputSize };
}
// Shared tensor trace: contiguous data with explicit shape, preserving backend precision.
function tensorValue(shape,data) {
 check(sizeOf(shape)===data.length,"Tensor shape mismatch");
 return {shape,data};
}
function executeTensorGraph(graph,input,step) {
 const trace=[tensorValue(graph[0].dims,input)];
 for(let i=1;i<graph.length;i++) {
   const layer=graph[i];
   trace.push(tensorValue(layer.dims,step(layer,trace.map(t=>t.data))));
 }
 return trace.map(t=>t.data);
}
function forward(net, inputs) {
  check(
    tensor(inputs, [net.inputSize]),
    "Expected " + net.inputSize + " finite numbers.",
  );
  // Stage the trace first so a bad input cannot corrupt an earlier run.
  const values = executeTensorGraph(net.graph, inputs.slice(), (layer, values) => {
    const act = layer.activation;
    const operation = layer.index ? getOperation(layer.op) : null;
    const out = layer.nodes.map((v) => {
      if (!layer.index) return inputs[v.j];
      const z = operation.reduce(v, values);
      check(finite(z), "Numerical overflow. Reduce the input magnitude.");
      return acts[act](z);
    });
    if (act === "softmax") {
      const peak = out.reduce((a, b) => Math.max(a, b), -Infinity);
      const sum = out.reduce((s, x) => s + Math.exp(x - peak), 0);
      out.forEach((x, i) => (out[i] = Math.exp(x - peak) / sum));
    }
    return out;
  });
  net.graph.forEach((layer, i) => {
    layer.peak = values[i].reduce((a, b) => Math.max(a, Math.abs(b)), 0);
    layer.nodes.forEach((v) => (v.value = values[i][v.j]));
  });
  net.peak = net.graph.reduce((p, l) => Math.max(p, l.peak), 0);
  return values;
}
