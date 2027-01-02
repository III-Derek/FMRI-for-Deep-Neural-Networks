// Run with node --test test.mjs. No npm dependencies.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
const read = (name) => readFileSync(new URL(name, import.meta.url), "utf8");
const { build, forward } = new Function(
  read("engine.js") + ";return {build,forward}",
)();
const models = JSON.parse(read("models.json"));

test("exact topology for reference network", () => {
  const n = build(models[0]);
  assert.deepEqual(
    n.graph.map((c) => c.nodes.length),
    [3, 4, 4, 2],
  );
  assert.equal(n.count, 13);
  assert.equal(n.edges.length, 36);
  assert.equal(n.graph[2].nodes[0].incoming.length, 4);
  const a = forward(n, [0, 0, 0]),
    b = forward(n, [1, 1, 1]);
  assert.ok(a.at(-1)[0] > 0.95 && b.at(-1)[1] > 0.95);
  assert.equal(a[0][0], 0);
});

test("sparse dense layers, skip addition, stable softmax and input validation", () => {
  const net = build({
    shape: [2],
    layers: [
      {
        type: "dense",
        weight: [
          [2, 0],
          [0, -1],
        ],
        bias: [-1, 1],
        activation: "relu",
      },
      { type: "add", from: 0 },
      {
        type: "dense",
        weight: [
          [1000, 1],
          [999, 1],
        ],
        activation: "softmax",
      },
    ],
  });
  assert.equal(net.edges.length, 10);
  const a = forward(net, [2, 3]);
  assert.deepEqual(a[1], [3, 0]);
  assert.deepEqual(a[2], [5, 3]);
  assert.ok(Math.abs(a[3][0] - 1 / (1 + Math.exp(-5))) < 1e-12);
  assert.throws(() => forward(net, [1]));
  assert.throws(() => forward(net, [NaN, 1]));
  assert.throws(() =>
    build({ shape: [1], layers: [{ type: "dense", weight: [[1, 1]] }] }),
  );
});
test("convolution windows and pooling use their own sources", () => {
  const cnn = build({
    shape: [1, 3, 3],
    layers: [
      {
        type: "conv2d",
        weight: [
          [
            [
              [1, 2],
              [3, 4],
            ],
          ],
        ],
      },
      { type: "avgpool2d", kernel: [2, 2] },
    ],
  });
  const out = forward(cnn, [1, 2, 3, 4, 5, 6, 7, 8, 9]);
  assert.deepEqual(out[1], [37, 47, 67, 77]);
  assert.deepEqual(out[2], [57]);
  assert.deepEqual(
    cnn.graph[1].nodes[0].incoming.map((e) => e.a.j),
    [0, 1, 3, 4],
  );
  const m = build(models[2]);
  assert.equal(m.count, 270);
  assert.equal(m.edges.length, 2176);
  const scores = forward(m, models[2].sample).at(-1);
  assert.equal(scores.indexOf(Math.max(...scores)), 3);
});
test("invalid shape and unsupported operations are rejected", () => {
  for (const layers of [
    [{ type: "lstm" }],
    [{ type: "add", from: 0 }],
    [{ type: "dense", weight: [[1]], activation: "unsupported" }],
  ]) {
    assert.throws(() => build({ shape: [1], layers }));
  }
});
if (process.env.PYTORCH_TEST)
  test("compare every layer to PyTorch CPU in double precision", () => {
    const reference = JSON.parse(
      execFileSync("python", [
        "-c",
        `
import json,torch
import torch.nn.functional as F
from export_model import convert
results=[]
for spec in json.load(open('models.json')):
 t=lambda x:torch.tensor(x,dtype=torch.float64)
 x=t(spec['sample']).reshape(1,*spec['shape'])
 layers=[x.flatten().tolist()]
 for s in spec['layers']:
  if s['type']=='conv2d':
   x=F.conv2d(x,t(s['weight']),t(s['bias']),s['stride'],s['padding'],s['dilation'])
  elif s['type']=='dense':
   x=F.linear(x.flatten(1),t(s['weight']),t(s['bias']))
  else:
   x=F.max_pool2d(x,s['kernel'],s['stride'])
  if 'activation' in s:
   x=torch.softmax(x,1) if s['activation']=='softmax' else getattr(torch,s['activation'])(x)
  layers.append(x.flatten().tolist())
 results.append(layers)
print(json.dumps(results))
`,
      ]),
    );
    models.forEach((spec, i) =>
      forward(build(spec), spec.sample).forEach((layer, j) => {
        assert.equal(layer.length, reference[i][j].length);
        layer.forEach((v, k) =>
          assert.ok(Math.abs(v - reference[i][j][k]) < 1e-10),
        );
      }),
    );
  });

test("custom operation registration",()=>{const {build,forward,registerOperation}=new Function(read("engine.js")+";return {build,forward,registerOperation}")();registerOperation("identity_test",{build:({prev,column,link,op,act})=>column(prev.dims,op,act).nodes.forEach((v,i)=>link(prev.nodes[i],v,1)),reduce:(v,values)=>values[v.incoming[0].a.layer.index][v.j]});assert.deepEqual(forward(build({shape:[2],layers:[{type:"identity_test"}]}),[2,-3])[1],[2,-3]);});

function kernelView(net) {
  return new Function("net", `
    let scale = 1, selected = null, hover = null;
    ${read("kernels.js")}
    return { kernelBank, kernelHit };
  `)(net);
}

test("Digit CNN kernel circles line up with maps and inspect the stored weights", () => {
  const net = build(models[2]);
  const [input, layer] = net.graph;
  Object.assign(input, { x: 0, width: 80 });
  Object.assign(layer, { x: 400, width: 80 });
  layer.nodes.forEach((v) => { v.y = (Math.floor(v.j / 36) - 1.5) * 110; });
  const { kernelBank, kernelHit } = kernelView(net);
  assert.equal(kernelBank(input), null);
  const bank = kernelBank(layer);
  assert.equal(bank.slices.length, 4);
  for (const slice of bank.slices) {
    assert.equal(slice.y, layer.nodes[36 * slice.n].y);
    const weights = models[2].layers[0].weight[slice.n][0];
    weights.forEach((row, i) => row.forEach((value, j) => {
      const hit = kernelHit(layer, slice.x + (j - 1) * bank.pitch,
        slice.y + (i - 1) * bank.pitch);
      assert.deepEqual([hit.kernel.filter, hit.row, hit.col, hit.value],
        [slice.n + 1, i, j, value]);
    }));
    assert.equal(kernelHit(layer, slice.x + bank.pitch / 2, slice.y), null);
  }
  layer.x += 200;
  assert.equal(kernelBank(layer).x, bank.x + 100);
});

test("checkpoint kernels use the actual input channels and row-major weights", () => {
  const layer = {
    op: "conv2d", index: 2, parents: [0], x: 600, width: 80,
    dims: [8, 6, 6], R: 2, S: 3, weight: Float32Array.from({length: 144}, (_, i) => i - 50),
  };
  const net = { cnn: true, graph: [
    { dims: [3, 7, 8] }, { x: 200, width: 80, dims: [8, 6, 6] }, layer,
  ] };
  const { kernelBank, kernelHit } = kernelView(net);
  const k = kernelBank(layer);
  assert.equal(k.weights, layer.weight);
  assert.equal(k.slices.length, 16);
  const s = k.slices[4];
  const hit = kernelHit(layer, s.x + k.pitch, s.y + k.pitch / 2);
  assert.deepEqual([hit.kernel.filter, hit.kernel.channel, hit.row, hit.col, hit.value],
    [2, 2, 1, 2, -21]);
});

const attentionRuntime = new Function(
  ["engine.js", "cnn.js", "attention.js", "normalization.js", "attention-view.js", "spatial.js"]
    .map(read).join("\n") + `
    let net;
    return { tensorModel, planFor, compileCNN, inferCNN, adjacentCNN,
      useGraph: graph => net = {graph} };
  `,
)();
function exampleAttention() {
  return attentionRuntime.tensorModel(JSON.parse(read("attention-example.json")));
}

test("attention partitions heads and keeps query softmax stable under large logits", () => {
  const { weights, plan, sample } = exampleAttention();
  const { compileCNN, inferCNN } = attentionRuntime;
  const { graph, count } = compileCNN(weights, plan);
  assert.equal(count, 128);
  const trace = inferCNN(graph, sample);
  assert.deepEqual(graph.map(l => l.op), ["input", "mha_qkv", "mha_scores", "mha_mix", "multihead_attention"]);
  // Token one matches token three in head one and token two in head two.
  assert.ok(trace[2][2] > trace[2][1]);
  assert.ok(trace[2][17] > trace[2][18]);
  const scores = inferCNN(graph, sample.map(x => 1000 * x))[2];
  for (let i = 0; i < scores.length; i += 4)
    assert.ok(Math.abs(scores.slice(i, i + 4).reduce((a,b) => a+b, 0) - 1) < 1e-6);
});

test("causal attention excludes future tokens and links agree in both directions", () => {
  const { weights, plan, sample } = exampleAttention();
  const { compileCNN, inferCNN, useGraph, adjacentCNN } = attentionRuntime;
  plan.layers[0].causal = true;
  const { graph } = compileCNN(weights, plan);
  const trace = inferCNN(graph, sample);
  assert.deepEqual([...trace[2].slice(0, 4)], [1, 0, 0, 0]);
  const changed = inferCNN(graph, sample.map((x, i) => i < 12 ? x : -5));
  assert.deepEqual(changed.at(-1).slice(0, 12), trace.at(-1).slice(0, 12));
  useGraph(graph);
  const incoming = [], outgoing = [];
  for (const l of graph) for (let j = 0; j < l.nodes.length; j++) {
    adjacentCNN(l, j, true, (src, i, w) => incoming.push([src.index, i, l.index, j, w]));
    adjacentCNN(l, j, false, (dst, i, w) => outgoing.push([l.index, j, dst.index, i, w]));
  }
  assert.deepEqual(incoming.sort(), outgoing.sort());
});

test("attention import requires valid heads, dimensions, and bounded trace size", () => {
  const { weights, plan } = exampleAttention();
  const { compileCNN, planFor } = attentionRuntime;
  const raw = planFor({ weights }).plan;
  assert.throws(() => compileCNN(weights, raw), /Head count/);
  raw.layers[0].num_heads = 3;
  assert.throws(() => compileCNN(weights, raw), /divisor/);
  raw.layers[0].num_heads = 4;
  raw.shape[0] = 4096;
  assert.throws(() => compileCNN(weights, raw), /50 million/);
  weights.get("out_proj.weight").shape = [2, 8];
  assert.throws(() => compileCNN(weights, plan), /out_proj.weight/);
});

test("LayerNorm centers each token while RMSNorm preserves constant rows", () => {
  const { tensorModel, compileCNN, inferCNN } = attentionRuntime;
  const { plan, weights, sample } = tensorModel(JSON.parse(read("normalization-example.json")));
  const { graph } = compileCNN(weights, plan);
  const [, ln, rms] = inferCNN(graph, sample);
  assert.deepEqual(ln.slice(0, 4), ln.slice(4, 8));
  assert.notDeepEqual(rms.slice(0, 4), rms.slice(4, 8));
  assert.deepEqual([...ln.slice(8, 12)], [0, 0, 0, 0]);
  assert.ok(Math.abs(rms[8] - 1) < 2e-6);
  assert.deepEqual(ln.slice(12), rms.slice(12));
  for (const layer of inferCNN(graph, sample.map(() => 0)))
    assert.ok(layer.every(x => x === 0));
});

test("scalar normalization supports affine parameters, activation and stable variance", () => {
  const { build, forward } = new Function(
    ["engine.js", "cnn.js", "normalization.js"].map(read).join("\n") + ";return {build,forward}",
  )();
  const m = build({shape: [2], layers: [
    { type: "layernorm", weight: [3, 2], bias: [1, -1], eps: 3, activation: "relu" },
    { type: "rmsnorm", weight: [2, -1], eps: 1 },
  ]});
  const trace = forward(m, [1e10 + 1, 1e10 - 1]);
  assert.deepEqual(trace[1], [2.5, 0]);
  assert.equal(trace[2][0], 5 / Math.sqrt(4.125));
  assert.equal(m.graph[1].nodes[0].incoming.length, 2);
});

test("normalization rejects invalid parameters and scopes dependencies to each row", () => {
  const { compileCNN, inferCNN, adjacentCNN, useGraph, planFor } = attentionRuntime;
  const weights = new Map([["weight", {shape: [3], data: new Float32Array([1,2,3])}]]);
  const plan = planFor({weights}).plan;
  assert.equal(plan.layers[0].type, "choose_norm");
  plan.layers[0].type = "rmsnorm";
  const { graph } = compileCNN(weights, plan);
  useGraph(graph);
  const indices = [];
  adjacentCNN(graph[1], 4, true, (_, k) => indices.push(k));
  assert.deepEqual(indices, [3,4,5]);
  const out = inferCNN(graph, Array(12).fill(2))[1];
  assert.ok(Math.abs(out[5] - 3) < 1e-6);
  for (const bad of [{eps:0}, {eps:-1}, {eps:Infinity}, {bias:[0,0,0]},
    {normalized_shape:[2,3]}, {weight:[1,2]}, {normalized_shape:[]}, {key:"missing"}])
    assert.throws(() => compileCNN(new Map(), {shape:[4,3], layers:[{type:"rmsnorm", ...bad}]}));
});
