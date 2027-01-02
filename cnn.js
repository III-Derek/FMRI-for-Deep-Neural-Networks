// Model plans keep parameter names separate from the operations absent in a state_dict.
function planFor({ weights: w, manifest }, fileName) {
  const keys = [...w.keys()];
  const param = keys.filter(
    (k) => k.endsWith(".weight") && w.get(k).shape.length >= 2,
  );
  const first = w.get(param[0]);
  if (manifest) {
    check(
      manifest.version === 1 &&
        Array.isArray(manifest.layers) &&
        manifest.layers.length <= 256,
      "Unsupported FMRI architecture version.",
    );
    return { mode: "Saved architecture", plan: manifest };
  }
  const norm = normPlan(w);
  if (norm) return norm;
  const packed = keys.find(k => /(^|\.)in_proj_weight$/.test(k));
  if (packed) {
    const prefix = packed.slice(0, -"in_proj_weight".length);
    const key = prefix.replace(/\.$/, "");
    const E = w.get(packed).shape[1];
    const fields = ["in_proj_weight", "in_proj_bias", "out_proj.weight", "out_proj.bias"];
    check(positive(E) && keys.every(k => k.startsWith(prefix) && fields.includes(k.slice(prefix.length))),
      "For a larger network, include an fmri_json architecture or export one attention module.");
    return { mode: "PyTorch self-attention", plan: {
      shape: [4, E], layers: [{ type: "multihead_attention", key, causal: false }],
    } };
  }
  check(
    first?.shape.length === 4,
    "Expected a CNN with a Conv2d weight as the first trained layer.",
  );
  if (
    w.has("layer1.0.conv1.weight") &&
    w.has("layer4.0.conv2.weight") &&
    w.has("fc.weight")
  ) {
    const depths = [1, 2, 3, 4].map(
      (i) =>
        param.filter(
          (k) => k.startsWith("layer" + i + ".") && k.endsWith(".conv1.weight"),
        ).length,
    );
    const bottleneck = w.has("layer1.0.conv3.weight");
    const depth = depths.reduce((n, d) => n + d * (bottleneck ? 3 : 2), 2);
    check(
      [
        [18, 34],
        [50, 101],
      ][+bottleneck].includes(depth) &&
        first.shape[2] === 7 &&
        first.shape[3] === 7,
      "Unsupported ResNet variant. Provide an explicit architecture.",
    );
    const layers = [];
    const conv = (
      key,
      bn,
      stride,
      padding,
      activation = "relu",
      source = layers.length,
    ) =>
      layers.push({
        type: "conv2d",
        key,
        bn,
        stride,
        padding,
        activation,
        source,
      });
    conv("conv1", "bn1", 2, 3);
    layers.push({ type: "maxpool2d", kernel: 3, stride: 2, padding: 1 });
    depths.forEach((n, i) => {
      for (let j = 0; j < n; j++) {
        const p = "layer" + (i + 1) + "." + j + ".",
          stride = i > 0 && j === 0 ? 2 : 1;
        const src = layers.length;
        conv(
          p + "conv1",
          p + "bn1",
          bottleneck ? 1 : stride,
          bottleneck ? 0 : 1,
        );
        conv(
          p + "conv2",
          p + "bn2",
          bottleneck ? stride : 1,
          1,
          bottleneck ? "relu" : "linear",
        );
        if (bottleneck) conv(p + "conv3", p + "bn3", 1, 0, "linear");
        const main = layers.length;
        let shortcut = src;
        if (w.has(p + "downsample.0.weight")) {
          conv(
            p + "downsample.0",
            p + "downsample.1",
            stride,
            0,
            "linear",
            src,
          );
          shortcut = layers.length;
        }
        layers.push({
          type: "add",
          source: main,
          from: shortcut,
          activation: "relu",
        });
      }
    });
    layers.push({ type: "globalavg" }, { type: "dense", key: "fc" });
    return {
      mode: "TorchVision ResNet-" + depth + " template",
      plan: {
        shape: [first.shape[1], 224, 224],
        layers,
        normalization: first.shape[1] === 3 ? "imagenet" : "unit",
      },
    };
  }
  check(
    !param.some((k) =>
      /downsample|shortcut|branch|inception|\.skip\./i.test(k),
    ),
    "Unrecognized branching CNN. Use an explicit FMRI architecture.",
  );
  const rows = [];
  for (const k of keys) {
    if (!k.endsWith(".weight")) continue;
    const key = k.slice(0, -7),
      dims = w.get(k).shape;
    if (
      dims.length === 1 &&
      w.has(key + ".running_mean") &&
      rows.length &&
      !rows.at(-1).bn
    ) {
      rows.at(-1).bn = key;
    } else {
      check([2, 4].includes(dims.length), "Unsupported parameter: " + k);
      rows.push({
        type: dims.length === 4 ? "conv2d" : "dense",
        key,
        activation: "relu",
      });
    }
  }
  rows.at(-1).activation = "linear";
  const convs = rows.filter((r) => r.type === "conv2d");
  const dense = rows.find((r) => r.type === "dense");
  const channels = first.shape[1];
  // Rank a limited set of common configurations. Matching sizes cannot establish the architecture.
  let best = null;
  for (const side of channels === 1
    ? [28, 32, 8, 64, 224]
    : [32, 224, 64, 28, 8, 128]) {
    for (const same of [false, true]) {
      for (let n = 0; n <= Math.min(convs.length, 6); n++) {
        let a = side,
          b = side;
        for (let i = 0; i < convs.length; i++) {
          const [, , h, wid] = w.get(convs[i].key + ".weight").shape;
          a += 1 - h + (same ? 2 * Math.floor(h / 2) : 0);
          b += 1 - wid + (same ? 2 * Math.floor(wid / 2) : 0);
          if (i < n) {
            a = Math.floor(a / 2);
            b = Math.floor(b / 2);
          }
        }
        if (
          a < 1 ||
          b < 1 ||
          (dense &&
            a * b * w.get(convs.at(-1).key + ".weight").shape[0] !==
              w.get(dense.key + ".weight").shape[1])
        )
          continue;
        const score =
          Number(side === (channels === 1 ? 28 : 32)) * 6 +
          Number(n === convs.length) * 3 +
          Number(!same) +
          Number(side === 8 && channels === 1 && first.shape[0] === 4) * 10;
        if (!best || score > best.score) best = { side, same, n, score };
      }
    }
  }
  const { side, same, n } = best || {
    side: channels === 1 ? 28 : 32,
    same: false,
    n: 0,
  };
  const layers = [];
  rows.forEach((row, i) => {
    if (row.type === "conv2d") {
      row.stride = 1;
      row.padding = same
        ? Math.floor(w.get(row.key + ".weight").shape[2] / 2)
        : 0;
    }
    layers.push(row);
    if (i < n) layers.push({ type: "maxpool2d", kernel: 2, stride: 2 });
  });
  return {
    mode: "Suggested sequential CNN",
    plan: { shape: [channels, side, side], layers, normalization: "unit" },
  };
}

function compileCNN(weights, plan) {
  const { shape, layers } = plan;
  check(
    Array.isArray(shape) && shape.every(positive) && (
      (shape.length === 2 && shape.every(n => n <= 4096)) ||
      (shape.length === 3 && [1, 3].includes(shape[0]) &&
        shape[1] <= 1024 && shape[2] <= 1024)),
    "Use [tokens, features] up to 4096 × 4096 or a 1 or 3 channel image up to 1024 × 1024.",
  );
  check(
    Array.isArray(layers) && layers.length && layers.length <= 256,
    "Expected 1–256 operations.",
  );
  const used = new Set(),
    graph = [];
  const get = (key, optional = false) => {
    const t = weights.get(key);
    check(t || optional, "Missing parameter " + key);
    used.add(key);
    return t;
  };
  const pair = (x, min = 1) => {
    const a = Array.isArray(x) ? x : [x, x];
    check(
      a.length === 2 &&
        a.every((t) => Number.isInteger(t) && t >= min && t <= 4096),
      "Invalid stride, padding or kernel size.",
    );
    return a;
  };
  let count = 0,
    connections = 0;
  function col(dims, op, s = {}) {
    const n = sizeOf(dims);
    count += n;
    check(
      count <= 50000000 && dims.every(positive),
      "Invalid tensor dimensions or over 50 million activations.",
    );
    const activation = s.activation ?? "linear";
    check(
      typeof activation === "string" &&
        (activation !== "softmax" || dims.length === 1),
      "Softmax requires a vector.",
    );
    check(
      Object.hasOwn(acts, activation),
      "Unsupported activation " + activation,
    );
    const l = {
      index: graph.length,
      op,
      dims,
      nodes: { length: n },
      activation,
      key: s.key || op,
      parents: [],
      children: [],
      peak: 0,
    };
    graph.push(l);
    return l;
  }
  // Plans refer to logical outputs even when an operation emits intermediate stages.
  const outputs = [col(shape, "input")];
  for (const s of layers) {
    check(
      s &&
        typeof s.type === "string" &&
        (s.key === undefined || typeof s.key === "string") &&
        (s.bn === undefined || typeof s.bn === "string"),
      "Invalid layer or weight name.",
    );
    const op = s.type,
      p = outputs[s.source ?? outputs.length - 1];
    check(p && Number.isInteger(p.index), "Invalid input layer.");
    const [C, H, W] = p.dims;
    const start = graph.length;
    const { compileTensor } = getOperation(op);
    check(compileTensor, "Unsupported tensor operation " + op);
    const result = compileTensor({s, p, op, get, col, spatial, graph, outputs, pair, used,
      connect: n => connections += n});
    outputs.push(result);
    function spatial(O, [R, S]) {
      const [sy, sx] = pair(s.stride ?? (op === "conv2d" ? 1 : [R, S])),
        [dy, dx] = pair(s.dilation ?? 1),
        [py, px] = pair(s.padding ?? 0, 0);
      check(py < R * dy && px < S * dx, "Padding is too large.");
      const h = 1 + Math.floor((H + 2 * py - dy * (R - 1) - 1) / sy),
        w = 1 + Math.floor((W + 2 * px - dx * (S - 1) - 1) / sx);
      check(
        R * S * (op === "conv2d" ? Math.max(C, O) : 1) <= 1000000,
        "Kernel too large to inspect in the viewer.",
      );
      const dst = col([O, h, w], op, s);
      Object.assign(dst, { sy, sx, dy, dx, py, px, R, S });
      check(
        h * R + w * S <= 5000000 && h <= 4096 && w <= 4096,
        "Spatial layer too large.",
      );
      let ys = 0,
        xs = 0;
      for (let y = 0; y < h; y++)
        for (let r = 0; r < R; r++) {
          const v = y * sy + r * dy - py;
          if (v >= 0 && v < H) ys++;
        }
      for (let x = 0; x < w; x++)
        for (let r = 0; r < S; r++) {
          const v = x * sx + r * dx - px;
          if (v >= 0 && v < W) xs++;
        }
      connections += ys * xs * O * (op === "conv2d" ? C : 1);
      check(
        O * h * w * R * S * (op === "conv2d" ? C : 1) < 12e9,
        "Layer exceeds the browser compute limit.",
      );
      return dst;
    }
    for (let i = start; i < graph.length; i++) {
      const l = graph[i];
      l.parents.unshift(i === start ? p.index : i - 1);
      for (const parent of l.parents) graph[parent].children.push(i);
    }
    check(connections <= 15e9, "Model exceeds the browser compute limit.");
  }
  for (const k of weights.keys())
    check(used.has(k), "Unexpected tensor " + k + ". Check the architecture.");
  check(
    !plan.labels ||
      (Array.isArray(plan.labels) &&
        plan.labels.length === graph.at(-1).nodes.length &&
        plan.labels.every((x) => typeof x === "string")),
    "Expected one label per output.",
  );
  return { graph, count, inputSize: sizeOf(shape), connections };
}

// Execute in a worker. A single output channel is accumulated one filter coefficient at a time.
function inferCNN(graph, values) {
  return executeTensorGraph(graph, Float32Array.from(values), (l, results) => {
    const p = graph[l.parents[0]],
      a = results[p.index],
      b = results[l.parents[1]];
    const [O, h = 1, w = 1] = l.dims,
      [C, H, W] = p.dims;
    const out = new Float32Array(l.nodes.length);
    const { sy, sx, dy, dx, px, py, R, S, op, weight } = l;
    getOperation(op).forwardTensor({l,p,a,b,out});
    const fn = acts[l.activation];
    for (let j = 0; j < out.length; j++) {
      const bn = l.bn?.[Math.floor(j / (h * w))];
      out[j] = fn(bn ? out[j] * bn[0] + bn[1] : out[j]);
      check(finite(out[j]), "Non-finite output at " + l.key);
    }
    if (l.activation === "softmax") {
      const peak = out.reduce((a, b) => Math.max(a, b), -Infinity);
      const sum = out.reduce((s, x) => s + Math.exp(x - peak), 0);
      for (let j = 0; j < out.length; j++)
        out[j] = Math.exp(out[j] - peak) / sum;
    }
    return out;
  });
}

function compileWeighted(ctx, dense) {
 const {s,p,op,get,col,spatial,used}=ctx; const [C]=p.dims; let l;
       const weight = get(s.key + ".weight"),
        bias = get(s.key + ".bias", true)?.data;
      const [O, I, R, S] = weight.shape;
      check(!bias || bias.length === O, "Bias mismatch for " + s.key);
      if (dense) {
        check(
          weight.shape.length === 2 && I === p.nodes.length,
          s.key +
            " expects " +
            I +
            " features, but the preceding layer produces " +
            p.nodes.length +
            ". Check image size, pooling and padding.",
        );
        l = col([O], op, s);
        ctx.connect(O * I);
      } else {
        check(
          p.dims.length === 3 && weight.shape.length === 4 && I === C,
          "Channel mismatch at " +
            s.key +
            ". Grouped convolutions are unsupported.",
        );
        l = spatial(O, [R, S]);
      }
      l.weight = weight.data;
      l.bias = bias;
      if (s.bn) {
        const k = s.bn + ".",
          mean = get(k + "running_mean").data,
          variance = get(k + "running_var").data;
        const gamma = get(k + "weight").data,
          beta = get(k + "bias").data;
        check(
          [mean, variance, gamma, beta].every((v) => v.length === O) &&
            variance.every((x) => x >= 0),
          "Batch normalization shape mismatch.",
        );
        used.add(k + "num_batches_tracked");
        const eps = s.eps ?? 1e-5;
        check(finite(eps) && eps > 0, "Invalid batch normalization epsilon.");
        l.bn = Array.from(gamma, (g, i) => {
          const gain = g / Math.sqrt(variance[i] + eps);
          return [gain, beta[i] - mean[i] * gain];
        });
      }

 return l;
}
function compileAddTensor(ctx) {
 const {s,p,op,outputs,col}=ctx; let l;
       const q = outputs[s.from];
      check(
        q && q !== p && q.dims.join() === p.dims.join(),
        "Residual shapes do not match.",
      );
      l = col(p.dims, op, s);
      l.parents.push(q.index);
      ctx.connect(2 * p.nodes.length);

 return l;
}
function compilePoolTensor(ctx, global) {
 const {s,p,op,spatial,pair}=ctx; const [C,H,W]=p.dims;
       check(
        p.dims.length === 3 &&
          ["maxpool2d", "avgpool2d", "globalavg"].includes(op),
        "Unsupported operation " + op,
      );
      return spatial(C, global ? [H,W] : pair(s.kernel));

}
function denseTensor(ctx) { const {l,p,a,b,out}=ctx; const [O,h=1,w=1]=l.dims,[C,H,W]=p.dims; const {sy,sx,dy,dx,px,py,R,S,weight}=l;

      for (let o = 0; o < O; o++) {
        let sum = l.bias?.[o] ?? 0;
        for (let j = 0, k = o * a.length; j < a.length; j++)
          sum += a[j] * weight[k + j];
        out[o] = sum;
      }

}
function addTensor(ctx) { const {l,p,a,b,out}=ctx; const [O,h=1,w=1]=l.dims,[C,H,W]=p.dims; const {sy,sx,dy,dx,px,py,R,S,weight}=l;

      for (let j = 0; j < a.length; j++) out[j] = a[j] + b[j];

}
function convTensor(ctx) { const {l,p,a,b,out}=ctx; const [O,h=1,w=1]=l.dims,[C,H,W]=p.dims; const {sy,sx,dy,dx,px,py,R,S,weight}=l;

      const acc = new Float64Array(h * w);
      for (let o = 0; o < O; o++) {
        acc.fill(l.bias?.[o] ?? 0);
        for (let c = 0; c < C; c++)
          for (let r = 0; r < R; r++)
            for (let k = 0; k < S; k++) {
              const coef = weight[((o * C + c) * R + r) * S + k];
              if (coef === 0) continue;
              const y0 = Math.max(0, Math.ceil((py - r * dy) / sy)),
                y1 = Math.min(h, Math.ceil((H + py - r * dy) / sy));
              const x0 = Math.max(0, Math.ceil((px - k * dx) / sx)),
                x1 = Math.min(w, Math.ceil((W + px - k * dx) / sx));
              for (let y = y0; y < y1; y++) {
                let src =
                  (c * H + y * sy + r * dy - py) * W + x0 * sx + k * dx - px;
                for (let x = x0, j = y * w + x0; x < x1; x++, j++, src += sx)
                  acc[j] += a[src] * coef;
              }
            }
        out.set(acc, o * h * w);
      }

}
function poolTensor(ctx, max) { const {l,p,a,b,out}=ctx; const [O,h=1,w=1]=l.dims,[C,H,W]=p.dims; const {sy,sx,dy,dx,px,py,R,S,weight}=l;

      
      for (let c = 0; c < C; c++)
        for (let y = 0; y < h; y++)
          for (let x = 0; x < w; x++) {
            let v = max ? -Infinity : 0;
            for (let r = 0; r < R; r++)
              for (let k = 0; k < S; k++) {
                const iy = y * sy - py + r * dy,
                  ix = x * sx - px + k * dx;
                if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
                const term = a[(c * H + iy) * W + ix];
                v = max ? Math.max(v, term) : v + term;
              }
            out[(c * h + y) * w + x] = max ? v : v / (R * S);
          }

}
function attachTensorOperation(name, compileTensor, forwardTensor) {
 const existing=operationRegistry.get(name);
 operationRegistry.set(name,Object.freeze({...existing,compileTensor,forwardTensor}));
}
attachTensorOperation("dense",c=>compileWeighted(c,true),denseTensor);
attachTensorOperation("add",compileAddTensor,addTensor);
attachTensorOperation("conv2d",c=>compileWeighted(c,false),convTensor);
attachTensorOperation("avgpool2d",c=>compilePoolTensor(c,false),c=>poolTensor(c,false));
attachTensorOperation("maxpool2d",c=>compilePoolTensor(c,false),c=>poolTensor(c,true));
attachTensorOperation("globalavg",c=>compilePoolTensor(c,true),c=>poolTensor(c,false));
