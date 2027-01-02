let pending, job;
function newCNN(model) {
  const compiled = compileCNN(model.weights, model.plan);
  return { ...compiled, spec: model, cnn: true, ready: false };
}
function cell(row, text, tag = "td") {
  const td = document.createElement(tag);
  if (text instanceof Node) td.append(text);
  else td.textContent = text;
  row.append(td);
  return td;
}
function pick(options, current, handle) {
  const menu = document.createElement("select");
  for (const [k, v] of Object.entries(options)) menu.add(new Option(v, k));
  menu.value = current;
  menu.onchange = () => handle(menu.value);
  return menu;
}
function renderReview() {
  const { plan, weights, mode } = pending;
  const editable = mode === "Suggested sequential CNN";
  const table = $("layerTable");
  table.replaceChildren();
  const head = table.insertRow();
  for (const label of editable
    ? ["Layer / weights", "Stride", "Padding", "Activation", "Pool after"]
    : mode === "Normalization weights" ? ["Operation", "Features", "Epsilon"]
    : pending.sequence ? ["Operation", "Dimensions", "Mode"]
    : ["Operation", "Weights or kernel", "Activation"])
    cell(head, label, "th");

  for (const [i, s] of plan.layers.entries()) {
    if (editable && !s.key) continue;
    const row = table.insertRow();
    if (Object.hasOwn(normNames, s.type) || s.type === "choose_norm") {
      reviewNorm(row, s, pending);
      continue;
    }
    if (s.type === "multihead_attention") {
      cell(row, s.key || "Self-attention");
      cell(row, s.num_heads ? s.num_heads + " heads" : "Set heads above");
      cell(row, s.causal ? "Causal" : "Full attention");
      continue;
    }
    const w = weights.get(s.key + ".weight");
    const name = s.key || s.type,
      shape = w?.shape.join(" × ") ?? (s.kernel ? String(s.kernel) : "—");
    if (!editable) {
      cell(row, name);
      cell(row, shape);
      cell(row, s.activation || "linear");
      continue;
    }
    const td = cell(row, name + (s.bn ? " + BN" : ""));
    td.append(document.createElement("br"), document.createTextNode(shape));
    const conv = s.type === "conv2d";
    function save() {
      $("plan").value = JSON.stringify(plan.layers, null, 2);
      $("cnnError").textContent = "";
    }
    for (const k of ["stride", "padding"]) {
      if (!conv) {
        cell(row, "—");
        continue;
      }
      const input = document.createElement("input");
      input.type = "number";
      input.value = s[k];
      input.min = k === "stride" ? 1 : 0;
      input.ariaLabel = name + " " + k;
      input.oninput = () => {
        s[k] = input.valueAsNumber;
        save();
      };
      cell(row, input);
    }
    const activation = pick(
      {
        linear: "Linear",
        relu: "ReLU",
        tanh: "Tanh",
        sigmoid: "Sigmoid",
        ...(!conv ? { softmax: "Softmax" } : {}),
      },
      s.activation,
      (x) => {
        s.activation = x;
        save();
      },
    );
    activation.ariaLabel = name + " activation";
    cell(row, activation);
    if (conv) {
      const after = plan.layers[i + 1];
      const menu = pick(
        {
          none: "None",
          maxpool2d: "Max 2×2",
          avgpool2d: "Avg 2×2",
          globalavg: "Global avg",
        },
        after && !after.key ? after.type : "none",
        (type) => {
          const layers = plan.layers,
            k = layers.indexOf(s) + 1;
          if (layers[k] && !layers[k].key) layers.splice(k, 1);
          if (type !== "none")
            layers.splice(
              k,
              0,
              type === "globalavg" ? { type } : { type, kernel: 2, stride: 2 },
            );
          save();
        },
      );
      menu.ariaLabel = name + " pooling";
      cell(row, menu);
    } else cell(row, "—");
  }
  $("plan").value = JSON.stringify(plan.layers, null, 2);
}
async function reviewCNN(file) {
  check(file.size <= 240 * 1024 * 1024, "Checkpoint exceeds 240 MiB.");
  play(false);
  $("notice").hidden = true;
  $("layerTable").parentElement.hidden = false;
  const state = readPth(await file.arrayBuffer());
  const { plan, mode } = planFor(state, file.name);
  const sequence = plan.shape?.length === 2;
  check(Array.isArray(plan.shape) && plan.shape.every(positive) &&
    (sequence || (plan.shape.length === 3 && [1, 3].includes(plan.shape[0]))),
    "Missing image or sequence shape.");
  const standalone = sequence && plan.layers.length === 1 &&
    plan.layers[0]?.type === "multihead_attention";
  pending = { plan, mode, weights: state.weights, name: file.name, sequence, standalone };
  $("modelHeading").textContent = sequence ? "Load sequence weights" : "Load CNN weights";
  $("confirmCNN").textContent = sequence ? "Load model" : "Load CNN";
  $("sequenceSettings").hidden = !sequence;
  $("imageSettings").hidden = sequence;
  $("customNorm").hidden = true;
  if (sequence) {
    $("cnnName").textContent = file.name + " · " + plan.shape[1] + " features per token";
    $("review").textContent = mode === "PyTorch self-attention"
      ? "Enter the trained head count and choose the mask. Set the number of input tokens, then paste their embeddings."
      : mode === "Normalization weights"
        ? "Check the normalization type and token count. Leave epsilon blank for the PyTorch float32 default."
        : "Check the token count and layer settings against your model.";
    $("tokenCount").value = plan.shape[0];
    $("headLabel").hidden = $("maskLabel").hidden = !standalone;
    $("headCount").value = plan.layers[0]?.num_heads ?? "";
    $("maskType").value = plan.layers[0]?.causal ? "causal" : "full";
    $("headCount").oninput = $("maskType").onchange = () => {
      if (!pending?.standalone) return;
      $("cnnError").textContent = "";
      plan.layers[0].num_heads = $("headCount").valueAsNumber || undefined;
      plan.layers[0].causal = $("maskType").value === "causal";
      renderReview();
    };
  } else {
    $("cnnName").textContent =
      file.name +
      " · " +
      plan.shape[0] +
      " input channel" +
      (plan.shape[0] === 1 ? "" : "s");
    $("review").textContent =
      mode +
      ". " +
      (mode.startsWith("Suggested")
        ? "Weights do not specify the full network. Check the layer order, image size, stride, padding, activations and pooling against your model."
        : "Verify this matches the model used to train the checkpoint.");
    $("height").value = plan.shape[1];
    $("width").value = plan.shape[2];
    $("normalization").value = plan.normalization || "unit";
    $("mean").value = (
      plan.mean || Array(plan.shape[0] === 3 ? 3 : 1).fill(0)
    ).join(", ");
    $("std").value = (
      plan.std || Array(plan.shape[0] === 3 ? 3 : 1).fill(1)
    ).join(", ");
    $("normalization").onchange();
  }
  $("advanced").open = false;
  $("cnnError").textContent = "";
  renderReview();
  $("cnnDialog").showModal();
}
$("normalization").onchange = () =>
  ($("customNorm").hidden = $("normalization").value !== "custom");
$("dismiss").onclick = () => $("cnnDialog").close();
$("cnnDialog").onclose = () => (pending = null);
$("advanced").ontoggle = () => {
  const useJSON = $("advanced").open;
  $("layerTable").parentElement.hidden = useJSON;
  $("headLabel").hidden = $("maskLabel").hidden = useJSON || !pending?.standalone;
  if (!pending || useJSON) return;
  try {
    const layers = JSON.parse($("plan").value);
    if (JSON.stringify(layers) !== JSON.stringify(pending.plan.layers)) {
      check(Array.isArray(layers), "Expected a JSON list of layers.");
      pending.mode = "Custom";
      pending.plan.layers = layers;
      pending.standalone = pending.sequence && layers.length === 1 &&
        layers[0]?.type === "multihead_attention";
      $("headLabel").hidden = $("maskLabel").hidden = !pending.standalone;
      $("headCount").value = layers[0]?.num_heads ?? "";
      $("maskType").value = layers[0]?.causal ? "causal" : "full";
      renderReview();
    }
  } catch (err) {
    $("cnnError").textContent = err.message;
    $("advanced").open = true;
  }
};
function normalization(plan) {
  const c = plan.shape[0];
  const choices = {
    imagenet: [
      [0.485, 0.456, 0.406],
      [0.229, 0.224, 0.225],
    ],
    mnist: [[0.1307], [0.3081]],
    center: [Array(c).fill(0.5), Array(c).fill(0.5)],
    unit: [Array(c).fill(0), Array(c).fill(1)],
    custom: [plan.mean, plan.std],
  };
  const pair = choices[plan.normalization];
  check(
    pair && tensor(pair, [2, c]) && pair[1].every((x) => x > 0),
    "Choose normalization matching the input channels. Provide one mean and positive standard deviation per channel.",
  );
  return pair;
}
$("confirmCNN").onclick = () => {
  try {
    const { weights, mode, name, sequence } = pending;
    const plan = {
      ...pending.plan,
      shape: sequence ? [$("tokenCount").valueAsNumber, pending.plan.shape[1]] : [
        pending.plan.shape[0],
        $("height").valueAsNumber,
        $("width").valueAsNumber,
      ],
      layers: JSON.parse($("plan").value),
      normalization: sequence ? "unit" : $("normalization").value,
    };
    check(Array.isArray(plan.layers), "Expected a JSON list of layers.");
    check(!plan.layers.some(s => s?.type === "choose_norm"),
      "Choose LayerNorm or RMSNorm. A scale vector alone can represent either one.");
    const numbers = (id) =>
      $(id)
        .value.split(",")
        .map((x) => Number(x.trim()));
    plan.mean = numbers("mean");
    plan.std = numbers("std");
    if (!sequence) normalization(plan);
    if (sequence && plan.shape[0] !== pending.plan.shape[0]) delete plan.sample;
    const labels =
      plan.labels ??
      (mode.startsWith("TorchVision") &&
      weights.get("fc.weight")?.shape[0] === 1000
        ? imageNetLabels
        : null);
    if (plan.sample != null)
      check(
        tensor(plan.sample, [sizeOf(plan.shape)]),
        "Sample length must match the input dimensions.",
      );
    const next = {
      cnn: true,
      weights,
      plan,
      name,
      labels,
      shape: plan.shape,
      sample: plan.sample,
    };
    const n = examples.length;
    examples.push(next);
    $("models").add(new Option(name, n));
    try {
      loadModel(n, false);
    } catch (e) {
      examples.pop();
      $("models").remove(n);
      $("models").value = chosen;
      throw e;
    }
    $("cnnDialog").close();
  } catch (err) {
    $("cnnError").textContent = err.message;
  }
};
function runCNN(values) {
  const target = net;
  const sequence = net.spec.shape.length === 2;
  $("busyMsg").textContent = sequence ? "Running sequence…" : "Running CNN…";
  const [mean, std] = sequence ? [[0], [1]] : normalization(net.spec.plan);
  const stride = net.inputSize / mean.length;
  const normalized = Float32Array.from(values, (x, i) => {
    const c = Math.floor(i / stride);
    return (x - mean[c]) / std[c];
  });
  const blob = URL.createObjectURL(
    new Blob([workerCode], { type: "text/javascript" }),
  );
  const worker = new Worker(blob);
  URL.revokeObjectURL(blob);
  play(false);
  function finish() {
    worker.terminate();
    job = null;
    $("busy").close();
  }
  job = finish;
  worker.onmessage = (event) => {
    finish();
    if (target !== net) return;
    const { trace, error } = event.data;
    if (error) {
      notice(error);
      return;
    }
    net.graph.forEach((l, i) => {
      l.values = trace[i];
      l.peak = l.values.reduce((v, x) => Math.max(v, Math.abs(x)), 0);
      l.lit = null;
    });
    const out = net.graph.at(-1);
    if (out.dims.length === 1) {
      let top = 0;
      for (let j = 1; j < out.values.length; j++)
        if (out.values[j] > out.values[top]) top = j;
      const value = out.values[top];
      net.result =
        (net.spec.labels?.[top] ?? "Output " + top) +
        " · " +
        (out.activation === "softmax"
          ? (value * 100).toFixed(1) + "%"
          : "score " + fmt(value));
    }
    inputs = values.slice();
    selected = hover = null;
    progress = 0;
    net.peak = net.graph.reduce((m,l)=>Math.max(m,l.peak),0);
    net.ready = true;
    $("inspect").dataset.key = "";
    $("notice").hidden = true;
    fields();
    play(true);
  };
  worker.onerror = (e) => {
    finish();
    notice(e.message || "Inference failed. Try a smaller image.");
  };
  const graph = net.graph.map(({ lit, unlit, values, ...layer }) => layer);
  worker.postMessage({ graph, input: normalized });
  $("busy").showModal();
}
$("cancelJob").onclick = () => job?.();
$("busy").oncancel = (e) => {
  e.preventDefault();
  job?.();
};
$("uploadImage").onchange = async (e) => {
  const file = e.target.files[0],
    model = net;
  e.target.value = "";
  if (!file) return;
  play(false);
  try {
    const data = await imageValues(file, model);
    if (model !== net) return;
    run(data);
    if (!net.cnn) fields();
  } catch (e) {
    notice(e);
  }
};

async function imageValues(file, model) {
  const img = await createImageBitmap(file);

  const [c, h, w] = model.spec.shape;
  const staging = document.createElement("canvas");
  staging.width = w;
  staging.height = h;
  const g = staging.getContext("2d");
  g.fillStyle = "black";
  g.fillRect(0, 0, w, h);
  g.imageSmoothingQuality = "high";
  const f =
    Math.max(w / img.width, h / img.height) *
    (model.cnn && model.spec.plan.normalization === "imagenet" ? 256 / 224 : 1);
  g.drawImage(
    img,
    (w - img.width * f) / 2,
    (h - img.height * f) / 2,
    img.width * f,
    img.height * f,
  );
  img.close();
  const px = g.getImageData(0, 0, w, h).data;
  return Array.from({ length: c * h * w }, (_, i) => {
    const p = 4 * (i % (w * h));
    return (
      (c === 3
        ? px[p + Math.floor(i / (w * h))]
        : px[p] * 0.299 + px[p + 1] * 0.587 + px[p + 2] * 0.114) / 255
    );
  });
}
