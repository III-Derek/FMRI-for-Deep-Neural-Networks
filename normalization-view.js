function normCaption(l) {
  const { norm } = l;
  if (!net.cnn) return normNames[l.op] + " · " + l.dims.join(" × ");
  const scope = l.dims.length === 2 && norm.shape.length === 1
    ? "per token" : "[" + norm.shape.join(" × ") + "]";
  return (norm.centered ? "Center & scale" : "Scale only") + " · " + scope;
}

function inspectNorm({ layer: l, j, value }, line, ready) {
  const { norm, dims } = l;
  const i = j % norm.size, start = j - i;
  const parent = net.graph[net.cnn ? l.parents[0] : l.index - 1];
  if (l.key && l.key !== normNames[l.op]) line("Module", l.key);
  if (dims.length === 2)
    line("Token, feature", [Math.floor(j / dims[1]) + 1, j % dims[1] + 1].join(", "));
  else if (dims.length === 3)
    line("Channel, row, col", [Math.floor(j / dims[1] / dims[2]),
      Math.floor(j / dims[2]) % dims[1], j % dims[2]].join(", "));
  else line("Feature", j + 1);
  line("Group shape", norm.shape.join(" × "));
  if (ready) {
    const a = net.cnn ? parent.values : parent.nodes.map(n => n.value);
    const stats = normStats(norm, a, start);
    line("Input", fmt(a[j]));
    if (norm.centered) line("Mean", fmt(stats.mean));
    line(norm.centered ? "Variance" : "Mean square", fmt(stats.moment));
    line("Divisor", fmt(stats.divisor));
    line("Normalized", fmt((a[j] - stats.mean) / stats.divisor));
  }
  line("Epsilon", fmt(norm.eps));
  line("Scale γ", fmt(norm.weight?.[i] ?? 1));
  if (norm.centered) line("Bias β", fmt(norm.bias?.[i] ?? 0));
  if (l.activation !== "linear") line("Activation", l.activation);
  line("Output", ready ? fmt(value) : "Pending");
}

function reviewNorm(row, s, pending) {
  const name = normNames[s.type];
  const dims = s.normalized_shape ?? pending.plan.shape.at(-1);
  if (pending.mode !== "Normalization weights") {
    cell(row, s.key ? name + " · " + s.key : name);
    cell(row, [dims].flat().join(" × "));
    cell(row, "ε = " + fmt(s.eps ?? normDefaultEps(s.type)));
    return;
  }
  function update() {
    $("plan").value = JSON.stringify(pending.plan.layers, null, 2);
    $("cnnError").textContent = "";
  }
  const eps = document.createElement("input");
  eps.type = "number";
  eps.className = "norm-eps";
  eps.step = "any";
  eps.min = "0";
  eps.ariaLabel = "Normalization epsilon";
  eps.placeholder = name ? fmt(normDefaultEps(s.type)) : "Default";
  eps.value = s.eps ?? "";
  eps.oninput = () => {
    if (eps.value === "") delete s.eps;
    else s.eps = eps.valueAsNumber;
    update();
  };
  if ([...pending.weights.keys()].some(k => /(^|\.)bias$/.test(k))) {
    cell(row, "LayerNorm");
  } else {
    const type = pick({choose_norm: "Choose operation", ...normNames}, s.type, op => {
      s.type = op;
      eps.placeholder = op === "choose_norm" ? "Default" : fmt(normDefaultEps(op));
      update();
    });
    type.ariaLabel = "Normalization operation";
    cell(row, type);
  }
  cell(row, [dims].flat().join(" × "));
  cell(row, eps);
}
