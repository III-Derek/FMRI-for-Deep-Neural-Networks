"""Run with python -m unittest test_cnn. Requires PyTorch and Node.js."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch
from torch import nn
from export_model import export_checkpoint

ROOT = Path(__file__).resolve().parent
JS = """
const fs = require('node:fs');
const b = fs.readFileSync(process.argv[1]);
const state = readPth(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const {plan} = planFor(state);
const {graph,inputSize} = compileCNN(state.weights, plan);
const input = Array.from({length:inputSize}, (_, i) => i%239/239);
process.stdout.write(JSON.stringify(inferCNN(graph, input).map(a=>Array.from(a))));
"""


def run_js(path):
    src = "\n".join((ROOT/f"{name}.js").read_text() for name in ("engine", "checkpoint", "cnn", "attention"))
    return json.loads(subprocess.check_output(["node", "-e", src+JS, str(path)]))


class ViewerTests(unittest.TestCase):
    def test_checkpoint(self):
        torch.manual_seed(12)
        model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.ReLU(),
                              nn.MaxPool2d(2), nn.Flatten(), nn.Linear(36, 10)).eval()
        x = ((torch.arange(192) % 239) / 239.).reshape(1, 3, 8, 8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"cnn.pth"
            for mode in ("raw", "wrapped", "explicit"):
                with self.subTest(mode=mode):
                    if mode == "raw":
                        torch.save(model.state_dict(), path)
                    elif mode == "wrapped":
                        torch.save({"model_state_dict": model.state_dict()}, path, pickle_protocol=4)
                    else:
                        model[3] = nn.AvgPool2d(2)
                        model.append(nn.Softmax(dim=1))
                        export_checkpoint(model, [3, 8, 8], path)
                    trace = run_js(path)
                    expected = [x, model[:3](x), model[:4](x), model(x)]
                    self.assertEqual(len(trace), len(expected))
                    for actual, ref in zip(trace, expected):
                        torch.testing.assert_close(torch.tensor(actual), ref.flatten(), atol=1e-6, rtol=1e-5)

    def test_attention(self):
        from export_model import export_attention
        torch.manual_seed(11)
        tokens, features = 5, 12
        x = (torch.arange(tokens * features) % 239 / 239.).reshape(tokens, features)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"attention.pth"
            for heads, causal, bias in [(1, False, True), (3, False, False), (4, True, True)]:
                with self.subTest(heads=heads, causal=causal, bias=bias):
                    layer = nn.MultiheadAttention(features, heads, bias=bias).eval()
                    if bias:
                        with torch.no_grad():
                            layer.in_proj_bias.normal_()
                            layer.out_proj.bias.normal_()
                    export_attention(layer, x, path, causal=causal)
                    mask = torch.ones(tokens, tokens, dtype=torch.bool).triu(1) if causal else None
                    out, probs = layer(x, x, x, attn_mask=mask, average_attn_weights=False)
                    qkv = nn.functional.linear(x, layer.in_proj_weight, layer.in_proj_bias)
                    qkv = qkv.view(tokens, 3, features).transpose(0, 1)
                    values = qkv[2].reshape(tokens, heads, features // heads).transpose(0, 1)
                    trace = run_js(path)
                    self.assertEqual(len(trace), 5)
                    for actual, ref in zip(trace, (x, qkv, probs, probs @ values, out)):
                        torch.testing.assert_close(torch.tensor(actual), ref.flatten(), atol=1e-6, rtol=1e-5)

    def test_spatial_attention_residual(self):
        torch.manual_seed(9)
        conv = nn.Conv2d(3, 6, 2)
        attn = nn.MultiheadAttention(6, 2).eval()
        layers = [dict(type="conv2d", key="conv"),
                  dict(type="multihead_attention", key="attn", num_heads=2),
                  {"type": "add", "from": 1}]
        weights = nn.ModuleDict({"conv": conv, "attn": attn}).state_dict()
        plan = dict(version=1, shape=[3, 3, 4], layers=layers)
        x = (torch.arange(36) / 239.).reshape(1, 3, 3, 4)
        z = conv(x).flatten(2).transpose(1, 2)[0]
        y, probs = attn(z, z, z, average_attn_weights=False)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"hybrid.pth"
            torch.save(dict(state_dict=weights, fmri_json=json.dumps(plan)), path)
            trace = run_js(path)
            for index, ref in [(3, probs), (5, y.T), (6, (y + z).T)]:
                torch.testing.assert_close(torch.tensor(trace[index]), ref.flatten(), atol=1e-6, rtol=1e-5)
