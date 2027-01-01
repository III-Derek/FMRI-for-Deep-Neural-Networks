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
    src = "\n".join((ROOT/f"{name}.js").read_text() for name in ("engine", "checkpoint", "cnn"))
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
