"""Convert a supported PyTorch Sequential network into a portable FMRI model."""
import json
import math
from pathlib import Path

import torch
from torch import nn


def pair(x):
    if isinstance(x, str):
        raise ValueError("Use explicit numeric padding")
    return list(x) if isinstance(x, tuple) else [x, x]


def convert(model, shape, name="My network", labels=None, sample=None):
    """Shape excludes the batch axis. Use [features] or [channels, height, width]."""
    if not isinstance(model, nn.Sequential):
        raise TypeError("Expected nn.Sequential. Arbitrary module trees may have skip connections.")
    if len(shape) not in (1, 3) or not all(isinstance(x,int) and x>0 for x in shape):
        raise ValueError("Expected a positive input shape [D] or [C,H,W]")
    layers = []
    dims = len(shape)
    for m in model:
        if type(m) in (nn.Dropout, nn.Dropout2d, nn.Identity):
            continue
        if type(m) is nn.Flatten:
            if m.start_dim != 1 or m.end_dim != -1:
                raise ValueError("Use Flatten(1, -1)")
            dims = 1
            continue
        if type(m) in (nn.ReLU, nn.Sigmoid, nn.Tanh, nn.Softmax):
            if not layers or 'activation' in layers[-1]:
                raise ValueError("Place one activation after a layer")
            if type(m) is nn.Softmax and (dims != 1 or m.dim not in (-1,1)):
                raise ValueError("Only feature-vector softmax is supported")
            layers[-1]["activation"] = type(m).__name__.lower()
            continue
        if type(m) is nn.Linear:
            if dims != 1:
                raise ValueError("Use Flatten before Linear")
            item = dict(type="dense")
        elif type(m) is nn.Conv2d:
            if dims != 3 or m.groups != 1 or m.padding_mode != "zeros":
                raise ValueError("Expected an ungrouped CHW convolution with zero padding")
            item = dict(type="conv2d", stride=pair(m.stride), padding=pair(m.padding),
                        dilation=pair(m.dilation))
        elif type(m) in (nn.MaxPool2d, nn.AvgPool2d):
            if dims != 3 or m.ceil_mode or any(pair(m.padding)):
                raise ValueError("Pool requires CHW input, floor mode and no padding")
            if type(m) is nn.MaxPool2d and (m.return_indices or pair(m.dilation) != [1,1]):
                raise ValueError("Pool indices and dilation are unsupported")
            if getattr(m, "divisor_override", None) is not None:
                raise ValueError("Pool divisor_override is unsupported")
            item = dict(type=type(m).__name__.lower(), kernel=pair(m.kernel_size),
                        stride=pair(m.stride or m.kernel_size))
        else:
            raise TypeError(f"Unsupported layer {type(m).__name__}")
        if hasattr(m, "weight"):
            item["weight"] = m.weight.detach().cpu().tolist()
            if m.bias is not None:
                item["bias"] = m.bias.detach().cpu().tolist()
        layers.append(item)
    if not layers:
        raise ValueError("Empty network")
    if sample is None:
        sample = [0.0]*math.prod(shape)
    x = torch.as_tensor(sample).reshape(1,*shape).to(next(model.parameters(),torch.empty(0)))
    training = [m.training for m in model.modules()]
    try:
        with torch.no_grad():
            output = model.eval()(x)
    finally:
        for m, state in zip(model.modules(),training):
            m.training = state
    if labels is not None and len(labels)!=output.numel():
        raise ValueError("Supply one label per output neuron")
    return dict(name=name, shape=list(shape), layers=layers, labels=labels,
                sample=x.flatten().tolist())


def export_model(model, shape, path="network.json", **kwargs):
    config = convert(model, shape, **kwargs)
    Path(path).write_text(json.dumps(config,allow_nan=False), encoding="utf-8")
