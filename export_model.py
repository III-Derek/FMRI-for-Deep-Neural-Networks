"""Convert a supported PyTorch Sequential network into a portable FMRI model."""
import json
import math
from pathlib import Path

import torch
from torch import nn


NORM_TYPES = (nn.LayerNorm, getattr(nn, "RMSNorm", None))


def pair(x):
    if isinstance(x, str):
        raise ValueError("Use explicit numeric padding")
    return list(x) if isinstance(x, tuple) else [x, x]


def convert(model, shape, name="My network", labels=None, sample=None, *, checkpoint=False):
    """Shape excludes the batch axis. Use [D], [tokens, D] or [C, H, W]."""
    if type(model) in NORM_TYPES:
        model = nn.Sequential(model)
    if not isinstance(model, nn.Sequential):
        raise TypeError("Expected nn.Sequential. Arbitrary module trees may have skip connections.")
    if len(shape) not in (1, 2, 3) or not all(isinstance(x,int) and x>0 for x in shape):
        raise ValueError("Expected a positive input shape [D], [tokens,D] or [C,H,W]")
    layers = []
    dims = len(shape)
    for key, m in model._modules.items():
        if checkpoint and type(m) in (nn.BatchNorm2d, nn.BatchNorm1d):
            expected = "conv2d" if type(m) is nn.BatchNorm2d else "dense"
            if (not layers or layers[-1]["type"] != expected or not m.affine
                    or not m.track_running_stats or "bn" in layers[-1]
                    or "activation" in layers[-1]):
                raise ValueError("Use affine BatchNorm directly after Conv2d or Linear")
            layers[-1].update(bn=key, eps=m.eps)
            continue
        if checkpoint and type(m) is nn.AdaptiveAvgPool2d and pair(m.output_size) == [1, 1]:
            layers.append(dict(type="globalavg"))
            continue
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
        if type(m) in NORM_TYPES:
            item = dict(type="layernorm" if type(m) is nn.LayerNorm else "rmsnorm",
                        normalized_shape=list(m.normalized_shape))
            item["eps"] = m.eps if m.eps is not None else torch.finfo(torch.float32).eps
        elif type(m) is nn.Linear:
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
        if checkpoint and getattr(m, "weight", None) is not None:
            item["key"] = key
        elif getattr(m, "weight", None) is not None:
            item["weight"] = m.weight.detach().cpu().tolist()
            if getattr(m, "bias", None) is not None:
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


def export_checkpoint(model, shape, path="network.pth", *, labels=None,
                      normalization="unit", sample=None):
    """Save a Sequential CNN or token sequence with its operations and optional sample."""
    if type(model) in NORM_TYPES:
        model = nn.Sequential(model)
    if len(shape) == 1 and isinstance(model, nn.Sequential) and all(type(m) in NORM_TYPES for m in model):
        shape = [1, shape[0]]  # one token, with a feature vector
    sequence = len(shape) == 2
    if not sequence and (len(shape) != 3 or shape[0] not in (1, 3)):
        raise ValueError("Use [tokens,D], [1,H,W] or [3,H,W]")
    if sequence and normalization != "unit":
        raise ValueError("Image preprocessing is unavailable for token inputs")
    if normalization not in ("unit", "center", "imagenet", "mnist"):
        raise ValueError("Unknown normalization")
    if (normalization == "mnist" and shape[0] != 1 or
            normalization == "imagenet" and shape[0] != 3):
        raise ValueError("Wrong channel count for normalization")
    plan = convert(model, shape, labels=labels, sample=sample, checkpoint=True)
    if not sequence and not any(layer["type"] in ("conv2d", "layernorm", "rmsnorm")
                                for layer in plan["layers"]):
        raise ValueError("Expected a convolution or normalization layer")
    if sample is None:
        del plan["sample"]
    plan.update(version=1, normalization=normalization)
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save(dict(state_dict=tensors, fmri_json=json.dumps(plan, allow_nan=False)), path)


def export_attention(module, sample, path="attention.pth", *, causal=False):
    """Save an eval-mode self-attention example with [tokens, features] input."""
    if (not isinstance(module, nn.MultiheadAttention)
            or module.in_proj_weight is None or module.bias_k is not None
            or module.bias_v is not None or module.add_zero_attn):
        raise ValueError("Use nn.MultiheadAttention with packed QKV and no extra tokens")
    if not isinstance(causal, bool):
        raise ValueError("causal must be a boolean")
    x = torch.as_tensor(sample).detach().cpu()
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != module.embed_dim:
        raise ValueError("Expected a sample shaped [tokens, embed_dim]")
    plan = dict(version=1, shape=list(x.shape), sample=x.flatten().tolist(),
                layers=[dict(type="multihead_attention", num_heads=module.num_heads,
                             causal=causal)])
    tensors = {k: v.detach().cpu().contiguous() for k, v in module.state_dict().items()}
    torch.save(dict(state_dict=tensors, fmri_json=json.dumps(plan, allow_nan=False)), path)
