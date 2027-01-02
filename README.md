# FMRI for Deep Neural Networks

Follow one input through a neural network, one neuron at a time. Neuron circles show scalar activations. The circles under **Kernels** show shared convolution weights. The arrows follow the connections used by the forward pass.

**[Open the viewer in your browser](https://iii-derek.github.io/FMRI-for-Deep-Neural-Networks/)**. The page includes three trained models. Computation runs locally, and your images and checkpoints stay in the browser. For offline use, save the standalone [index.html](index.html).

## Try it

1. The opening diagram shows a completed 3 → 4 → 4 → 2 network. Change the three numbers and press **Run**. Try all zeros, then all ones.
2. Pause using the round button or Space. Drag the bottom slider in either direction, or use the previous and next buttons to move one layer at a time.
3. Scroll or pinch to zoom. Drag to pan. The fit button brings the whole graph back into view.
4. Click a neuron to isolate its connections and inspect its signed activation, bias and incoming weights. Click empty space to clear the selection.
5. Switch to **Deep spiral** to explore nine hidden layers, or **Digit CNN** to draw a digit or upload an image. Use a bright digit on a dark background.

In **Digit CNN**, the four 3 × 3 groups under **Kernels** line up with their output maps. Red means positive and blue means negative. Weight colors use the largest absolute weight in that convolution, so they stay fixed as the input changes. Zoom in for numbers or click a circle to see its weight, filter, input channel and position (numbered from 1). Large layers preview the first 16 filter–channel pairs in storage order.

| Example | Inputs | Purpose |
| --- | --- | --- |
| Threshold classifier | Three numbers, trained in [0, 1] | Predict whether their sum exceeds 1.5 |
| Deep spiral | Two coordinates | Classify the arm of a synthetic spiral |
| Digit CNN | 8 × 8 grayscale | Classify digits 0–9 using convolution and pooling |

These are small trained demonstrations. The digit example uses the scikit-learn digits dataset. Example outputs are for visualization only.

## What the colors and edges mean

White circles await their turn. Blue intensity shows the absolute activation divided by the largest absolute activation in that layer. An all-zero layer stays pale blue. The signed values are printed inside circles at sufficient zoom. Click a circle for more precision. Compare numerical values across layers because each layer uses its own color scale.

**Run** computes a new forward pass in JavaScript. Playback reveals the stored result at an adjustable speed. Timing illustrates dependency order. It does not measure execution latency.

A dense edge represents a nonzero weight. Bias is a property of the destination neuron. A convolutional edge connects one real input location in the receptive field, with the corresponding shared kernel weight. Pooling shows every candidate in a window, including candidates that did not win a maximum. Flattening preserves channel-first order. Activations are fused with their layer. Softmax normalizes the whole output vector, with incoming arrows showing the preceding affine calculation. This is a network wiring diagram, not a gradient or attribution map.

## Load CNN weights from PyTorch

1. Choose **Load model** and select a PyTorch `.pth` or `.pt` checkpoint.
2. Verify the input size, normalization and layer settings, then click **Load CNN**. Use **Architecture details** to edit the operations as JSON.
3. Choose **Upload image**. The browser resizes and center-crops the image, normalizes it, computes a forward pass in a worker, and starts playback. Click the thumbnail to draw or edit pixel values. Use **Run** to replay an edited input or an embedded sample.
4. Zoom into each feature map to see individual circles. Hover or click for the exact nonzero connections. The overview uses one pixel per activation before scaling, arrows between layers and curves for shortcuts. The path count includes all valid kernel positions, even for zero weights. The inspector lists up to 2,000 incoming weights.
5. The last frame shows the largest output score for a classifier. Softmax produces a percentage. The standard 1,000-output ResNet template assumes TorchVision ImageNet class order.

**What weights can tell you.** A state dictionary gives tensor names and shapes. It often omits strides, pooling, activation functions, preprocessing, and even the execution order. The viewer recognizes standard TorchVision ResNet-18, 34, 50 and 101 layouts and suggests settings for simple sequential CNNs. Always check these against your training code. Different architectures can fit the same weights. ImageNet preprocessing scales the image to cover the crop by a factor of 256/224 before center cropping. Browser image interpolation can differ from training libraries.

Use an uncompressed ZIP checkpoint from `torch.save(model.state_dict(), "weights.pth")`. Common wrappers such as `state_dict` and `model_state_dict` work with supported metadata. The data reader accepts a limited set of PyTorch tensor records and never executes Python. Save contiguous weights only if a training checkpoint includes unsupported objects.

For a flat `nn.Sequential` CNN, save its operations alongside its weights to eliminate guesswork. For example, run the following with a trained RGB model expecting 32 × 32 pixel inputs scaled to [0, 1].

```python
from export_model import export_checkpoint

export_checkpoint(model, [3, 32, 32], "my_cnn.pth", normalization="unit")
```

The checkpoint contains `state_dict` and a versioned `fmri_json` string. Supported operations include ungrouped Conv2d, inference BatchNorm, ReLU, tanh, sigmoid, max and average pooling, global average pooling, residual addition, flattening, Linear and vector softmax. The sequential exporter handles a flat chain. Full Python model objects, arbitrary control flow, grouped convolutions and transformers are unsupported.

The checkpoint viewer accepts single grayscale or RGB images up to 1024 × 1024, 240 MiB checkpoints, 256 operations, 50 million scalar activations and 15 billion candidate paths. Additional per-layer compute and memory limits apply. Larger models require more browser memory.

## Load a JSON network

Choose **Load model** and select a JSON file with architecture and weights. Here is a complete example with two inputs and two output neurons.

```json
{
  "name": "Small classifier",
  "shape": [2],
  "sample": [0.45, 0.8],
  "labels": ["A", "B"],
  "layers": [
    {"type": "dense", "weight": [[1, -1], [0, 2], [1, 1]], "bias": [0, -1, 0], "activation": "relu"},
    {"type": "dense", "weight": [[1, 0, 1], [0, 1, -1]], "activation": "softmax"}
  ]
}
```

- Set the shape to a feature vector `[D]` or a tensor `[channels, height, width]`. Exclude the batch dimension. The optional sample is a flat list in input order. Omitted samples and biases default to zero.
- Paste numbers for any input. For one or three channels the image editor also accepts a file, center-crops it to the input aspect ratio, and scales pixels to [0, 1]. Supply preprocessed numbers directly if the model needs different normalization.
- Dense weights are ordered by output, then input. Spatial features automatically flatten before a dense layer.
- A `conv2d` layer uses `weight[out][in][row][col]` with optional `bias`, `stride`, `padding` and `dilation`. Spatial sizes are height–width pairs. Convolution uses zero padding, unit stride and unit dilation by default.
- `avgpool2d` and `maxpool2d` require a `kernel` pair. Stride defaults to kernel size. For residual addition, `{"type":"add","from":0}` adds the input layer to the previous layer, provided their shapes match. The input is layer zero.
- Supported activations are `linear`, `relu`, `sigmoid`, `tanh` and flat-vector `softmax`. The default is linear.

### Export from PyTorch

Use Python with PyTorch installed. Pass a supported `nn.Sequential` with its trained weights already loaded. For example, given a checkpoint from the following architecture, run this code alongside [export_model.py](export_model.py).

```python
import torch
from torch import nn
from export_model import export_model

model = nn.Sequential(
    nn.Linear(3, 4), nn.Sigmoid(),
    nn.Linear(4, 4), nn.Sigmoid(),
    nn.Linear(4, 2), nn.Softmax(dim=1)
)
model.load_state_dict(torch.load("weights.pth", map_location="cpu", weights_only=True))
export_model(model, [3], "network.json", name="My classifier",
             sample=[0.85, 0.22, 0.49], labels=["Low", "High"])
```

The exporter handles flat sequences of supported dense, ungrouped convolution, pooling, flatten and activation modules. Dropout is inactive during evaluation. Unsupported modules raise an error. Arbitrary PyTorch graphs, attention and recurrent layers require additional operators. A weights-only checkpoint cannot specify the computation graph by itself.

### JSON model limits

The viewer supports one example per pass, up to 512 operations, 50,000 neurons, 500,000 nonzero connections, five million candidate kernel applications per spatial layer and files under 32 MiB. Above 20,000 connections the overview draws the neurons and shows links on hover or selection. At small scales zoom in for values or arrowheads. Very large networks can exceed these limits even when their parameter counts are small.

## Development

[checkpoint.js](checkpoint.js) reads PyTorch tensors. [cnn.js](cnn.js) constructs the computation graph and evaluates it. [import.js](import.js) handles review, image preprocessing and worker execution. [spatial.js](spatial.js) draws feature maps and computes incident edges on demand. [categories.js](categories.js) contains the TorchVision ImageNet labels and license.

[engine.js](engine.js) builds the graph and evaluates it. [viewer.js](viewer.js) handles input, rendering and playback. [viewer.html](viewer.html) contains the layout and styles. [models.json](models.json) contains the example weights.

```bash
# Rebuild the portable viewer with the Python standard library
python3 build.py

# Test the graph and the example networks with Node.js 20+
node --test test.mjs

# Optional numerical comparison against PyTorch with python on PATH
PYTORCH_TEST=1 node --test test.mjs
python -m unittest test_cnn

# Optional example training, requires torch and scikit-learn
python examples.py
python build.py
```

## Scalar operation registry

Register new scalar graph operations with `registerOperation(name, {build, reduce})`. Built-in dense, add, convolution and pooling use this contract; existing graph and renderer interfaces are unchanged. Large CNN tensor execution and activation/rendering modularization are separate future work.

### Shared tensor execution
Both graph formats use `executeTensorGraph` and shaped contiguous tensor values. CNN compilation and numerical kernels dispatch through the shared operation registry. Scalar edge reducers remain as a compatibility backend (double precision); CNN kernels retain Float32 output and optimized accumulation. Rendering and import interfaces are unchanged.
