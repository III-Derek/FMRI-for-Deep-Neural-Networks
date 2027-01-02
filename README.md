# FMRI for Deep Neural Networks

Follow one input through a neural network, one neuron at a time. Neuron circles show scalar activations. The circles under **Kernels** show shared convolution weights. The arrows follow the connections used by the forward pass.

**[Open the viewer in your browser](https://iii-derek.github.io/FMRI-for-Deep-Neural-Networks/)**. The page includes three trained models and editable examples of attention and normalization. Computation runs locally, and your images and checkpoints stay in the browser. For offline use, save the standalone [index.html](index.html).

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
| Multi-head attention | 4 tokens × 4 features | Compare two heads with hand-set projections |
| LayerNorm vs RMSNorm | 4 tokens × 4 features | Apply both operations independently to the same rows |

The first three examples are trained demonstrations. The digit example uses the scikit-learn digits dataset. Example outputs are for visualization only.

## What the colors and edges mean

White circles await their turn. Red and blue show positive and negative values scaled by the largest absolute activation across the forward pass. Attention probabilities have a fixed 0–1 scale. Zoom in for signed values or click a circle for more precision.

**Run** computes a new forward pass in JavaScript. Playback reveals the stored result at an adjustable speed. Timing illustrates dependency order. It does not measure execution latency.

A dense edge represents a nonzero weight. Bias is a property of the destination neuron. A convolutional edge connects one real input location in the receptive field, with the corresponding shared kernel weight. Pooling shows every candidate in a window, including candidates that did not win a maximum. Flattening preserves channel-first order. Activations are fused with their layer. Softmax normalizes the whole output vector, with incoming arrows showing the preceding affine calculation. This is a network wiring diagram, not a gradient or attribution map.

## LayerNorm and RMSNorm

[Open the comparison](https://iii-derek.github.io/FMRI-for-Deep-Neural-Networks/?model=normalization). The two layers take the same input. Rows 1 and 2 differ by a constant shift. Their LayerNorm outputs match because centering removes that shift. RMSNorm preserves the difference. Click a circle in either output to see the input group, its statistics, the divisor, and the scale and bias when applicable.

- **LayerNorm** subtracts the group mean and divides by the square root of the population variance plus epsilon. It then applies an optional elementwise scale and bias.
- **RMSNorm** divides the original input by the square root of the mean square plus epsilon. It accepts an optional elementwise scale.
- Both preserve the input shape. The last dimension is the default group. For a token matrix this normalizes each row independently. For a CHW image, use `normalized_shape: [H, W]` for each channel or `[C, H, W]` for the entire image. Group dimensions must match the trailing input dimensions exactly.

See [normalization-example.json](normalization-example.json) for the complete model. The operation names are `layernorm` and `rmsnorm`. Optional fields are `normalized_shape`, `eps`, `weight` and, for LayerNorm, `bias`. Positive epsilon defaults to 1e-5 for LayerNorm and the float32 machine epsilon for RMSNorm. The comparison uses 1e-5 for both. The scale defaults to one and the bias to zero.

In a tensor plan use `key` for a parameter prefix such as `blocks.0.norm1`. A standalone PyTorch state dictionary with a one-dimensional scale and optional bias also works. Choose the operation when only a scale is present and set the trained epsilon if needed. To include a sample and preserve the settings automatically, export a module directly or wrap multiple layers in `nn.Sequential`.

```python
import torch
from torch import nn
from export_model import export_checkpoint

x = torch.randn(4, 8)
export_checkpoint(nn.LayerNorm(8), x.shape, "layernorm.pth", sample=x)
export_checkpoint(nn.RMSNorm(8), x.shape, "rmsnorm.pth", sample=x)
```

## Multi-head self-attention

[Open the attention example](https://iii-derek.github.io/FMRI-for-Deep-Neural-Networks/?model=attention) or choose **Multi-head attention** in the model menu. Under **Attention**, each row is a query and each column is a key. Click a circle to see the probability and compare keys for the same query. For more than eight tokens, the inspector lists the eight largest probabilities. In the example, query 1 pays more attention to token 3 than token 2 in the first head. The second head reverses that preference. Edit the input rows and press **Run** to see what changes.

Playback shows the query, key and value projections, then each head's probabilities, weighted values and final output projection. Each head computes `A = softmax(Q Kᵀ / √d)` over keys and returns `A V`. The final projection concatenates heads in order and applies the output weights and optional bias. Hovering a probability traces the corresponding query and key operands. Other keys also affect the softmax denominator.

### Load PyTorch attention

Save `torch.save(attn.state_dict(), "attention.pt")` for a standalone `torch.nn.MultiheadAttention` module. Choose **Load model**, enter the head count used in training, set the token count and select full or causal attention. Paste a matrix with one embedding per row. The raw checkpoint does not specify the number of heads, sequence length or mask.

To include these settings and input embeddings in the checkpoint, use the exporter.

```python
import torch
from export_model import export_attention

attn = torch.nn.MultiheadAttention(embed_dim=12, num_heads=3)
sample = torch.randn(5, 12)
export_attention(attn, sample, "attention.pth", causal=True)
```

For JSON, [attention-example.json](attention-example.json) is a complete loadable example. Supply a flat sample, a `shape` of `[tokens, features]`, a list of operations, and a `state_dict` of nested arrays. A `multihead_attention` operation takes `num_heads`, optional `causal` (default false), and optional `key` (module prefix). The packed `in_proj_weight` is [3E, E] in Q/K/V order and `out_proj.weight` is [E, E]. The optional biases are `in_proj_bias` and `out_proj.bias`. E must be divisible by the head count.

The same operation works inside an explicit checkpoint plan. For example, use `{"type":"multihead_attention","key":"attn","num_heads":4}` after a convolution with a channel count divisible by four. Each spatial position becomes a token in row-major order, with channels as features. The output returns to the original image layout. Each attention block counts as one logical operation for `source` and `from` references, including residual connections.

Inference handles a single sequence with shared input to Q, K and V, equal feature widths, and dropout disabled. Cross-attention, padding masks, extra bias tokens and importing entire Transformer checkpoints are outside this operation. Enter embeddings directly or supply them through a preceding layer. The viewer supports up to 4,096 tokens and 4,096 features, subject to the overall activation and compute limits. Attention stores one T × T probability matrix per head.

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

The checkpoint contains `state_dict` and a versioned `fmri_json` string. Supported operations include ungrouped Conv2d, inference BatchNorm, ReLU, tanh, sigmoid, max and average pooling, global average pooling, residual addition, flattening, Linear and vector softmax. The sequential exporter handles a flat chain. Full Python model objects, arbitrary control flow, grouped convolutions and full Transformer models are unsupported.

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

The exporter handles flat sequences of supported dense, ungrouped convolution, pooling, flatten, LayerNorm, RMSNorm and activation modules. Dropout is inactive during evaluation. Unsupported modules raise an error. Arbitrary PyTorch graphs, attention and recurrent layers require additional operators. A weights-only checkpoint cannot specify the computation graph by itself.

### JSON model limits

The viewer supports one example per pass, up to 512 operations, 50,000 neurons, 500,000 nonzero connections, five million candidate kernel applications per spatial layer and files under 32 MiB. Above 20,000 connections the overview draws the neurons and shows links on hover or selection. At small scales zoom in for values or arrowheads. Very large networks can exceed these limits even when their parameter counts are small.

## Development

[normalization.js](normalization.js) implements normalization in the scalar and tensor registries. [normalization-view.js](normalization-view.js) supplies the inspector and checkpoint controls.

[attention.js](attention.js) registers the attention stages and runs in both the viewer and the inference worker. [attention-view.js](attention-view.js) handles matrix labels, tracing, the key inspector, and the JSON tensor adapter.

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

Register new scalar graph operations with `registerOperation(name, {build, reduce})`. Built-in dense, add, convolution and pooling use this contract; existing graph and renderer interfaces are unchanged. Tensor operations register compilation and forward functions with `attachTensorOperation`.

### Shared tensor execution
Both graph formats use `executeTensorGraph` and shaped contiguous tensor values. CNN compilation and numerical kernels dispatch through the shared operation registry. Scalar edge reducers remain as a compatibility backend (double precision); CNN kernels retain Float32 output and optimized accumulation. Rendering and import interfaces are unchanged.
