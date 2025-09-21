# LaneLM++ Deployment Package

This package contains everything needed to deploy LaneLM++ for lane detection inference.

## Files

### Models/
- `simple_best_model.pth` - Original trained model
- `simple_best_model_torchscript.pt` - TorchScript optimized model
- `simple_best_model_half.pth` - Half-precision model (CUDA)
- `simple_best_model_quantized.pt` - Quantized model (CPU)

### Scripts/
- `inference.py` - Main inference script
- `benchmark.py` - Performance benchmarking script

### Examples/
- `example_usage.py` - Example usage code

## Usage

### Basic Inference
```python
from scripts.inference import LaneLMPPInference

# Initialize inference engine
inference = LaneLMPPInference("models/simple_best_model_torchscript.pt")

# Make prediction
result = inference.predict("path/to/image.jpg")

# Process results
lanes = result['pred_lanes']
print(f"Detected {len(lanes)} lanes")
```

### Batch Processing
```python
image_paths = ["image1.jpg", "image2.jpg", "image3.jpg"]
results = inference.predict_batch(image_paths)
```

## Model Selection

- **TorchScript**: Best balance of compatibility and performance
- **Half-precision**: Best performance on CUDA devices
- **Quantized**: Best performance on CPU devices
- **Original**: For debugging and development

## Performance Notes

- TorchScript model: ~5-10ms inference time on GPU
- Half-precision model: ~3-7ms inference time on GPU
- Quantized model: ~15-25ms inference time on CPU

## Requirements

See `requirements.txt` for detailed dependencies.
