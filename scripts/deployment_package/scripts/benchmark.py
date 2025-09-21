#!/usr/bin/env python3
"""
LaneLM++ Performance Benchmark
"""

import time
import torch
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from scripts.inference import LaneLMPPInference

def benchmark_inference(model_path: str, num_runs: int = 100):
    """Benchmark inference performance"""
    print(f"Benchmarking {model_path}")
    print(f"Runs: {num_runs}")

    # Create inference engine
    inference = LaneLMPPInference(model_path)

    # Create dummy input tensor for benchmarking
    dummy_tensor = torch.randn(1, 3, 590, 1640).to(inference.device)

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = inference.model(dummy_tensor, None, False)

    # Benchmark
    torch.cuda.synchronize() if inference.device.type == 'cuda' else None
    start_time = time.time()

    with torch.no_grad():
        for _ in range(num_runs):
            _ = inference.model(dummy_tensor, None, False)

    torch.cuda.synchronize() if inference.device.type == 'cuda' else None
    end_time = time.time()

    avg_time = (end_time - start_time) / num_runs
    fps = 1.0 / avg_time

    print(f"Average inference time: {avg_time*1000:.2f} ms")
    print(f"FPS: {fps:.2f}")

    return {
        'avg_time_ms': avg_time * 1000,
        'fps': fps,
        'device': str(inference.device),
        'model_path': model_path
    }

def main():
    print("LaneLM++ Performance Benchmark")
    print("=" * 50)

    models_to_test = [
        "models/simple_best_model_torchscript.pt",
        "models/simple_best_model_half.pth",
        "models/simple_best_model_quantized.pt"
    ]

    results = []
    for model_path in models_to_test:
        if os.path.exists(model_path):
            try:
                result = benchmark_inference(model_path, num_runs=50)
                results.append(result)
                print()
            except Exception as e:
                print(f"[!] Error benchmarking {model_path}: {e}\n")
        else:
            print(f"[!] Model not found: {model_path}\n")

    # Summary
    print("Benchmark Summary")
    print("-" * 30)
    for result in results:
        print(f"{os.path.basename(result['model_path'])}:")
        print(f"  Device: {result['device']}")
        print(f"  Time: {result['avg_time_ms']:.2f} ms")
        print(f"  FPS: {result['fps']:.2f}")
        print()

if __name__ == "__main__":
    main()
