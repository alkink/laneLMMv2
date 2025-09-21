#!/usr/bin/env python3
"""
LaneLM++ Deployment Example
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from scripts.inference import LaneLMPPInference

def main():
    print("LaneLM++ Deployment Example")
    print("=" * 40)

    # Initialize inference with TorchScript model
    model_path = "models/simple_best_model_torchscript.pt"
    if not os.path.exists(model_path):
        print(f"[!] Model not found: {model_path}")
        return

    inference = LaneLMPPInference(model_path, device='auto')

    # Example images (replace with actual paths)
    test_images = [
        "example_image.jpg"
    ]

    # Process images
    results = inference.predict_batch(test_images)

    # Display results
    for result in results:
        if 'error' in result:
            print(f"[!] Error in {result['image_path']}: {result['error']}")
        else:
            lanes = result['pred_lanes']
            print(f"Image: {result['image_path']}")
            print(f"  Device: {result['model_device']}")
            print(f"  Detected lanes: {len(lanes)}")
            for i, lane in enumerate(lanes[:3]):  # Show first 3 lanes
                if lane:
                    print(f"    Lane {i}: {len(lane)} points")
                    print(f"      First: {lane[0]}")

if __name__ == "__main__":
    main()
