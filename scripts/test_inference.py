#!/usr/bin/env python3
"""
Test script for LaneLM++ inference with real CULane data
"""

import torch
import sys
import os
import cv2
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP
from data.culane_dataset import CULaneDataset

def test_inference_with_real_data():
    """Test inference with real CULane images"""
    print("Testing LaneLM++ inference with real CULane data...")

    try:
        # Initialize config
        config = Config()
        config.DECODER_LAYERS = 2
        config.NBINS = 100
        config.HR_V2_ENABLED = False  # Disable HR v2 for now

        # Setup device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")

        # Create model
        model = LaneLMPP(config).to(device)
        model.eval()
        print("[OK] Model initialized successfully")

        # Load dataset (small subset)
        dataset = CULaneDataset(
            root="../CULane",
            split="train",
            config=config,
            max_samples=5
        )
        print(f"[OK] Loaded dataset with {len(dataset)} samples")

        # Test inference on real images
        successful_inferences = 0
        for i in range(min(3, len(dataset))):
            try:
                sample = dataset[i]
                image = sample['image'].unsqueeze(0).to(device)  # Add batch dim

                print(f"\nTesting inference on sample {i+1}:")
                print(f"  Image shape: {image.shape}")
                print(f"  Ground truth lanes: {len(sample['lanes'])}")

                # Run inference
                with torch.no_grad():
                    output = model(images=image, target_lanes=None, training=False)

                print(f"  Generated lanes: {len(output['pred_lanes'][0])}")
                print(f"  Generated tokens shape: {output['generated_tokens'].shape}")

                successful_inferences += 1

            except Exception as e:
                print(f"  [X] Inference failed on sample {i+1}: {e}")
                continue

        print(f"\nInference test completed:")
        print(f"  Successful inferences: {successful_inferences}/3")
        print(f"  Success rate: {successful_inferences/3*100:.1f}%")

        if successful_inferences >= 2:
            print("[OK] Inference test successful!")
            return True
        else:
            print("[X] Inference test failed (too many errors)")
            return False

    except Exception as e:
        print(f"[X] Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_inference_with_real_data()
    exit(0 if success else 1)