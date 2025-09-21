#!/usr/bin/env python3
"""
Debug CULane dataset format
"""

import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from data.culane_dataset import CULaneDataset

def debug_dataset():
    """Debug dataset format"""
    print("Debugging CULane Dataset Format")
    print("=" * 40)

    try:
        config = Config()
        config.NBINS = 100
        config.MAX_LENGTH = 30

        dataset = CULaneDataset(
            root="C:/Users/alkin/Documents/projects/lanedetection/CULane",
            split="train",
            config=config,
            max_samples=5
        )

        print(f"Dataset size: {len(dataset)}")

        for i in range(min(3, len(dataset))):
            sample = dataset[i]
            print(f"\nSample {i}:")
            print(f"  Image shape: {sample['image'].shape}")
            print(f"  Image path: {sample['image_path']}")
            print(f"  Number of lanes: {len(sample['lanes'])}")

            for j, lane in enumerate(sample['lanes']):
                print(f"    Lane {j}: type={type(lane)}, len={len(lane) if hasattr(lane, '__len__') else 'N/A'}")
                if hasattr(lane, '__len__') and len(lane) > 0:
                    print(f"      First point: {lane[0]}")
                    print(f"      Last point: {lane[-1]}")
                    if isinstance(lane[0], (list, tuple)):
                        print(f"      Point format: {type(lane[0])}, len={len(lane[0])}")
                    elif isinstance(lane, torch.Tensor):
                        print(f"      Tensor shape: {lane.shape}")

        return True

    except Exception as e:
        print(f"[X] Debug failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = debug_dataset()
    exit(0 if success else 1)