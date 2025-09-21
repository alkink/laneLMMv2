#!/usr/bin/env python3
"""
Debug script for HallucinationRemovalV2
"""

import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.heads.hallucination_removal_v2 import HallucinationRemovalV2

def test_hr_v2():
    print("Testing HallucinationRemovalV2...")

    # Create HR v2 instance
    hr_v2 = HallucinationRemovalV2()

    # Test with sample data
    lanes = [
        [(0.1, 0.1), (0.5, 0.5), (0.9, 0.9)],  # Good lane
        [(0.1, 0.1), (0.2, 0.9), (0.3, 0.1)],  # Anomalous lane
        [(0.1, 0.1), (0.9, 0.9)],  # Short lane
    ]

    uncertainties = [
        torch.tensor([0.1, 0.2, 0.1]),
        torch.tensor([0.8, 0.7, 0.9]),
        torch.tensor([0.1, 0.2]),
    ]

    try:
        filtered_lanes = hr_v2(lanes, uncertainties)
        print(f"Input lanes: {len(lanes)}")
        print(f"Filtered lanes: {len(filtered_lanes)}")
        print("Test successful!")
        return True
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_hr_v2()
    exit(0 if success else 1)