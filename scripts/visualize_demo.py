#!/usr/bin/env python3
"""
LaneLM++ Visualization Demo

Shows the model generating lane predictions on real CULane images
"""

import torch
import sys
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP
from data.culane_dataset import CULaneDataset

def visualize_lanes_on_image(image, pred_lanes, gt_lanes=None, save_path=None):
    """Visualize predicted and ground truth lanes on image"""
    # Convert tensor to numpy if needed
    if torch.is_tensor(image):
        image = image.cpu().numpy()

    # Normalize image to [0, 255] if needed
    if image.dtype != np.uint8:
        image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)

    # If image is CHW, convert to HWC
    if len(image.shape) == 3 and image.shape[0] == 3:
        image = image.transpose(1, 2, 0)

    # Convert BGR to RGB for matplotlib
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.imshow(image)

    # Draw ground truth lanes (green)
    if gt_lanes:
        for lane in gt_lanes:
            if len(lane) > 0:
                lane_points = np.array(lane)
                # Convert normalized coordinates to pixel coordinates
                lane_points[:, 0] *= image.shape[1]  # x * width
                lane_points[:, 1] *= image.shape[0]  # y * height
                ax.plot(lane_points[:, 0], lane_points[:, 1], 'g-', linewidth=3, label='Ground Truth')

    # Draw predicted lanes (red)
    if pred_lanes and len(pred_lanes) > 0:
        for lane in pred_lanes:
            if len(lane) > 0:
                lane_points = np.array(lane)
                # Convert normalized coordinates to pixel coordinates
                if len(lane_points.shape) == 2:
                    lane_points[:, 0] *= image.shape[1]  # x * width
                    lane_points[:, 1] *= image.shape[0]  # y * height
                    ax.plot(lane_points[:, 0], lane_points[:, 1], 'r-', linewidth=2, label='Predicted')

    ax.set_title('LaneLM++ Predictions on CULane Data')
    ax.axis('off')

    # Add legend
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        # Remove duplicate labels
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper right')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")

    plt.close()  # Don't show, just save

def run_visualization_demo():
    """Run visualization demo with real CULane data"""
    print("LaneLM++ Visualization Demo")
    print("=" * 50)

    # Create output directory
    output_dir = Path("./demo_output")
    output_dir.mkdir(exist_ok=True)

    try:
        # Initialize config
        config = Config()
        config.DECODER_LAYERS = 2
        config.NBINS = 100
        config.HR_V2_ENABLED = False

        # Setup device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")

        # Create model
        model = LaneLMPP(config).to(device)
        model.eval()
        print("[OK] Model loaded")

        # Load dataset
        dataset = CULaneDataset(
            root="../CULane",
            split="train",
            config=config,
            max_samples=10
        )
        print(f"[OK] Loaded {len(dataset)} samples")

        # Visualize predictions
        num_samples = min(5, len(dataset))
        for i in range(num_samples):
            sample = dataset[i]
            image = sample['image'].unsqueeze(0).to(device)

            print(f"\nProcessing sample {i+1}/{num_samples}:")
            print(f"  Image: {Path(sample['image_path']).name}")
            print(f"  Ground truth lanes: {len(sample['lanes'])}")

            # Run inference
            with torch.no_grad():
                output = model(images=image, target_lanes=None, training=False)

            pred_lanes = output['pred_lanes'][0]
            gt_lanes = sample['lanes']

            print(f"  Predicted lanes: {len(pred_lanes)}")
            print(f"  Pred lanes structure: {[type(lane) for lane in pred_lanes[:2]] if pred_lanes else 'empty'}")
            print(f"  Sample pred lane: {pred_lanes[0][:3] if pred_lanes else 'empty'}")

            # Visualize
            save_path = output_dir / f"prediction_{i+1}.png" if i < 3 else None
            visualize_lanes_on_image(
                sample['image'],
                pred_lanes,
                gt_lanes,
                save_path=save_path
            )

        print(f"\nDemo completed successfully!")
        print(f"Visualizations saved to: {output_dir}")
        print("\nModel Statistics:")
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")

        return True

    except Exception as e:
        print(f"[X] Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = run_visualization_demo()
    exit(0 if success else 1)