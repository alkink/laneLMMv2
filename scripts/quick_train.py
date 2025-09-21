#!/usr/bin/env python3
"""
Quick training test for LaneLM++
"""

import torch
import sys
import os
from torch.utils.data import DataLoader
import torch.optim as optim

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP
from data.culane_dataset import CULaneDataset

def collate_fn(batch):
    """Custom collate function for variable-length lane data"""
    images = torch.stack([item['image'] for item in batch])

    # Handle variable number of lanes
    lanes = [item['lanes'] for item in batch]

    return {
        'image': images,
        'lanes': lanes,
        'image_path': [item['image_path'] for item in batch]
    }

def quick_training_test():
    """Quick training test to verify the training pipeline"""
    print("LaneLM++ Quick Training Test")
    print("=" * 40)

    try:
        # Setup config
        config = Config()
        config.DECODER_LAYERS = 2
        config.NBINS = 100
        config.BATCH_SIZE = 2
        config.LEARNING_RATE = 1e-3
        config.HR_V2_ENABLED = False  # Disable for now to avoid issues
        config.CE_WEIGHT = 1.0
        config.LANE_IOU_WEIGHT = 0.0  # Disable for now
        config.ROW_CONSISTENCY_WEIGHT = 0.0  # Disable for now

        # Setup device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")

        # Create model
        model = LaneLMPP(config).to(device)
        print(f"[OK] Model created: {sum(p.numel() for p in model.parameters()):,} parameters")

        # Create optimizer
        optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

        # Create dataset (small subset for testing)
        dataset = CULaneDataset(
            root="../CULane",
            split="train",
            config=config,
            max_samples=20
        )
        print(f"[OK] Dataset: {len(dataset)} samples")

        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_fn
        )

        # Training loop
        model.train()
        total_loss = 0.0
        num_batches = 0

        print("\nStarting training test...")
        for epoch in range(2):  # 2 epochs for testing
            epoch_loss = 0.0
            batch_count = 0

            for batch_idx, batch in enumerate(dataloader):
                images = batch['image'].to(device)
                target_lanes = batch['lanes']

                optimizer.zero_grad()

                try:
                    # Forward pass
                    output = model(
                        images=images,
                        target_lanes=target_lanes,
                        training=True
                    )

                    # Backward pass
                    loss = output['losses']['total_loss']
                    loss.backward()
                    optimizer.step()

                    epoch_loss += loss.item()
                    batch_count += 1
                    total_loss += loss.item()
                    num_batches += 1

                    if batch_idx % 2 == 0:
                        print(f"  Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")

                except Exception as e:
                    print(f"  [X] Batch {batch_idx} failed: {e}")
                    continue

            avg_epoch_loss = epoch_loss / batch_count if batch_count > 0 else 0
            print(f"Epoch {epoch+1} completed - Avg Loss: {avg_epoch_loss:.4f}")

        # Test inference
        print("\nTesting inference after training...")
        model.eval()
        with torch.no_grad():
            test_batch = next(iter(dataloader))
            test_images = test_batch['image'][:1].to(device)
            output = model(images=test_images, target_lanes=None, training=False)
            print(f"[OK] Inference successful - Generated {len(output['pred_lanes'][0])} lane points")

        # Summary
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        print(f"\nTraining Test Summary:")
        print(f"  Total batches processed: {num_batches}")
        print(f"  Average loss: {avg_loss:.4f}")
        print(f"  Training status: {'✅ SUCCESS' if num_batches > 0 else '❌ FAILED'}")

        return num_batches > 0

    except Exception as e:
        print(f"[X] Training test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = quick_training_test()
    exit(0 if success else 1)