#!/usr/bin/env python3
"""
Simple GPU Training with Synthetic Data
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import time
import numpy as np

# Add project root to path
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP

def generate_synthetic_lanes(batch_size, max_lanes=4, max_points=30):
    """Generate synthetic lane data for testing"""
    lanes_batch = []

    for _ in range(batch_size):
        num_lanes = np.random.randint(1, max_lanes + 1)
        lanes = []

        for lane_idx in range(num_lanes):
            # Generate a curved lane
            num_points = np.random.randint(10, max_points)
            y_coords = np.linspace(0.1, 0.9, num_points)

            # Add some curve
            x_coords = 0.3 + 0.4 * (lane_idx / max_lanes) + 0.1 * np.sin(y_coords * np.pi * 2)

            # Add some noise
            x_coords += np.random.normal(0, 0.02, num_points)
            y_coords += np.random.normal(0, 0.02, num_points)

            # Clip to valid range
            x_coords = np.clip(x_coords, 0.05, 0.95)
            y_coords = np.clip(y_coords, 0.05, 0.95)

            # Create lane coordinates - each point is (x, y) tuple
            lane = []
            for x, y in zip(x_coords, y_coords):
                lane.append((float(x), float(y)))
            lanes.append(lane)

        lanes_batch.append(lanes)

    return lanes_batch

def train_epoch(model, optimizer, criterion, device, scaler, batch_size, epoch):
    """Train one epoch with synthetic data"""
    model.train()
    total_loss = 0.0
    num_batches = 0

    print(f"\nEpoch {epoch + 1} Training:")
    print("-" * 30)

    # Generate synthetic batches
    num_batches_per_epoch = 20

    for batch_idx in range(num_batches_per_epoch):
        batch_start_time = time.time()

        # Generate synthetic data
        target_lanes = generate_synthetic_lanes(batch_size)
        images = torch.randn(batch_size, 3, 590, 1640).to(device)

        # Debug lane format
        if batch_idx == 0:
            print(f"Target lanes format:")
            for i, lanes in enumerate(target_lanes):
                print(f"  Sample {i}: {len(lanes)} lanes")
                for j, lane in enumerate(lanes[:2]):  # Show first 2 lanes
                    print(f"    Lane {j}: type={type(lane)}, len={len(lane)}")
                    if len(lane) > 0:
                        print(f"      First point: {lane[0]} (type: {type(lane[0])})")
                        if len(lane) > 1:
                            print(f"      Second point: {lane[1]} (type: {type(lane[1])})")
                    break

        # Clear gradients
        optimizer.zero_grad(set_to_none=True)

        try:
            # Mixed precision training
            with autocast():
                # Forward pass
                output = model(
                    images=images,
                    target_lanes=target_lanes,
                    training=True
                )

                # Calculate loss
                loss = output['losses']['total_loss']

            # Backward pass with gradient scaling
            scaler.scale(loss).backward()

            # Gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Update weights
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            num_batches += 1

            # Print progress
            batch_time = time.time() - batch_start_time
            if batch_idx % 5 == 0:
                print(f"  Batch {batch_idx:2d} | Loss: {loss.item():.4f} | Time: {batch_time:.3f}s | GPU: {torch.cuda.memory_allocated()/1024**3:.2f}GB")

        except RuntimeError as e:
            if 'out of memory' in str(e):
                print(f"[!] GPU OOM in batch {batch_idx}, skipping...")
                torch.cuda.empty_cache()
                continue
            else:
                raise e

        # Clean up GPU memory periodically
        if batch_idx % 10 == 0:
            torch.cuda.empty_cache()

    avg_loss = total_loss / num_batches if num_batches > 0 else 0

    print(f"\nEpoch {epoch + 1} Summary:")
    print(f"  Average Loss: {avg_loss:.4f}")
    print(f"  Total Batches: {num_batches}")
    print(f"  GPU Memory Used: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    return avg_loss

def main():
    """Main training function"""
    print("LaneLM++ Simple GPU Training")
    print("=" * 50)

    try:
        # Check CUDA
        if not torch.cuda.is_available():
            print("[X] CUDA not available!")
            return False

        device = torch.device('cuda')
        print(f"[OK] Using device: {torch.cuda.get_device_name(0)}")

        # Setup config
        config = Config()
        config.NBINS = 100
        config.MAX_LENGTH = 30
        config.DECODER_LAYERS = 4
        config.BATCH_SIZE = 4
        config.LEARNING_RATE = 1e-4
        config.HR_V2_ENABLED = False
        config.LANE_IOU_WEIGHT = 0.0
        config.ROW_CONSISTENCY_WEIGHT = 0.0
        config.CE_WEIGHT = 1.0

        print(f"\nTraining Configuration:")
        print(f"  Batch Size: {config.BATCH_SIZE}")
        print(f"  Learning Rate: {config.LEARNING_RATE}")
        print(f"  NBINS: {config.NBINS}")

        # Create model
        print("\nCreating model...")
        model = LaneLMPP(config).to(device)
        print(f"[OK] Model created: {sum(p.numel() for p in model.parameters()):,} parameters")
        print(f"[OK] Model on GPU: {next(model.parameters()).is_cuda}")

        # Create optimizer
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=0.01,
            fused=True
        )
        print("[OK] Created AdamW optimizer")

        # Create gradient scaler
        scaler = GradScaler()
        print("[OK] Created gradient scaler")

        # Training loop
        print("\nStarting training...")
        num_epochs = 5
        best_loss = float('inf')

        for epoch in range(num_epochs):
            print(f"\n{'='*60}")
            print(f"EPOCH {epoch + 1}/{num_epochs}")
            print(f"{'='*60}")

            # Train
            train_loss = train_epoch(
                model, optimizer, model.criterion, device,
                scaler, config.BATCH_SIZE, epoch
            )

            # Save best model
            if train_loss < best_loss:
                best_loss = train_loss
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_loss': best_loss,
                }, 'simple_best_model.pth')
                print(f"[!] Saved best model with loss: {best_loss:.4f}")

            # Clear memory
            torch.cuda.empty_cache()

        print(f"\n{'='*60}")
        print("TRAINING COMPLETED!")
        print(f"{'='*60}")
        print(f"Best Loss: {best_loss:.4f}")
        print(f"Model saved to: simple_best_model.pth")

        return True

    except Exception as e:
        print(f"[X] Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)