#!/usr/bin/env python3
"""
LaneLM++ GPU Training Script

Optimized for GPU training with proper memory management
"""

import torch
import sys
import os
import gc
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import torch.nn as nn
import time

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP
from data.culane_dataset import CULaneDataset

def setup_gpu_environment():
    """Setup GPU environment with optimizations"""
    print("Setting up GPU Environment")
    print("=" * 40)

    # Check CUDA availability
    if not torch.cuda.is_available():
        print("[X] CUDA not available!")
        return None

    # Set device
    device = torch.device('cuda')
    print(f"[OK] Using device: {torch.cuda.get_device_name(0)}")
    print(f"[OK] CUDA Version: {torch.version.cuda}")
    print(f"[OK] PyTorch CUDA: {torch.version.cuda}")

    # Enable cudNN benchmarking
    torch.backends.cudnn.benchmark = True
    print("[OK] Enabled cuDNN benchmarking")

    # Set memory allocation strategy
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    print("[OK] Set memory allocation strategy")

    return device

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

def create_dataloader(dataset, batch_size, num_workers=2):
    """Create optimized dataloader for GPU"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,  # Important for GPU
        persistent_workers=True if num_workers > 0 else False,
        collate_fn=collate_fn
    )

def train_epoch(model, dataloader, optimizer, criterion, device, scaler, epoch):
    """Train one epoch with GPU optimizations"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    epoch_start_time = time.time()

    print(f"\nEpoch {epoch + 1} Training:")
    print("-" * 30)

    for batch_idx, batch in enumerate(dataloader):
        batch_start_time = time.time()

        # Move data to GPU
        images = batch['image'].to(device, non_blocking=True)
        target_lanes = batch['lanes']

        # Clear gradients
        optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()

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
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx:3d} | Loss: {loss.item():.4f} | Time: {batch_time:.3f}s")

        except RuntimeError as e:
            if 'out of memory' in str(e):
                print(f"[!] GPU OOM in batch {batch_idx}, skipping...")
                torch.cuda.empty_cache()
                continue
            else:
                raise e

        # Clean up GPU memory periodically
        if batch_idx % 50 == 0:
            torch.cuda.empty_cache()

    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    epoch_time = time.time() - epoch_start_time

    print(f"\nEpoch {epoch + 1} Summary:")
    print(f"  Average Loss: {avg_loss:.4f}")
    print(f"  Total Batches: {num_batches}")
    print(f"  Epoch Time: {epoch_time:.2f}s")
    print(f"  GPU Memory Used: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    return avg_loss

def validate_epoch(model, dataloader, device):
    """Validate one epoch"""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    print(f"\nValidation:")
    print("-" * 30)

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            images = batch['image'].to(device, non_blocking=True)
            target_lanes = batch['lanes']

            try:
                with autocast():
                    output = model(
                        images=images,
                        target_lanes=target_lanes,
                        training=True
                    )
                    loss = output['losses']['total_loss']

                total_loss += loss.item()
                num_batches += 1

                if batch_idx % 5 == 0:
                    print(f"  Val Batch {batch_idx:3d} | Loss: {loss.item():.4f}")

            except RuntimeError as e:
                if 'out of memory' in str(e):
                    print(f"[!] GPU OOM in validation batch {batch_idx}, skipping...")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e

    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    print(f"\nValidation Loss: {avg_loss:.4f}")

    return avg_loss

def main():
    """Main training function"""
    print("LaneLM++ GPU Training")
    print("=" * 50)

    try:
        # Setup GPU environment
        device = setup_gpu_environment()
        if device is None:
            return False

        # Setup config for GPU training
        config = Config()
        config.NBINS = 100  # Smaller for GPU memory
        config.MAX_LENGTH = 30
        config.DECODER_LAYERS = 4
        config.BATCH_SIZE = 4  # Smaller batch size for GPU
        config.LEARNING_RATE = 1e-4
        config.HR_V2_ENABLED = False  # Disable for memory
        config.LANE_IOU_WEIGHT = 0.0
        config.ROW_CONSISTENCY_WEIGHT = 0.0
        config.CE_WEIGHT = 1.0

        print(f"\nTraining Configuration:")
        print(f"  Batch Size: {config.BATCH_SIZE}")
        print(f"  Learning Rate: {config.LEARNING_RATE}")
        print(f"  NBINS: {config.NBINS}")
        print(f"  Max Length: {config.MAX_LENGTH}")

        # Create model
        print("\nCreating model...")
        model = LaneLMPP(config).to(device)
        print(f"[OK] Model created: {sum(p.numel() for p in model.parameters()):,} parameters")
        print(f"[OK] Model on GPU: {next(model.parameters()).is_cuda}")

        # Create optimizer with GPU-friendly settings
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=0.01,
            fused=True  # Fused implementation for GPU
        )
        print("[OK] Created AdamW optimizer with fused implementation")

        # Create learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=10,  # 10 epochs
            eta_min=1e-6
        )
        print("[OK] Created learning rate scheduler")

        # Create gradient scaler for mixed precision
        scaler = GradScaler()
        print("[OK] Created gradient scaler for mixed precision")

        # Create datasets
        print("\nCreating datasets...")
        train_dataset = CULaneDataset(
            root="C:/Users/alkin/Documents/projects/lanedetection/CULane",
            split="train",
            config=config,
            max_samples=100  # Limited for testing
        )
        print(f"[OK] Train dataset: {len(train_dataset)} samples")

        val_dataset = CULaneDataset(
            root="C:/Users/alkin/Documents/projects/lanedetection/CULane",
            split="val",
            config=config,
            max_samples=50  # Limited for testing
        )
        print(f"[OK] Validation dataset: {len(val_dataset)} samples")

        # Create dataloaders
        print("\nCreating dataloaders...")
        train_loader = create_dataloader(
            train_dataset,
            batch_size=config.BATCH_SIZE,
            num_workers=2
        )
        print(f"[OK] Train loader created")

        # Create validation loader only if we have validation data
        val_loader = None
        if len(val_dataset) > 0:
            val_loader = create_dataloader(
                val_dataset,
                batch_size=config.BATCH_SIZE,
                num_workers=1
            )
            print(f"[OK] Validation loader created")
        else:
            print("[!] No validation data available, using train data for validation")
            # Use part of training data for validation
            val_size = min(20, len(train_dataset))
            val_subset = torch.utils.data.Subset(train_dataset, range(val_size))
            val_loader = create_dataloader(
                val_subset,
                batch_size=config.BATCH_SIZE,
                num_workers=1
            )

        # Training loop
        print("\nStarting training...")
        num_epochs = 5
        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            print(f"\n{'='*60}")
            print(f"EPOCH {epoch + 1}/{num_epochs}")
            print(f"{'='*60}")

            # Train
            train_loss = train_epoch(model, train_loader, optimizer, model.criterion, device, scaler, epoch)

            # Validate
            val_loss = validate_epoch(model, val_loader, device)

            # Update learning rate
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Learning Rate: {current_lr:.6f}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                    'best_val_loss': best_val_loss,
                    'config': config
                }, 'best_model.pth')
                print(f"[!] Saved best model with validation loss: {best_val_loss:.4f}")

            # Clear memory
            torch.cuda.empty_cache()
            gc.collect()

        print(f"\n{'='*60}")
        print("TRAINING COMPLETED!")
        print(f"{'='*60}")
        print(f"Best Validation Loss: {best_val_loss:.4f}")
        print(f"Model saved to: best_model.pth")

        return True

    except Exception as e:
        print(f"[X] Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)