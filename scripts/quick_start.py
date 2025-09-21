"""
LaneLM++ Quick Start Script

Quick setup and testing script for LaneLM++.
Sets up the environment, tests the model, and provides sample usage.
"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import LaneLMPP
from configs.config import Config
from utils.metrics import LaneMetrics
from data import create_dataset
from utils.logger import setup_logger

def parse_args():
    parser = argparse.ArgumentParser(description='LaneLM++ Quick Start')
    parser.add_argument('--mode', type=str, default='test',
                       choices=['test', 'setup', 'train_sample', 'demo'],
                       help='Mode to run')
    parser.add_argument('--dataset_root', type=str, default='../CULane',
                       help='Dataset root directory')
    parser.add_argument('--output_dir', type=str, default='./quick_start_output',
                       help='Output directory')
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU ID to use')
    return parser.parse_args()

def test_model_setup(args):
    """Test model setup and basic functionality"""
    print("Testing LaneLM++ model setup...")

    # Setup logger
    logger = setup_logger('test', args.output_dir)

    # Initialize config
    config = Config()
    config.DECODER_LAYERS = 2  # Use smaller model for testing
    config.NBINS = 100  # Smaller vocab for testing

    # Test device
    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize model
    try:
        model = LaneLMPP(config)
        model = model.to(device)
        print("[OK] Model initialized successfully")

        # Test forward pass
        batch_size = 2
        img_height, img_width = 590, 1640
        images = torch.randn(batch_size, 3, img_height, img_width, device=device)
        target_lanes = [
            [(0.1, 0.1), (0.5, 0.5), (0.9, 0.9)],
            [(0.2, 0.2), (0.8, 0.8)]
        ]

        # Training mode
        model.train()
        try:
            output = model(images=images, target_lanes=target_lanes, training=True)
            loss = output['losses']['total_loss']
            print(f"[OK] Training forward pass successful, loss: {loss.item():.4f}")
        except Exception as e:
            print(f"[X] Training forward pass failed: {e}")
            import traceback
            traceback.print_exc()
            raise

        # Inference mode
        model.eval()
        with torch.no_grad():
            output = model(images=images, target_lanes=None, training=False)
            print(f"[OK] Inference forward pass successful")
            print(f"  Generated {len(output['pred_lanes'])} lane predictions")

        # Test prompting
        keypoints = [
            [(0.1, 0.1), (0.9, 0.9)],
            [(0.5, 0.5)]
        ]
        prompt_output = model.prompt_generation(images, keypoints)
        print(f"[OK] Prompt generation successful")

        # Model statistics
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")

        logger.info("Model test completed successfully")
        return True

    except Exception as e:
        print(f"[X] Model test failed: {e}")
        logger.error(f"Model test failed: {e}")
        return False

def test_dataset_setup(args):
    """Test dataset loading and functionality"""
    print("\nTesting dataset setup...")

    logger = setup_logger('dataset', args.output_dir)

    try:
        # Initialize config
        config = Config()

        # Test dataset creation
        dataset = create_dataset(
            dataset_name='CULane',
            root=args.dataset_root,
            split='train',
            config=config,
            max_samples=10  # Test with small subset
        )

        print(f"[OK] Dataset created successfully")
        print(f"  Dataset size: {len(dataset)}")

        # Test data loading
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"[OK] Sample loaded successfully")
            print(f"  Image shape: {sample['image'].shape}")
            print(f"  Number of lanes: {len(sample['lanes'])}")
            print(f"  Image path: {sample['image_path']}")

            # Test batch loading
            from torch.utils.data import DataLoader
            loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)

            for batch in loader:
                images = batch['image']
                lanes = batch['lanes']
                print(f"[OK] Batch loaded successfully")
                print(f"  Batch image shape: {images.shape}")
                print(f"  Batch lanes count: {[len(l) for l in lanes]}")
                break

        # Test metrics
        metrics = LaneMetrics()
        pred_lanes = [[[(0.1, 0.1), (0.9, 0.9)]]]
        gt_lanes = [[[(0.1, 0.1), (0.9, 0.9)]]]
        computed_metrics = metrics.compute_metrics(pred_lanes, gt_lanes)
        print(f"[OK] Metrics computation successful")
        print(f"  F1 Score: {computed_metrics['f1_score']:.4f}")

        logger.info("Dataset test completed successfully")
        return True

    except Exception as e:
        print(f"[X] Dataset test failed: {e}")
        logger.error(f"Dataset test failed: {e}")
        return False

def test_training_sample(args):
    """Test training with a small sample"""
    print("\nTesting training pipeline...")

    logger = setup_logger('training', args.output_dir)

    try:
        # Initialize config
        config = Config()
        config.DECODER_LAYERS = 2
        config.NBINS = 100
        config.BATCH_SIZE = 2
        config.LEARNING_RATE = 1e-3
        config.NUM_EPOCHS = 2

        # Setup device
        device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')

        # Create model
        model = LaneLMPP(config).to(device)

        # Create optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

        # Create dataset (small subset)
        dataset = create_dataset(
            dataset_name='CULane',
            root=args.dataset_root,
            split='train',
            config=config,
            max_samples=20
        )

        if len(dataset) == 0:
            print("⚠ No training data available, creating synthetic data")
            # Create synthetic data
            class SyntheticDataset:
                def __init__(self, size=10):
                    self.size = size

                def __len__(self):
                    return self.size

                def __getitem__(self, idx):
                    image = torch.randn(3, 590, 1640)
                    lanes = [[(0.1, 0.1), (0.9, 0.9)]]
                    return {'image': image, 'lanes': lanes}

            dataset = SyntheticDataset(20)

        # Create data loader
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=0
        )

        print(f"[OK] Starting training with {len(dataset)} samples")

        # Training loop
        model.train()
        for epoch in range(config.NUM_EPOCHS):
            total_loss = 0.0
            num_batches = 0

            for batch_idx, batch in enumerate(loader):
                images = batch['image'].to(device)
                target_lanes = batch['lanes']

                optimizer.zero_grad()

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

                total_loss += loss.item()
                num_batches += 1

                if batch_idx % 5 == 0:
                    print(f"  Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")

            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            print(f"[OK] Epoch {epoch+1} completed, Average Loss: {avg_loss:.4f}")

        # Test evaluation
        model.eval()
        with torch.no_grad():
            sample_batch = next(iter(loader))
            images = sample_batch['image'][:1].to(device)  # Single sample
            output = model(images=images, target_lanes=None, training=False)
            print(f"[OK] Evaluation completed, generated {len(output['pred_lanes'])} predictions")

        logger.info("Training test completed successfully")
        return True

    except Exception as e:
        print(f"[X] Training test failed: {e}")
        logger.error(f"Training test failed: {e}")
        return False

def run_demo(args):
    """Run a quick demonstration"""
    print("\nRunning LaneLM++ demonstration...")

    logger = setup_logger('demo', args.output_dir)

    try:
        # Initialize config
        config = Config()
        config.DECODER_LAYERS = 2
        config.NBINS = 100

        # Setup device
        device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')

        # Create model
        model = LaneLMPP(config).to(device)
        model.eval()

        # Create synthetic input
        batch_size = 1
        images = torch.randn(batch_size, 3, 590, 1640, device=device)

        print("1. Standard inference:")
        with torch.no_grad():
            output = model(images=images, target_lanes=None, training=False)
            print(f"   Generated {len(output['pred_lanes'][0])} lane points")

        print("2. Prompted inference:")
        keypoints = [[(0.1, 0.1), (0.9, 0.9)]]
        with torch.no_grad():
            prompt_output = model.prompt_generation(images, keypoints)
            print(f"   Generated {len(prompt_output['pred_lanes'][0])} lane points with prompts")

        print("3. Metrics demonstration:")
        metrics = LaneMetrics()
        pred_lanes = [[[(0.1, 0.1), (0.5, 0.5), (0.9, 0.9)]]]
        gt_lanes = [[[(0.1, 0.1), (0.5, 0.5), (0.9, 0.9)]]]
        computed_metrics = metrics.compute_metrics(pred_lanes, gt_lanes)
        print(f"   F1 Score: {computed_metrics['f1_score']:.4f}")
        print(f"   Precision: {computed_metrics['precision']:.4f}")
        print(f"   Recall: {computed_metrics['recall']:.4f}")

        # Create output summary
        os.makedirs(args.output_dir, exist_ok=True)
        summary_file = os.path.join(args.output_dir, 'demo_summary.txt')
        with open(summary_file, 'w') as f:
            f.write("LaneLM++ Quick Start Demo Summary\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Model Configuration:\n")
            f.write(f"  Decoder Layers: {config.DECODER_LAYERS}\n")
            f.write(f"  Vocab Size: {config.NBINS + 4}\n")
            f.write(f"  Device: {device}\n\n")
            f.write(f"Test Results:\n")
            f.write(f"  Standard inference: [OK]\n")
            f.write(f"  Prompted inference: [OK]\n")
            f.write(f"  Metrics computation: [OK]\n")
            f.write(f"  F1 Score: {computed_metrics['f1_score']:.4f}\n")

        print(f"[OK] Demo summary saved to {summary_file}")
        logger.info("Demo completed successfully")

        return True

    except Exception as e:
        print(f"[X] Demo failed: {e}")
        logger.error(f"Demo failed: {e}")
        return False

def check_dependencies():
    """Check if all required dependencies are available"""
    print("Checking dependencies...")

    required_packages = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'cv2': 'OpenCV',
        'PIL': 'Pillow',
        'matplotlib': 'Matplotlib'
    }

    missing_packages = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"[OK] {name}")
        except ImportError:
            print(f"[X] {name} - Missing")
            missing_packages.append(name)

    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Please install missing dependencies with:")
        print("pip install -r requirements.txt")
        return False

    print("[OK] All dependencies available")
    return True

def main():
    args = parse_args()

    print("LaneLM++ Quick Start")
    print("=" * 50)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    success = True

    # Check dependencies
    if not check_dependencies():
        success = False

    # Run requested mode
    if args.mode == 'test':
        if not test_model_setup(args):
            success = False
        if not test_dataset_setup(args):
            success = False

    elif args.mode == 'setup':
        print("Setup mode - checking basic functionality")
        if not test_model_setup(args):
            success = False

    elif args.mode == 'train_sample':
        if not test_model_setup(args):
            success = False
        if not test_training_sample(args):
            success = False

    elif args.mode == 'demo':
        if not test_model_setup(args):
            success = False
        if not run_demo(args):
            success = False

    # Summary
    print("\n" + "=" * 50)
    if success:
        print("[OK] All tests completed successfully!")
        print(f"\nNext steps:")
        print("1. Extract your dataset using: python scripts/setup_data.py --extract_all --verify")
        print("2. Start training: python scripts/train.py --dataset CULane --data_root ./CULane")
        print("3. Run evaluation: python scripts/evaluate.py --checkpoint ./checkpoints/best_model.pth")
        print("4. Try the demo: python scripts/demo.py --checkpoint ./checkpoints/best_model.pth")
    else:
        print("[X] Some tests failed. Please check the error messages above.")

    return 0 if success else 1

if __name__ == '__main__':
    exit(main())