"""
LaneLM++ Training Script

Training script for LaneLM++ model with mixed prompting strategy.
Supports multiple datasets and comprehensive logging.
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from typing import Dict, List, Optional
import json
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import LaneLMPP
from configs.config import Config
from data.dataset import LaneDataset  # To be implemented
from utils.metrics import LaneMetrics  # To be implemented
from utils.logger import setup_logger  # To be implemented

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train LaneLM++ model')

    # Dataset settings
    parser.add_argument('--dataset', type=str, default='CULane',
                       choices=['CULane', 'TuSimple', 'LLAMAS'],
                       help='Dataset name')
    parser.add_argument('--data_root', type=str, default='./data',
                       help='Dataset root directory')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for training')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')

    # Model settings
    parser.add_argument('--encoder_name', type=str, default='dla34',
                       help='Visual encoder name')
    parser.add_argument('--encoder_frozen', action='store_true',
                       help='Freeze visual encoder')
    parser.add_argument('--decoder_layers', type=int, default=6,
                       help='Number of decoder layers')
    parser.add_argument('--decoder_dim', type=int, default=256,
                       help='Decoder dimension')
    parser.add_argument('--nbins', type=int, default=800,
                       help='Number of bins for tokenization')

    # Training settings
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                       help='Number of warmup epochs')
    parser.add_argument('--mixed_prompt_prob', type=float, default=0.5,
                       help='Probability of using prompts during training')

    # Loss weights
    parser.add_argument('--ce_weight', type=float, default=1.0,
                       help='Cross-entropy loss weight')
    parser.add_argument('--lane_iou_weight', type=float, default=0.5,
                       help='LaneIoU regularizer weight')
    parser.add_argument('--row_consistency_weight', type=float, default=0.3,
                       help='Row consistency loss weight')

    # Output settings
    parser.add_argument('--output_dir', type=str, default='./outputs',
                       help='Output directory')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                       help='Checkpoint directory')
    parser.add_argument('--log_dir', type=str, default='./logs',
                       help='Tensorboard log directory')
    parser.add_argument('--save_interval', type=int, default=10,
                       help='Checkpoint saving interval (epochs)')
    parser.add_argument('--eval_interval', type=int, default=5,
                       help='Evaluation interval (epochs)')

    # Hardware settings
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU ID to use')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')

    return parser.parse_args()

class LaneLMPPTrainer:
    """LaneLM++ Trainer"""
    def __init__(self, config: Config, args):
        self.config = config
        self.args = args
        self.device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')

        # Setup logging
        self.logger = setup_logger('train', args.log_dir)
        self.writer = SummaryWriter(os.path.join(args.log_dir, 'tensorboard'))

        # Setup directories
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        os.makedirs(args.log_dir, exist_ok=True)

        # Initialize model
        self.model = LaneLMPP(config).to(self.device)
        self.logger.info(f"Model initialized with {sum(p.numel() for p in self.model.parameters())} parameters")

        # Setup optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )

        # Setup scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=args.epochs,
            eta_min=args.lr * 0.01
        )

        # Setup datasets
        self.train_dataset = LaneDataset(
            root=args.data_root,
            dataset_name=args.dataset,
            split='train',
            config=config
        )
        self.val_dataset = LaneDataset(
            root=args.data_root,
            dataset_name=args.dataset,
            split='val',
            config=config
        )

        # Setup data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True
        )

        # Setup metrics
        self.metrics = LaneMetrics()

        # Training state
        self.current_epoch = 0
        self.best_f1 = 0.0
        self.global_step = 0

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        epoch_losses = {
            'total_loss': 0.0,
            'ce_loss': 0.0,
            'lane_iou_loss': 0.0,
            'row_consistency_loss': 0.0,
            'prompt_consistency_loss': 0.0
        }

        for batch_idx, batch in enumerate(self.train_loader):
            # Move data to device
            images = batch['image'].to(self.device)
            target_lanes = batch['lanes']  # List of lane coordinates

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass
            output = self.model(
                images=images,
                target_lanes=target_lanes,
                training=True
            )

            # Backward pass
            total_loss = output['losses']['total_loss']
            total_loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Update weights
            self.optimizer.step()

            # Update metrics
            for key in epoch_losses:
                if key in output['losses']:
                    epoch_losses[key] += output['losses'][key].item()

            self.global_step += 1

            # Log batch
            if batch_idx % 100 == 0:
                self.logger.info(
                    f"Epoch [{self.current_epoch}/{self.args.epochs}] "
                    f"Batch [{batch_idx}/{len(self.train_loader)}] "
                    f"Loss: {total_loss.item():.4f}"
                )

                # Log to tensorboard
                self.writer.add_scalar('train/batch_loss', total_loss.item(), self.global_step)

        # Average losses
        num_batches = len(self.train_loader)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches

        return epoch_losses

    def validate(self) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        val_metrics = {
            'f1_score': 0.0,
            'precision': 0.0,
            'recall': 0.0
        }

        all_pred_lanes = []
        all_gt_lanes = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                images = batch['image'].to(self.device)
                target_lanes = batch['lanes']

                # Forward pass
                output = self.model(
                    images=images,
                    target_lanes=None,
                    training=False
                )

                # Collect predictions
                all_pred_lanes.extend(output['pred_lanes'])
                all_gt_lanes.extend(target_lanes)

        # Compute metrics
        val_metrics = self.metrics.compute_metrics(all_pred_lanes, all_gt_lanes)

        return val_metrics

    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_f1': self.best_f1,
            'config': self.config.to_dict(),
            'args': vars(self.args)
        }

        # Save regular checkpoint
        checkpoint_path = os.path.join(
            self.args.checkpoint_dir,
            f'checkpoint_epoch_{self.current_epoch}.pth'
        )
        torch.save(checkpoint, checkpoint_path)

        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.args.checkpoint_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            self.logger.info(f"New best model saved with F1: {self.best_f1:.4f}")

    def train(self):
        """Main training loop"""
        self.logger.info("Starting training...")

        for epoch in range(self.args.epochs):
            self.current_epoch = epoch

            # Warmup learning rate
            if epoch < self.args.warmup_epochs:
                lr = self.args.lr * (epoch + 1) / self.args.warmup_epochs
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = lr

            # Train epoch
            train_losses = self.train_epoch()

            # Validate
            if epoch % self.args.eval_interval == 0:
                val_metrics = self.validate()

                # Log metrics
                self.logger.info(
                    f"Epoch [{epoch}/{self.args.epochs}] "
                    f"Train Loss: {train_losses['total_loss']:.4f} "
                    f"Val F1: {val_metrics['f1_score']:.4f}"
                )

                # Log to tensorboard
                self.writer.add_scalar('train/epoch_loss', train_losses['total_loss'], epoch)
                self.writer.add_scalar('val/f1_score', val_metrics['f1_score'], epoch)

                # Update best model
                if val_metrics['f1_score'] > self.best_f1:
                    self.best_f1 = val_metrics['f1_score']
                    is_best = True
                else:
                    is_best = False

                # Save checkpoint
                if epoch % self.args.save_interval == 0 or is_best:
                    self.save_checkpoint(is_best)

            # Update scheduler
            if epoch >= self.args.warmup_epochs:
                self.scheduler.step()

            # Log learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.writer.add_scalar('train/learning_rate', current_lr, epoch)

        self.logger.info(f"Training completed. Best F1: {self.best_f1:.4f}")
        self.writer.close()

def main():
    """Main training function"""
    args = parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Update config
    config = Config()
    config.DATASET_CONFIGS = {
        args.dataset: config.get_dataset_config(args.dataset)
    }
    config.ENCODER_NAME = args.encoder_name
    config.ENCODER_FROZEN = args.encoder_frozen
    config.DECODER_LAYERS = args.decoder_layers
    config.DECODER_DIM = args.decoder_dim
    config.NBINS = args.nbins
    config.BATCH_SIZE = args.batch_size
    config.LEARNING_RATE = args.lr
    config.WEIGHT_DECAY = args.weight_decay
    config.NUM_EPOCHS = args.epochs
    config.WARMUP_EPOCHS = args.warmup_epochs
    config.MIXED_PROMPT_PROB = args.mixed_prompt_prob
    config.CE_WEIGHT = args.ce_weight
    config.LANE_IOU_WEIGHT = args.lane_iou_weight
    config.ROW_CONSISTENCY_WEIGHT = args.row_consistency_weight

    # Create trainer and start training
    trainer = LaneLMPPTrainer(config, args)
    trainer.train()

if __name__ == '__main__':
    main()