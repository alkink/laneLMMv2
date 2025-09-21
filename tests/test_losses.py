"""
Tests for LaneLM++ loss functions
"""

import pytest
import torch
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.heads.losses import (
    LaneIoULoss,
    RowConsistencyLoss,
    PromptConsistencyLoss,
    TokenCrossEntropyLoss,
    LaneLM_losses
)

class TestLaneIoULoss:
    """Test cases for LaneIoULoss"""

    def setup_method(self):
        """Setup test fixtures"""
        self.loss_fn = LaneIoULoss(loss_weight=0.5)

    def test_lane_iou_identical_lanes(self):
        """Test IoU computation for identical lanes"""
        lane1 = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        lane2 = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])

        loss = self.loss_fn([lane1], [lane2])
        assert loss.item() == 0.0  # Perfect match should have 0 loss

    def test_lane_iou_different_lanes(self):
        """Test IoU computation for different lanes"""
        lane1 = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        lane2 = torch.tensor([[10.0, 10.0], [11.0, 11.0], [12.0, 12.0]])

        loss = self.loss_fn([lane1], [lane2])
        assert loss.item() > 0.0  # Different lanes should have positive loss

    def test_lane_iou_empty_lanes(self):
        """Test IoU computation with empty lanes"""
        lane1 = torch.tensor([]).reshape(0, 2)
        lane2 = torch.tensor([[0.0, 0.0], [1.0, 1.0]])

        loss = self.loss_fn([lane1], [lane2])
        assert loss.item() == 0.0  # Empty lane should return 0 loss

    def test_lane_iou_batch_processing(self):
        """Test batch processing"""
        lanes1 = [
            torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
            torch.tensor([[2.0, 2.0], [3.0, 3.0]])
        ]
        lanes2 = [
            torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
            torch.tensor([[2.0, 2.0], [3.0, 3.0]])
        ]

        loss = self.loss_fn(lanes1, lanes2)
        assert loss.item() == 0.0  # All lanes should match perfectly

class TestRowConsistencyLoss:
    """Test cases for RowConsistencyLoss"""

    def setup_method(self):
        """Setup test fixtures"""
        self.loss_fn = RowConsistencyLoss(loss_weight=0.3)

    def test_consistent_lane(self):
        """Test loss for consistent (monotonic) lane"""
        lane = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])

        loss = self.loss_fn([lane])
        assert loss.item() >= 0.0  # Should be non-negative

    def test_inconsistent_lane(self):
        """Test loss for inconsistent lane"""
        lane = torch.tensor([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]])  # y decreases

        loss = self.loss_fn([lane])
        assert loss.item() > 0.0  # Should have positive loss

    def test_smooth_lane(self):
        """Test loss for smooth lane"""
        lane = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])

        loss = self.loss_fn([lane])
        # Should have low loss for smooth lane

    def test_rapid_changes_lane(self):
        """Test loss for lane with rapid changes"""
        lane = torch.tensor([[0.0, 0.0], [10.0, 1.0], [0.0, 2.0]])  # Rapid x changes

        loss = self.loss_fn([lane])
        assert loss.item() > 0.0  # Should have positive loss

    def test_short_lane(self):
        """Test loss for short lane"""
        lane = torch.tensor([[0.0, 0.0], [1.0, 1.0]])

        loss = self.loss_fn([lane])
        assert loss.item() >= 0.0

class TestPromptConsistencyLoss:
    """Test cases for PromptConsistencyLoss"""

    def setup_method(self):
        """Setup test fixtures"""
        self.loss_fn = PromptConsistencyLoss(loss_weight=0.2)

    def test_consistent_prompts(self):
        """Test loss for consistent prompts"""
        lane = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        prompts = [(0.0, 0.0), (2.0, 2.0)]  # Start and end points

        loss = self.loss_fn([lane], [prompts])
        assert loss.item() >= 0.0  # Should be non-negative

    def test_inconsistent_prompts(self):
        """Test loss for inconsistent prompts"""
        lane = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        prompts = [(10.0, 10.0), (20.0, 20.0)]  # Far from lane

        loss = self.loss_fn([lane], [prompts])
        assert loss.item() > 0.0  # Should have positive loss

    def test_empty_prompts(self):
        """Test loss with empty prompts"""
        lane = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        prompts = []

        loss = self.loss_fn([lane], [prompts])
        assert loss.item() == 0.0  # Empty prompts should return 0 loss

class TestTokenCrossEntropyLoss:
    """Test cases for TokenCrossEntropyLoss"""

    def setup_method(self):
        """Setup test fixtures"""
        self.loss_fn = TokenCrossEntropyLoss(ignore_index=-100)
        self.vocab_size = 100
        self.batch_size = 2
        self.seq_len = 10

    def test_standard_cross_entropy(self):
        """Test standard cross entropy computation"""
        logits = torch.randn(self.batch_size, self.seq_len, self.vocab_size)
        targets = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))

        loss = self.loss_fn(logits, targets)
        assert loss.item() > 0.0  # Random logits should have positive loss

    def test_perfect_prediction(self):
        """Test loss for perfect predictions"""
        logits = torch.zeros(self.batch_size, self.seq_len, self.vocab_size)
        targets = torch.zeros(self.batch_size, self.seq_len, dtype=torch.long)

        # Set target positions to high values
        for i in range(self.batch_size):
            for j in range(self.seq_len):
                logits[i, j, targets[i, j]] = 100.0

        loss = self.loss_fn(logits, targets)
        assert loss.item() < 0.1  # Should be very small

    def test_masked_positions(self):
        """Test loss with masked positions"""
        logits = torch.randn(self.batch_size, self.seq_len, self.vocab_size)
        targets = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
        mask = torch.ones(self.batch_size, self.seq_len)
        mask[:, :5] = 0  # Mask first 5 positions

        loss = self.loss_fn(logits, targets, mask)
        assert loss.item() >= 0.0

class TestLaneLM_losses:
    """Test cases for combined LaneLM_losses"""

    def setup_method(self):
        """Setup test fixtures"""
        self.loss_fn = LaneLM_losses(
            ce_weight=1.0,
            lane_iou_weight=0.5,
            row_consistency_weight=0.3,
            prompt_consistency_weight=0.2,
            pad_token=100
        )

    def test_combined_loss_computation(self):
        """Test combined loss computation"""
        # Create sample data
        batch_size = 2
        seq_len = 10
        vocab_size = 104

        logits = torch.randn(batch_size, seq_len, vocab_size)
        target_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        target_mask = torch.ones(batch_size, seq_len)

        pred_lanes = [
            torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
            torch.tensor([[2.0, 2.0], [3.0, 3.0]])
        ]

        gt_lanes = [
            torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
            torch.tensor([[2.0, 2.0], [3.0, 3.0]])
        ]

        prompt_coords = [
            [(0.0, 0.0), (1.0, 1.0)],
            [(2.0, 2.0), (3.0, 3.0)]
        ]

        losses = self.loss_fn(
            logits=logits,
            target_ids=target_ids,
            target_mask=target_mask,
            pred_lanes=pred_lanes,
            gt_lanes=gt_lanes,
            prompt_coords=prompt_coords
        )

        # Check that all loss components are present
        expected_keys = ['ce_loss', 'lane_iou_loss', 'row_consistency_loss',
                        'prompt_consistency_loss', 'total_loss']

        for key in expected_keys:
            assert key in losses
            assert losses[key].item() >= 0.0

        # Check that total loss is sum of components
        expected_total = sum(losses[key] for key in expected_keys if key != 'total_loss')
        assert torch.abs(losses['total_loss'] - expected_total) < 1e-6

    def test_loss_without_prompts(self):
        """Test loss computation without prompts"""
        batch_size = 2
        seq_len = 10
        vocab_size = 104

        logits = torch.randn(batch_size, seq_len, vocab_size)
        target_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        target_mask = torch.ones(batch_size, seq_len)

        pred_lanes = [
            torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
            torch.tensor([[2.0, 2.0], [3.0, 3.0]])
        ]

        gt_lanes = [
            torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
            torch.tensor([[2.0, 2.0], [3.0, 3.0]])
        ]

        losses = self.loss_fn(
            logits=logits,
            target_ids=target_ids,
            target_mask=target_mask,
            pred_lanes=pred_lanes,
            gt_lanes=gt_lanes,
            prompt_coords=None
        )

        assert 'prompt_consistency_loss' in losses
        assert losses['prompt_consistency_loss'].item() == 0.0

    def test_empty_lanes(self):
        """Test loss with empty lanes"""
        batch_size = 2
        seq_len = 10
        vocab_size = 104

        logits = torch.randn(batch_size, seq_len, vocab_size)
        target_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        target_mask = torch.ones(batch_size, seq_len)

        pred_lanes = [
            torch.tensor([]).reshape(0, 2),
            torch.tensor([]).reshape(0, 2)
        ]

        gt_lanes = [
            torch.tensor([]).reshape(0, 2),
            torch.tensor([]).reshape(0, 2)
        ]

        losses = self.loss_fn(
            logits=logits,
            target_ids=target_ids,
            target_mask=target_mask,
            pred_lanes=pred_lanes,
            gt_lanes=gt_lanes,
            prompt_coords=None
        )

        # Should handle empty lanes gracefully
        for key, value in losses.items():
            assert torch.isfinite(value)

    @pytest.mark.parametrize("ce_weight,lane_iou_weight,row_consistency_weight", [
        (1.0, 0.5, 0.3),
        (2.0, 0.1, 0.1),
        (0.5, 1.0, 0.5)
    ])
    def test_different_loss_weights(self, ce_weight, lane_iou_weight, row_consistency_weight):
        """Test different loss weight configurations"""
        loss_fn = LaneLM_losses(
            ce_weight=ce_weight,
            lane_iou_weight=lane_iou_weight,
            row_consistency_weight=row_consistency_weight,
            prompt_consistency_weight=0.1,
            pad_token=100
        )

        # Create sample data
        batch_size = 1
        seq_len = 5
        vocab_size = 104

        logits = torch.randn(batch_size, seq_len, vocab_size)
        target_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        target_mask = torch.ones(batch_size, seq_len)

        pred_lanes = [torch.tensor([[0.0, 0.0], [1.0, 1.0]])]
        gt_lanes = [torch.tensor([[0.0, 0.0], [1.0, 1.0]])]

        losses = loss_fn(
            logits=logits,
            target_ids=target_ids,
            target_mask=target_mask,
            pred_lanes=pred_lanes,
            gt_lanes=gt_lanes,
            prompt_coords=None
        )

        assert 'total_loss' in losses
        assert torch.isfinite(losses['total_loss'])

if __name__ == '__main__':
    pytest.main([__file__])