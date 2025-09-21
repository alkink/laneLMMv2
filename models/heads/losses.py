"""
LaneLM++ Loss Functions

Implements comprehensive loss functions for lane detection:
1. Cross-entropy loss for token prediction
2. LaneIoU regularizer for topology awareness
3. Row-consistency loss for smooth predictions
4. Prompt consistency loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict
import numpy as np

class LaneIoULoss(nn.Module):
    """
    LaneIoU-based regularizer loss inspired by CLRerNet
    Encourages topologically consistent lane predictions
    """
    def __init__(self, loss_weight: float = 0.5, reduction: str = 'mean'):
        super().__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred_lanes: List[torch.Tensor], gt_lanes: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute LaneIoU loss between predicted and ground truth lanes

        Args:
            pred_lanes: List of predicted lane tensors [(N, 2), ...]
            gt_lanes: List of ground truth lane tensors [(M, 2), ...]

        Returns:
            LaneIoU loss
        """
        if len(pred_lanes) == 0 or len(gt_lanes) == 0:
            # Safe device detection
            device = torch.device('cpu')
            if pred_lanes and hasattr(pred_lanes[0], 'device'):
                device = pred_lanes[0].device
            elif gt_lanes and hasattr(gt_lanes[0], 'device'):
                device = gt_lanes[0].device
            return torch.tensor(0.0, device='cpu').to(device)

        total_loss = 0.0
        num_pairs = 0

        for pred_lane, gt_lane in zip(pred_lanes, gt_lanes):
            if pred_lane.shape[0] == 0 or gt_lane.shape[0] == 0:
                continue

            # Compute LaneIoU
            lane_iou = self._compute_lane_iou(pred_lane, gt_lane)
            loss = 1.0 - lane_iou
            total_loss += loss
            num_pairs += 1

        if num_pairs == 0:
            # Safe device detection
            device = torch.device('cpu')
            if pred_lanes and hasattr(pred_lanes[0], 'device'):
                device = pred_lanes[0].device
            elif gt_lanes and hasattr(gt_lanes[0], 'device'):
                device = gt_lanes[0].device
            return torch.tensor(0.0, device='cpu').to(device)

        if self.reduction == 'mean':
            return total_loss / num_pairs * self.loss_weight
        else:
            return total_loss * self.loss_weight

    def _compute_lane_iou(self, pred_lane: torch.Tensor, gt_lane: torch.Tensor) -> float:
        """
        Compute LaneIoU between two lanes

        Args:
            pred_lane: Predicted lane coordinates (N, 2)
            gt_lane: Ground truth lane coordinates (M, 2)

        Returns:
            LaneIoU score
        """
        # Simplified LaneIoU for now - just compute average distance
        if pred_lane.shape[0] == 0 or gt_lane.shape[0] == 0:
            return 0.0

        # Sample points along both lanes
        pred_sampled = self._sample_lane_points(pred_lane, num_points=20)
        gt_sampled = self._sample_lane_points(gt_lane, num_points=20)

        # Compute distance matrix
        dist_matrix = torch.cdist(pred_sampled, gt_sampled)  # (20, 20)

        # Find nearest neighbors
        pred_to_gt = torch.min(dist_matrix, dim=1)[0]  # (20,)
        gt_to_pred = torch.min(dist_matrix, dim=0)[0]  # (20,)

        # Simple threshold based on image size
        threshold = 0.05  # 5% of image size

        # Compute IoU-like metric
        pred_correct = (pred_to_gt < threshold).float().sum()
        gt_correct = (gt_to_pred < threshold).float().sum()

        union = len(pred_sampled) + len(gt_sampled)
        intersection = pred_correct + gt_correct

        lane_iou = intersection / union if union > 0 else 0.0

        return lane_iou.item()

    def _sample_lane_points(self, lane: torch.Tensor, num_points: int = 20) -> torch.Tensor:
        """
        Sample points uniformly along a lane

        Args:
            lane: Lane coordinates (N, 2)
            num_points: Number of points to sample

        Returns:
            Sampled points (num_points, 2)
        """
        if lane.shape[0] < 2:
            # If lane has too few points, duplicate to reach required number
            if lane.shape[0] == 0:
                return torch.zeros(num_points, 2, device=lane.device)
            return lane.repeat(num_points, 1)[:num_points]

        # Compute cumulative distances
        distances = torch.zeros(lane.shape[0])
        for i in range(1, lane.shape[0]):
            distances[i] = distances[i-1] + torch.norm(lane[i] - lane[i-1])

        # Sample uniformly
        total_length = distances[-1]
        if total_length == 0:
            # Handle degenerate case - duplicate the first point
            return lane[0].repeat(num_points, 1)

        sample_distances = torch.linspace(0, total_length, num_points)
        sampled_points = []

        for d in sample_distances:
            # Find the segment containing this distance
            idx = torch.searchsorted(distances, d)
            if idx == 0:
                sampled_points.append(lane[0])
            elif idx >= len(distances):
                sampled_points.append(lane[-1])
            else:
                # Linear interpolation
                t = (d - distances[idx-1]) / (distances[idx] - distances[idx-1])
                point = lane[idx-1] + t * (lane[idx] - lane[idx-1])
                sampled_points.append(point)

        return torch.stack(sampled_points)

class RowConsistencyLoss(nn.Module):
    """
    Row-consistency loss for smooth lane prediction
    Encourages consistent row ordering and smooth transitions
    """
    def __init__(self, loss_weight: float = 0.3, smoothness_weight: float = 0.5):
        super().__init__()
        self.loss_weight = loss_weight
        self.smoothness_weight = smoothness_weight

    def forward(self, pred_lanes: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute row-consistency loss

        Args:
            pred_lanes: List of predicted lane tensors [(N, 2), ...]

        Returns:
            Row-consistency loss
        """
        if len(pred_lanes) == 0:
            # Safe device detection
            device = torch.device('cpu')
            if pred_lanes and hasattr(pred_lanes[0], 'device'):
                device = pred_lanes[0].device
            return torch.tensor(0.0, device='cpu').to(device)

        total_loss = 0.0
        num_lanes = 0

        for lane in pred_lanes:
            # Convert list to tensor if needed
            if isinstance(lane, list):
                if len(lane) == 0:
                    continue
                # Safe device detection
                device = torch.device('cpu')
                if pred_lanes and hasattr(pred_lanes[0], 'device'):
                    device = pred_lanes[0].device
                lane = torch.tensor(lane, dtype=torch.float32, device=device)

            if lane.shape[0] < 3:
                continue

            # Extract y coordinates (row indices)
            y_coords = lane[:, 1]

            # 1. Row ordering loss (ensure y is monotonically increasing)
            row_diffs = y_coords[1:] - y_coords[:-1]
            row_violations = F.relu(-row_diffs.float())  # Penalize negative differences
            row_loss = row_violations.mean()

            # 2. Smoothness loss (penalize rapid changes in x coordinates)
            x_coords = lane[:, 0]
            x_diffs = x_coords[1:] - x_coords[:-1]
            x_second_diffs = x_diffs[1:] - x_diffs[:-1]
            smoothness_loss = torch.abs(x_second_diffs.float()).mean()

            # Combine losses
            lane_loss = row_loss + self.smoothness_weight * smoothness_loss
            total_loss += lane_loss
            num_lanes += 1

        if num_lanes == 0:
            # Safe device detection
            device = torch.device('cpu')
            if pred_lanes and hasattr(pred_lanes[0], 'device'):
                device = pred_lanes[0].device
            return torch.tensor(0.0, device='cpu').to(device)

        return total_loss / num_lanes * self.loss_weight

class PromptConsistencyLoss(nn.Module):
    """
    Prompt consistency loss to ensure predictions are consistent with given prompts
    """
    def __init__(self, loss_weight: float = 0.2):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred_lanes: List[torch.Tensor], prompt_coords: List[List[Tuple[float, float]]]) -> torch.Tensor:
        """
        Compute prompt consistency loss

        Args:
            pred_lanes: List of predicted lane tensors
            prompt_coords: List of prompt coordinates for each lane

        Returns:
            Prompt consistency loss
        """
        if len(pred_lanes) == 0 or len(prompt_coords) == 0:
            # Safe device detection
            device = torch.device('cpu')
            if pred_lanes and hasattr(pred_lanes[0], 'device'):
                device = pred_lanes[0].device
            return torch.tensor(0.0, device='cpu').to(device)

        total_loss = 0.0
        num_prompts = 0

        for pred_lane, prompts in zip(pred_lanes, prompt_coords):
            if len(prompts) == 0 or pred_lane.shape[0] == 0:
                continue

            # Find closest points on predicted lane for each prompt
            for prompt_x, prompt_y in prompts:
                prompt_tensor = torch.tensor([prompt_x, prompt_y], device=pred_lane.device)
                distances = torch.norm(pred_lane - prompt_tensor, dim=1)
                min_distance = torch.min(distances)

                # Penalize large distances
                loss = min_distance  # L1 distance to closest point
                total_loss += loss
                num_prompts += 1

        if num_prompts == 0:
            # Safe device detection
            device = torch.device('cpu')
            if pred_lanes and hasattr(pred_lanes[0], 'device'):
                device = pred_lanes[0].device
            return torch.tensor(0.0, device='cpu').to(device)

        return total_loss / num_prompts * self.loss_weight

class TokenCrossEntropyLoss(nn.Module):
    """
    Cross-entropy loss for token prediction with masking
    """
    def __init__(self, ignore_index: int = -100, reduction: str = 'mean'):
        super().__init__()
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction=reduction)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute cross-entropy loss

        Args:
            logits: Prediction logits (B, T, vocab_size)
            targets: Target tokens (B, T)
            mask: Target mask (B, T)

        Returns:
            Cross-entropy loss
        """
        batch_size, seq_len, vocab_size = logits.shape

        # Reshape for cross-entropy
        logits_flat = logits.view(-1, vocab_size)
        targets_flat = targets.view(-1)

        # Apply mask if provided
        if mask is not None:
            mask_flat = mask.view(-1)
            targets_flat = targets_flat * mask_flat.long() - (1 - mask_flat.long()) * self.ignore_index

        loss = self.ce_loss(logits_flat, targets_flat)
        return loss

class LaneLM_losses(nn.Module):
    """
    Combined loss function for LaneLM++
    Includes all loss components with configurable weights
    """
    def __init__(self,
                 ce_weight: float = 1.0,
                 lane_iou_weight: float = 0.5,
                 row_consistency_weight: float = 0.3,
                 prompt_consistency_weight: float = 0.2,
                 pad_token: int = 800):
        super().__init__()
        self.ce_weight = ce_weight
        self.lane_iou_weight = lane_iou_weight
        self.row_consistency_weight = row_consistency_weight
        self.prompt_consistency_weight = prompt_consistency_weight

        # Initialize individual losses
        self.ce_loss = TokenCrossEntropyLoss(ignore_index=-100)  # Standard ignore index
        self.lane_iou_loss = LaneIoULoss(loss_weight=lane_iou_weight)
        self.row_consistency_loss = RowConsistencyLoss(loss_weight=row_consistency_weight)
        self.prompt_consistency_loss = PromptConsistencyLoss(loss_weight=prompt_consistency_weight)

    def forward(self,
                logits: torch.Tensor,
                target_ids: torch.Tensor,
                target_mask: torch.Tensor,
                pred_lanes: List[torch.Tensor],
                gt_lanes: List[torch.Tensor],
                prompt_coords: Optional[List[List[Tuple[float, float]]]] = None) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss

        Args:
            logits: Model predictions (B, T, vocab_size)
            target_ids: Target token sequences (B, T)
            target_mask: Target mask (B, T)
            pred_lanes: Predicted lane coordinates
            gt_lanes: Ground truth lane coordinates
            prompt_coords: Prompt coordinates (optional)

        Returns:
            Dictionary with individual and total losses
        """
        losses = {}

        # 1. Cross-entropy loss
        ce_loss = self.ce_loss(logits, target_ids, target_mask)
        losses['ce_loss'] = ce_loss * self.ce_weight

        # 2. LaneIoU regularizer
        lane_iou_loss = self.lane_iou_loss(pred_lanes, gt_lanes)
        losses['lane_iou_loss'] = lane_iou_loss

        # 3. Row consistency loss
        row_consistency_loss = self.row_consistency_loss(pred_lanes)
        losses['row_consistency_loss'] = row_consistency_loss

        # 4. Prompt consistency loss (if prompts provided)
        if prompt_coords is not None:
            prompt_consistency_loss = self.prompt_consistency_loss(pred_lanes, prompt_coords)
            losses['prompt_consistency_loss'] = prompt_consistency_loss
        else:
            losses['prompt_consistency_loss'] = torch.tensor(0.0, device=logits.device)

        # Total loss
        total_loss = sum(losses.values())
        losses['total_loss'] = total_loss

        return losses