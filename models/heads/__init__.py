"""
Heads and Losses Module

Implements various loss functions for LaneLM++ including:
- Cross-entropy loss for token prediction
- LaneIoU regularizer for topology awareness
- Row-consistency loss for smooth lane prediction
"""

from .losses import LaneLM_losses

__all__ = ["LaneLM_losses"]