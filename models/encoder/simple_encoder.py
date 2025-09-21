"""
Simple Visual Encoder for Testing

A simplified CNN backbone for testing LaneLM++ without the complex DLA architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class SimpleVisualEncoder(nn.Module):
    """Simple CNN backbone for testing LaneLM++"""

    def __init__(self, output_dim=256, pretrained=False, frozen=True):
        super().__init__()

        # Simple CNN backbone
        self.backbone = nn.Sequential(
            # Initial conv
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),

            # Layer 1
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Layer 2
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # Layer 3
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            # Layer 4
            nn.Conv2d(512, output_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
        )

        # Global average pooling to get fixed-size features
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Projection to output dimension
        self.projection = nn.Linear(output_dim, output_dim)

        # Freeze if requested
        if frozen:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, x):
        # Extract features
        features = self.backbone(x)

        # Global pooling
        pooled = self.global_pool(features)
        pooled = pooled.view(pooled.size(0), -1)

        # Project to output dimension
        output = self.projection(pooled)

        # Return as list for compatibility with the original interface
        return [output]