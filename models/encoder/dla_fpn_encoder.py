"""
DLA34 + FPN Visual Encoder

Implements DLA34 backbone with Feature Pyramid Network and attention mechanisms.
Incorporates CLRerNet's attention-enhanced FPN for better feature aggregation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional

class BasicBlock(nn.Module):
    """Basic residual block for DLA"""
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride,
                              padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1,
                              padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = nn.Sequential()
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        residual = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += residual
        out = self.relu(out)

        return out

class Root(nn.Module):
    """Root module for DLA tree structure"""
    def __init__(self, in_channels, out_channels, kernel_size, residual):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, 1,
            stride=1, bias=False, padding=(kernel_size - 1) // 2
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.residual = residual

    def forward(self, *x):
        children = x
        x = self.conv(torch.cat(x, 1))
        x = self.bn(x)
        if self.residual:
            x += children[0]
        x = self.relu(x)
        return x

class Tree(nn.Module):
    """Tree structure for DLA"""
    def __init__(self, levels, block, in_channels, out_channels, stride=1,
                 level_root=False, root_dim=0, root_kernel_size=1):
        super().__init__()
        if root_dim == 0:
            root_dim = 2 * out_channels
        if level_root:
            root_dim += in_channels
        self.downsample = nn.MaxPool2d(stride, stride=stride) if stride > 1 else None
        self.project = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.level_root = level_root
        self.root_dim = root_dim
        self.levels = levels
        self.root = Root(root_dim, out_channels, root_kernel_size,
                         self.levels == 1 and not self.level_root)

        # Only create subtrees if levels > 1 to avoid infinite recursion
        if levels > 1:
            self.tree1 = Tree(levels - 1, block, out_channels, out_channels,
                             root_dim=0, root_kernel_size=root_kernel_size)
            self.tree2 = Tree(levels - 1, block, out_channels, out_channels,
                             root_dim=root_dim + out_channels, root_kernel_size=root_kernel_size)
        else:
            self.tree1 = None
            self.tree2 = None

    def forward(self, x, y=None, children=None):
        if children is None:
            children = []
        x = self.project(x)
        x = self.bn1(x)
        x = self.relu(x)
        if self.downsample is not None and y is not None:
            y = self.downsample(y)
        if self.level_root and y is not None:
            children.append(y)

        # Handle leaf nodes (no subtrees)
        if self.tree1 is None or self.tree2 is None:
            x1 = x
            x2 = x
        else:
            x1 = self.tree1(x, y)
            if self.level_root:
                x2 = self.tree2(x, children=children)
            else:
                x2 = self.tree2(x)

        x = self.root(x1, x2, *children)
        x = self.bn2(x)
        x = self.relu(x)
        return x

class DLA(nn.Module):
    """Deep Layer Aggregation backbone"""
    def __init__(self, levels, channels, block=BasicBlock, residual_root=False):
        super().__init__()
        self.channels = channels
        self.base_layer = nn.Sequential(
            nn.Conv2d(3, channels[0], kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True)
        )
        self.level0 = self._make_conv_level(channels[0], channels[0], levels[0])
        self.level1 = self._make_conv_level(channels[0], channels[1], levels[1], stride=2)
        self.level2 = Tree(levels[2], block, channels[1], channels[2], stride=2,
                          level_root=False)
        self.level3 = Tree(levels[3], block, channels[2], channels[3], stride=2,
                          level_root=True)
        self.level4 = Tree(levels[4], block, channels[3], channels[4], stride=2,
                          level_root=True)
        self.level5 = Tree(levels[5], block, channels[4], channels[5], stride=2,
                          level_root=True)

    def _make_conv_level(self, inplanes, planes, convs, stride=1, dilation=1):
        modules = []
        for i in range(convs):
            modules.extend([
                nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride if i == 0 else 1,
                         padding=dilation, dilation=dilation, bias=False),
                nn.BatchNorm2d(planes),
                nn.ReLU(inplace=True)
            ])
            inplanes = planes
        return nn.Sequential(*modules)

    def forward(self, x):
        y = []
        x = self.base_layer(x)
        for i in range(6):
            x = getattr(self, f'level{i}')(x)
            y.append(x)
        return y

class AttentionLayer(nn.Module):
    """Attention layer for FPN enhancement (from CLRerNet)"""
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class FPN(nn.Module):
    """Feature Pyramid Network with attention enhancement"""
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.in_channels_list = in_channels_list
        self.out_channels = out_channels

        # Lateral connections
        self.lateral_convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.lateral_convs.append(
                nn.Conv2d(in_channels, out_channels, 1, bias=False)
            )

        # Top-down connections
        self.fpn_convs = nn.ModuleList()
        for _ in in_channels_list:
            self.fpn_convs.append(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
            )

        # Attention layers
        self.attention_layers = nn.ModuleList()
        for _ in in_channels_list:
            self.attention_layers.append(AttentionLayer(out_channels))

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: list of feature maps from different levels
        laterals = []
        for i, lateral_conv in enumerate(self.lateral_convs):
            laterals.append(lateral_conv(x[i]))

        # Top-down path
        for i in range(len(laterals) - 2, -1, -1):
            upsampled = F.interpolate(laterals[i + 1], size=laterals[i].shape[2:],
                                   mode='nearest')
            laterals[i] = laterals[i] + upsampled

        # Apply FPN convs and attention
        outs = []
        for i, fpn_conv in enumerate(self.fpn_convs):
            out = fpn_conv(laterals[i])
            out = self.attention_layers[i](out)
            outs.append(out)

        return outs

class DLAFPNEncoder(nn.Module):
    """DLA34 + FPN encoder with attention enhancement"""
    def __init__(self, output_dim=256, pretrained=True, frozen=True):
        super().__init__()
        self.output_dim = output_dim
        self.frozen = frozen

        # DLA34 backbone
        self.backbone = DLA(
            levels=[1, 1, 1, 2, 2, 1],
            channels=[16, 32, 64, 128, 256, 512],
            block=BasicBlock,
            residual_root=True
        )

        # FPN with attention
        self.fpn = FPN(
            in_channels_list=[64, 128, 256, 512],  # levels 2-5
            out_channels=output_dim
        )

        # Output projection
        self.output_proj = nn.Conv2d(output_dim, output_dim, 1, bias=False)

        # Freeze backbone if specified
        if frozen:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        """Override train method to handle frozen backbone"""
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x):
        """
        Args:
            x: Input images (B, 3, H, W)

        Returns:
            features: List of feature maps at different scales [(B, C, H_i, W_i)]
        """
        # Extract multi-scale features
        backbone_features = self.backbone(x)

        # Use levels 2-5 for FPN
        fpn_features = self.fpn(backbone_features[2:])

        # Apply output projection
        output_features = []
        for feat in fpn_features:
            output_features.append(self.output_proj(feat))

        return output_features

    def get_feature_channels(self):
        """Get number of channels for each feature level"""
        return [self.output_dim] * 4  # 4 levels from FPN

    def get_feature_scales(self):
        """Get scale factors for each feature level"""
        return [8, 16, 32, 64]  # Stride relative to input