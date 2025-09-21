"""
Image transforms for LaneLM++
"""

import torch
import torchvision.transforms as transforms
from typing import Tuple

def get_transforms() -> transforms.Compose:
    """
    Get standard image transforms for LaneLM++

    Returns:
        Composed transforms
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225]    # ImageNet std
        )
    ])

def get_train_transforms() -> transforms.Compose:
    """
    Get training transforms with augmentation

    Returns:
        Composed transforms for training
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def get_val_transforms() -> transforms.Compose:
    """
    Get validation transforms (no augmentation)

    Returns:
        Composed transforms for validation
    """
    return get_transforms()