"""
CULane Dataset Implementation

Provides dataset loader for CULane dataset with support for lane coordinate extraction
and data augmentation. Compatible with LaneLM++ requirements.
"""

import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from typing import List, Tuple, Optional, Dict, Union
import json
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

class CULaneDataset(Dataset):
    """CULane dataset loader for LaneLM++"""

    def __init__(self,
                 root: str,
                 split: str = 'train',
                 config = None,
                 transform: Optional[A.Compose] = None,
                 max_lanes: int = 4,
                 img_height: int = 590,
                 img_width: int = 1640,
                 max_samples: Optional[int] = None):
        """
        Args:
            root: Dataset root directory
            split: Dataset split ('train', 'val', 'test')
            config: Configuration object
            transform: Data augmentation transforms
            max_lanes: Maximum number of lanes per image
            img_height: Target image height
            img_width: Target image width
        """
        self.root = root
        self.split = split
        self.config = config
        self.max_lanes = max_lanes
        self.img_height = img_height
        self.img_width = img_width
        self.max_samples = max_samples

        # Dataset file lists
        self.list_dir = os.path.join(root, 'list')
        self.image_dir = root
        self.label_dir = os.path.join(root, 'laneseg_label_w16')

        # Load image paths and labels
        self.samples = self._load_samples()

        # Setup transforms
        self.transform = transform or self._default_transform()

        # Statistics
        print(f"Loaded {len(self.samples)} {split} samples from CULane")

    def _load_samples(self) -> List[Dict]:
        """Load sample information from list files"""
        samples = []

        if self.split == 'train':
            list_file = os.path.join(self.list_dir, 'train_gt.txt')
        elif self.split == 'val':
            list_file = os.path.join(self.list_dir, 'val_gt.txt')
        elif self.split == 'test':
            list_file = os.path.join(self.list_dir, 'test.txt')
        else:
            raise ValueError(f"Unsupported split: {self.split}")

        if not os.path.exists(list_file):
            print(f"Warning: {list_file} not found, trying alternatives...")
            # Try alternative file names
            alternatives = {
                'train': ['train_gt.txt', 'train.txt'],
                'val': ['val_gt.txt', 'val.txt'],
                'test': ['test.txt', 'test_gt.txt']
            }

            for alt_file in alternatives.get(self.split, []):
                alt_path = os.path.join(self.list_dir, alt_file)
                if os.path.exists(alt_path):
                    list_file = alt_path
                    break
            else:
                raise FileNotFoundError(f"Could not find list file for split {self.split}")

        with open(list_file, 'r') as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if self.split == 'test':
                # Test format: image_path
                image_path = line
                label_path = None
                num_lanes = 0
            else:
                # Train/val format: image_path label_path num_lanes...
                parts = line.split()
                if len(parts) < 3:
                    continue

                image_path = parts[0]
                label_path = parts[1]
                num_lanes = int(parts[2])

            # Construct full paths
            full_image_path = os.path.join(self.root, image_path.lstrip('/'))
            full_label_path = os.path.join(self.root, label_path.lstrip('/')) if label_path else None

            if os.path.exists(full_image_path):
                samples.append({
                    'image_path': full_image_path,
                    'label_path': full_label_path,
                    'num_lanes': num_lanes if self.split != 'test' else 0,
                    'relative_path': image_path
                })

        # Apply max_samples limit if specified
        if self.max_samples is not None and len(samples) > self.max_samples:
            samples = samples[:self.max_samples]
            print(f"Limited to {self.max_samples} samples for testing")

        return samples

    def _default_transform(self) -> A.Compose:
        """Default data augmentation transforms"""
        if self.split == 'train':
            return A.Compose([
                A.Resize(self.img_height, self.img_width),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
                A.RandomGamma(gamma_limit=(80, 120), p=0.2),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.3),
                A.OneOf([
                    A.GaussianBlur(blur_limit=3, p=0.5),
                    A.MotionBlur(blur_limit=3, p=0.5),
                ], p=0.2),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.Resize(self.img_height, self.img_width),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])

    def _extract_lane_coordinates(self, label_path: str) -> List[List[Tuple[float, float]]]:
        """Extract lane coordinates from label image"""
        if label_path is None or not os.path.exists(label_path):
            return []

        # Load label image (grayscale)
        label_img = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if label_img is None:
            return []

        # Find unique lane IDs (ignore background 0)
        unique_values = np.unique(label_img)
        lane_ids = [v for v in unique_values if v > 0 and v <= self.max_lanes]

        lanes = []
        for lane_id in sorted(lane_ids):
            # Find pixels belonging to this lane
            lane_mask = (label_img == lane_id)
            if not np.any(lane_mask):
                continue

            # Get coordinates of lane pixels
            y_coords, x_coords = np.where(lane_mask)

            # Sort by y-coordinate (top to bottom)
            sorted_indices = np.argsort(y_coords)
            x_coords = x_coords[sorted_indices]
            y_coords = y_coords[sorted_indices]

            # Group by rows and average x coordinates
            lane_points = []
            current_row = y_coords[0]
            row_x_coords = [x_coords[0]]

            for i in range(1, len(y_coords)):
                if y_coords[i] == current_row:
                    row_x_coords.append(x_coords[i])
                else:
                    # Average x coordinates for this row
                    avg_x = np.mean(row_x_coords)
                    lane_points.append((avg_x, current_row))
                    current_row = y_coords[i]
                    row_x_coords = [x_coords[i]]

            # Add last row
            if row_x_coords:
                avg_x = np.mean(row_x_coords)
                lane_points.append((avg_x, current_row))

            if len(lane_points) >= 2:  # Only keep lanes with at least 2 points
                lanes.append(lane_points)

        return lanes

    def _normalize_lane_coordinates(self, lanes: List[List[Tuple[float, float]]]) -> List[List[Tuple[float, float]]]:
        """Normalize lane coordinates to image dimensions"""
        normalized_lanes = []

        for lane in lanes:
            normalized_lane = []
            for x, y in lane:
                # Normalize to [0, 1]
                norm_x = x / self.img_width
                norm_y = y / self.img_height
                normalized_lane.append((norm_x, norm_y))
            normalized_lanes.append(normalized_lane)

        return normalized_lanes

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, List, str]]:
        """Get a sample from the dataset"""
        sample = self.samples[idx]

        # Load image
        image = cv2.imread(sample['image_path'])
        if image is None:
            raise FileNotFoundError(f"Could not load image: {sample['image_path']}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_size = image.shape[:2]

        # Extract lane coordinates
        lanes = []
        if sample['label_path']:
            lanes = self._extract_lane_coordinates(sample['label_path'])
            lanes = self._normalize_lane_coordinates(lanes)

        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']

        # Prepare sample dictionary
        item = {
            'image': image,
            'lanes': lanes,
            'num_lanes': len(lanes),
            'image_path': sample['image_path'],
            'original_size': original_size,
            'relative_path': sample['relative_path']
        }

        return item

    def get_statistics(self) -> Dict[str, float]:
        """Get dataset statistics"""
        total_lanes = 0
        total_points = 0
        max_lanes_per_image = 0
        min_lanes_per_image = float('inf')

        for sample in self.samples:
            if sample['label_path'] and os.path.exists(sample['label_path']):
                lanes = self._extract_lane_coordinates(sample['label_path'])
                num_lanes = len(lanes)

                total_lanes += num_lanes
                max_lanes_per_image = max(max_lanes_per_image, num_lanes)
                min_lanes_per_image = min(min_lanes_per_image, num_lanes)

                for lane in lanes:
                    total_points += len(lane)

        return {
            'total_images': len(self.samples),
            'total_lanes': total_lanes,
            'avg_lanes_per_image': total_lanes / len(self.samples) if self.samples else 0,
            'avg_points_per_lane': total_points / total_lanes if total_lanes > 0 else 0,
            'max_lanes_per_image': max_lanes_per_image,
            'min_lanes_per_image': min_lanes_per_image if min_lanes_per_image != float('inf') else 0
        }