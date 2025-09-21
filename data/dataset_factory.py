"""
Dataset Factory

Factory function for creating datasets with different configurations.
"""

from typing import Optional, Any
from .culane_dataset import CULaneDataset
from configs.config import Config

def create_dataset(dataset_name: str,
                  root: str,
                  split: str = 'train',
                  config: Optional[Config] = None,
                  **kwargs) -> Any:
    """
    Create a dataset instance

    Args:
        dataset_name: Name of the dataset ('CULane', 'TuSimple', 'LLAMAS')
        root: Dataset root directory
        split: Dataset split ('train', 'val', 'test')
        config: Configuration object
        **kwargs: Additional dataset-specific arguments

    Returns:
        Dataset instance
    """
    if config is None:
        config = Config()

    if dataset_name.lower() == 'culane':
        # Get dataset-specific config
        dataset_config = config.get_dataset_config('CULane')

        # Create CULane dataset
        return CULaneDataset(
            root=root,
            split=split,
            config=config,
            max_lanes=config.MAX_LANES,
            img_height=dataset_config['img_height'],
            img_width=dataset_config['img_width'],
            **kwargs
        )

    elif dataset_name.lower() == 'tusimple':
        # Placeholder for TuSimple dataset
        raise NotImplementedError("TuSimple dataset not implemented yet")

    elif dataset_name.lower() == 'llamas':
        # Placeholder for LLAMAS dataset
        raise NotImplementedError("LLAMAS dataset not implemented yet")

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

def get_dataset_info(dataset_name: str) -> dict:
    """
    Get information about a dataset

    Args:
        dataset_name: Name of the dataset

    Returns:
        Dictionary with dataset information
    """
    datasets = {
        'CULane': {
            'name': 'CULane',
            'description': 'Large-scale challenging benchmark for lane detection',
            'splits': ['train', 'val', 'test'],
            'test_categories': ['normal', 'crowd', 'hlight', 'shadow', 'noline', 'arrow', 'curve', 'cross', 'night'],
            'image_size': (1640, 590),
            'num_training_images': 88880,
            'num_test_images': 9675,
            'num_lanes': 'up to 4',
            'format': 'segmentation masks'
        },
        'TuSimple': {
            'name': 'TuSimple',
            'description': 'Lane detection benchmark for highway scenes',
            'splits': ['train', 'val', 'test'],
            'image_size': (1280, 720),
            'num_training_images': 3626,
            'num_test_images': 2782,
            'num_lanes': 'up to 5',
            'format': 'coordinate lists'
        },
        'LLAMAS': {
            'name': 'LLAMAS',
            'description': 'Lane marking annotations in semantic maps',
            'splits': ['train', 'val', 'test'],
            'image_size': (1920, 1080),
            'num_training_images': 100000,
            'num_test_images': 10000,
            'num_lanes': 'variable',
            'format': 'HD-map based'
        }
    }

    return datasets.get(dataset_name.lower(), {})