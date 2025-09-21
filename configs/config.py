"""
LaneLM++ Configuration

Based on PRD requirements:
- Visual Encoder: DLA34 + FPN (optional adapter/ViTAdapter), frozen
- Language Decoder: 3-6 blocks, cross-attention; KV-cache + level-cache
- Tokenization: nbins=800, T={40 (CULane), 56 (TuSimple/LLAMAS)}
- Losses: CE (x/y token) + LaneIoU regularizer (aux); row-consistency (aux)
- Prompting: 0/2/4-kp mixed training; cmd token (no-lane)
- HR v2: Slope/second-derivative anomaly + small MLP threshold
"""

import os
from typing import Dict, Any

class Config:
    """LaneLM++ configuration class"""

    # Model Architecture
    ENCODER_NAME = "dla34"
    ENCODER_FROZEN = True
    ENCODER_ADAPTER = False  # Optional adapter support
    DECODER_LAYERS = 6
    DECODER_DIM = 256
    DECODER_HEADS = 8
    CROSS_ATTENTION_LAYERS = [1, 3, 5]  # Cross-attention at these layers

    # Tokenization
    NBINS = 800
    MAX_LANES = 4
    MAX_LENGTH = 40  # CULane: 40, TuSimple/LLAMAS: 56

    # Dataset-specific settings
    DATASET_CONFIGS = {
        "CULane": {"max_length": 40, "img_height": 590, "img_width": 1640},
        "TuSimple": {"max_length": 56, "img_height": 720, "img_width": 1280},
        "LLAMAS": {"max_length": 56, "img_height": 1080, "img_width": 1920}
    }

    # Loss weights
    CE_WEIGHT = 1.0
    LANE_IOU_WEIGHT = 0.5  # Auxiliary loss
    ROW_CONSISTENCY_WEIGHT = 0.3  # Auxiliary loss

    # Training
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    NUM_EPOCHS = 100
    WARMUP_EPOCHS = 5

    # Prompting settings
    MIXED_PROMPT_PROB = 0.5  # Probability of using prompts
    KP_PROMPT_DISTRIBUTION = [0.4, 0.3, 0.3]  # [0-kp, 2-kp, 4-kp]

    # HR v2 settings
    HR_V2_ENABLED = False
    HR_V2_SLOPE_THRESHOLD = 0.3
    HR_V2_DERIVATIVE_THRESHOLD = 0.1

    # Inference
    USE_KV_CACHE = True
    USE_LEVEL_CACHE = True
    UNCERTAINTY_THRESHOLD = 0.2

    # Paths
    DATA_ROOT = "./data"
    OUTPUT_DIR = "./outputs"
    CHECKPOINT_DIR = "./checkpoints"

    @classmethod
    def get_dataset_config(cls, dataset_name: str) -> Dict[str, Any]:
        """Get dataset-specific configuration"""
        return cls.DATASET_CONFIGS.get(dataset_name, cls.DATASET_CONFIGS["CULane"])

    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            key: value for key, value in cls.__dict__.items()
            if not key.startswith('_') and not callable(value)
        }