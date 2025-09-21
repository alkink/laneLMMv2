#!/usr/bin/env python3
"""
Test metrics calculation on a single image
"""

import torch
import numpy as np
import cv2
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP
from calculate_metrics import load_ground_truth, normalize_lane_coordinates, calculate_metrics

def test_single_image():
    """Test metrics on a single known image"""
    print("Testing Metrics Calculation on Single Image")
    print("=" * 50)

    # Paths
    model_path = "simple_best_model.pth"
    image_path = "C:/Users/alkin/Documents/projects/lanedetection/CULane/driver_100_30frame/05251517_0433.MP4/00930.jpg"
    label_path = "C:/Users/alkin/Documents/projects/lanedetection/CULane/driver_100_30frame/05251517_0433.MP4/00930.lines.txt"

    # Check files exist
    if not os.path.exists(model_path):
        print(f"[X] Model not found: {model_path}")
        return False

    if not os.path.exists(image_path):
        print(f"[X] Image not found: {image_path}")
        return False

    if not os.path.exists(label_path):
        print(f"[X] Label not found: {label_path}")
        return False

    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    config = Config()
    config.NBINS = 100
    config.MAX_LENGTH = 30
    config.DECODER_LAYERS = 4

    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    model = LaneLMPP(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"[OK] Model loaded")
    print(f"[OK] Model tokenizer coord_scale: {model.tokenizer.coord_scale}")
    print(f"[OK] Model tokenizer img_width: {model.tokenizer.img_width}")
    print(f"[OK] Model tokenizer img_height: {model.tokenizer.img_height}")

    # Load ground truth
    gt_lanes = load_ground_truth(label_path)
    print(f"[OK] Ground truth loaded: {len(gt_lanes)} lanes")
    for i, lane in enumerate(gt_lanes):
        print(f"  GT Lane {i}: {len(lane)} points, first: {lane[0] if lane else 'None'}")

    # Process image
    image = cv2.imread(image_path)
    if image is None:
        print(f"[X] Could not load image: {image_path}")
        return False

    # Preprocess
    h, w = image.shape[:2]
    target_h, target_w = 590, 1640

    if h != target_h or w != target_w:
        image = cv2.resize(image, (target_w, target_h))

    # BGR -> RGB ve normalize
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_norm = image_rgb.astype(np.float32) / 255.0

    # ImageNet stats ile normalize
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_norm = (image_norm - mean) / std

    # Tensor'e çevir
    image_tensor = torch.from_numpy(image_norm).permute(2, 0, 1).float()
    image_tensor = image_tensor.unsqueeze(0).to(device)

    print(f"[OK] Image preprocessed: {image_tensor.shape}")

    # Inference
    with torch.no_grad():
        output = model(
            images=image_tensor,
            target_lanes=None,
            training=False
        )

    print(f"[OK] Inference completed")

    # Process predictions
    pred_lanes_raw = output.get('pred_lanes', [])
    print(f"[OK] Raw predictions: {pred_lanes_raw}")
    print(f"Output keys: {output.keys()}")

    # Get generated tokens and decode properly
    generated_tokens = output.get('generated_tokens', None)
    if generated_tokens is not None:
        print(f"[OK] Generated tokens shape: {generated_tokens.shape}")
        print(f"[OK] Generated tokens: {generated_tokens}")
        print(f"[OK] Tokenizer vocab size: {model.tokenizer.vocab_size}")
        print(f"[OK] Tokenizer special tokens: start={model.tokenizer.start_token}, eos={model.tokenizer.eos_token}, pad={model.tokenizer.pad_token}")

        # Convert to CPU and numpy for easier handling
        tokens_np = generated_tokens.cpu().numpy()
        print(f"[OK] Tokens as numpy: {tokens_np}")

        # Decode using model's tokenizer
        pred_lanes = model.tokenizer.decode_batch(generated_tokens)
        print(f"[OK] Decoded {len(pred_lanes)} lanes using model tokenizer")
    else:
        # Fallback to raw predictions
        pred_lanes = normalize_lane_coordinates(pred_lanes_raw)

    print(f"[OK] Predictions processed: {len(pred_lanes)} lanes")
    for i, lane in enumerate(pred_lanes):
        print(f"  Pred Lane {i}: {len(lane)} points, first: {lane[0] if lane else 'None'}")

    # Calculate metrics
    metrics = calculate_metrics(pred_lanes, gt_lanes)

    print(f"\n{'='*50}")
    print("METRICS RESULTS")
    print(f"{'='*50}")
    print(f"F1 Score: {metrics['f1_score']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"Average IoU: {metrics['avg_iou']:.3f}")
    print(f"Lane Accuracy: {metrics['lane_accuracy']:.3f}")
    print(f"Predicted: {metrics['num_pred']}, GT: {metrics['num_gt']}, Matched: {metrics['num_matched']}")

    return True

if __name__ == "__main__":
    success = test_single_image()
    exit(0 if success else 1)