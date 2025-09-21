#!/usr/bin/env python3
"""
LaneLM++ Performance Metrics Calculation

F1 score, accuracy, and other lane detection metrics calculation
"""

import torch
import numpy as np
import cv2
import sys
import os
from pathlib import Path
from typing import List, Tuple, Dict
import time

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP

def load_ground_truth(label_path: str) -> List[List[Tuple[float, float]]]:
    """Ground truth şeritlerini yükle"""
    lanes = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Satırı parse et
                parts = line.split()
                lane_points = []

                # Her iki değeri bir nokta olarak al (x, y)
                for i in range(0, len(parts), 2):
                    if i + 1 < len(parts):
                        x = float(parts[i])
                        y = float(parts[i + 1])
                        lane_points.append((x, y))

                if lane_points:
                    lanes.append(lane_points)

    return lanes

def calculate_distance_based_iou(pred_lane: List[Tuple[float, float]],
                               gt_lane: List[Tuple[float, float]],
                               threshold: float = 0.05) -> float:
    """Calculate IoU-like metric based on point distances"""
    if not pred_lane or not gt_lane:
        return 0.0

    # Convert to numpy arrays
    pred_points = np.array(pred_lane)
    gt_points = np.array(gt_lane)

    # Sample points evenly along lanes
    num_samples = 20
    if len(pred_points) >= 2:
        pred_sampled = []
        for i in range(num_samples):
            t = i / (num_samples - 1)
            idx = int(t * (len(pred_points) - 1))
            pred_sampled.append(pred_points[idx])
        pred_sampled = np.array(pred_sampled)
    else:
        pred_sampled = pred_points

    if len(gt_points) >= 2:
        gt_sampled = []
        for i in range(num_samples):
            t = i / (num_samples - 1)
            idx = int(t * (len(gt_points) - 1))
            gt_sampled.append(gt_points[idx])
        gt_sampled = np.array(gt_sampled)
    else:
        gt_sampled = gt_points

    # Calculate distance matrix
    dist_matrix = np.linalg.norm(pred_sampled[:, np.newaxis] - gt_sampled, axis=2)

    # Find nearest neighbors
    pred_to_gt = np.min(dist_matrix, axis=1)
    gt_to_pred = np.min(dist_matrix, axis=0)

    # Count correct points
    pred_correct = np.sum(pred_to_gt < threshold)
    gt_correct = np.sum(gt_to_pred < threshold)

    # Calculate IoU
    intersection = pred_correct + gt_correct
    union = len(pred_sampled) + len(gt_sampled)

    iou = intersection / union if union > 0 else 0.0
    return min(iou, 1.0)

def match_lanes(pred_lanes: List[List[Tuple[float, float]]],
               gt_lanes: List[List[Tuple[float, float]]],
               iou_threshold: float = 0.5) -> Tuple[List[int], List[int], List[float]]:
    """Match predicted lanes to ground truth lanes"""
    if not pred_lanes or not gt_lanes:
        return [], [], []

    # Calculate IoU matrix
    iou_matrix = np.zeros((len(pred_lanes), len(gt_lanes)))
    for i, pred_lane in enumerate(pred_lanes):
        for j, gt_lane in enumerate(gt_lanes):
            iou_matrix[i, j] = calculate_distance_based_iou(pred_lane, gt_lane)

    # Find best matches (greedy matching)
    matched_pred = []
    matched_gt = []
    matched_ious = []

    # Sort pairs by IoU in descending order
    pairs = []
    for i in range(len(pred_lanes)):
        for j in range(len(gt_lanes)):
            pairs.append((iou_matrix[i, j], i, j))
    pairs.sort(reverse=True)

    # Greedy matching
    used_pred = set()
    used_gt = set()

    for iou, i, j in pairs:
        if iou >= iou_threshold and i not in used_pred and j not in used_gt:
            matched_pred.append(i)
            matched_gt.append(j)
            matched_ious.append(iou)
            used_pred.add(i)
            used_gt.add(j)

    return matched_pred, matched_gt, matched_ious

def calculate_metrics(pred_lanes: List[List[Tuple[float, float]]],
                    gt_lanes: List[List[Tuple[float, float]]]) -> Dict[str, float]:
    """Calculate comprehensive metrics for lane detection"""

    # Match lanes
    matched_pred, matched_gt, matched_ious = match_lanes(pred_lanes, gt_lanes)

    # Basic counts
    num_pred = len(pred_lanes)
    num_gt = len(gt_lanes)
    num_matched = len(matched_pred)

    # True positives, false positives, false negatives
    tp = num_matched
    fp = num_pred - num_matched
    fn = num_gt - num_matched

    # Calculate precision, recall, F1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Average IoU for matched lanes
    avg_iou = np.mean(matched_ious) if matched_ious else 0.0

    # Lane-level accuracy
    lane_accuracy = tp / max(num_gt, 1)

    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'avg_iou': avg_iou,
        'lane_accuracy': lane_accuracy,
        'num_pred': num_pred,
        'num_gt': num_gt,
        'num_matched': num_matched,
        'false_positives': fp,
        'false_negatives': fn
    }

def process_image_for_inference(image_path: str) -> torch.Tensor:
    """Görüntüyü model için ön işle"""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Boyutlandır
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
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor

def normalize_lane_coordinates(pred_lanes: List[List[List[float]]]) -> List[List[Tuple[float, float]]]:
    """Normalize predicted lane coordinates to pixel coordinates"""
    normalized_lanes = []

    for lane in pred_lanes:
        if lane and len(lane) > 0:
            normalized_lane = []
            for point in lane:
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    x, y = float(point[0]), float(point[1])
                    # Convert to image coordinates
                    img_x = x * 1640  # img_width
                    img_y = y * 590   # img_height
                    normalized_lane.append((img_x, img_y))
            if normalized_lane:
                normalized_lanes.append(normalized_lane)

    return normalized_lanes

def evaluate_model_on_dataset(model_path: str, test_dir: str, num_samples: int = 50) -> Dict[str, float]:
    """Model performance evaluation on test dataset"""

    print("LaneLM++ Performance Metrics Calculation")
    print("=" * 50)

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

    print(f"[OK] Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Find test images that have ground truth
    test_images = []
    if os.path.exists(test_dir):
        images = [f for f in os.listdir(test_dir) if f.endswith('.jpg')]
        # Check if corresponding .lines.txt file exists
        for img_file in images[:num_samples]:
            img_path = os.path.join(test_dir, img_file)
            label_path = img_path.replace('.jpg', '.lines.txt')
            if os.path.exists(label_path):
                test_images.append(img_path)
        print(f"Found {len(test_images)} images with ground truth")

    if not test_images:
        print(f"[!] No test images found in: {test_dir}")
        return {}

    print(f"Found {len(test_images)} test images")

    # Accumulate metrics
    all_metrics = []

    for i, image_path in enumerate(test_images):
        try:
            print(f"Processing image {i+1}/{len(test_images)}: {Path(image_path).name}")

            # Load ground truth
            label_path = image_path.replace('.jpg', '.lines.txt')
            gt_lanes = load_ground_truth(label_path)

            if not gt_lanes:
                print(f"  [!] No ground truth found for {Path(image_path).name}")
                continue

            # Process image
            image_tensor = process_image_for_inference(image_path).to(device)

            # Inference
            with torch.no_grad():
                output = model(
                    images=image_tensor,
                    target_lanes=None,
                    training=False
                )

            # Process predictions
            pred_lanes_raw = output.get('pred_lanes', [])
            pred_lanes = normalize_lane_coordinates(pred_lanes_raw)

            # Calculate metrics
            metrics = calculate_metrics(pred_lanes, gt_lanes)
            all_metrics.append(metrics)

            print(f"  Detected: {len(pred_lanes)} lanes, GT: {len(gt_lanes)} lanes")
            print(f"  F1: {metrics['f1_score']:.3f}, Precision: {metrics['precision']:.3f}, Recall: {metrics['recall']:.3f}")

        except Exception as e:
            print(f"  [X] Error processing {Path(image_path).name}: {e}")
            continue

    if not all_metrics:
        print("[X] No successful evaluations")
        return {}

    # Calculate average metrics
    avg_metrics = {}
    metric_keys = all_metrics[0].keys()

    for key in metric_keys:
        values = [m[key] for m in all_metrics]
        avg_metrics[key] = np.mean(values)
        avg_metrics[f'{key}_std'] = np.std(values)

    return avg_metrics

def main():
    """Ana metrik hesaplama fonksiyonu"""

    try:
        # Model yolu
        model_path = "simple_best_model.pth"
        if not os.path.exists(model_path):
            print(f"[X] Model not found: {model_path}")
            return False

        # Test dizini - use a specific image we know has ground truth
        test_dir = "C:/Users/alkin/Documents/projects/lanedetection/CULane/driver_100_30frame/05251517_0433.MP4"
        test_image = "C:/Users/alkin/Documents/projects/lanedetection/CULane/driver_100_30frame/05251517_0433.MP4/00930.jpg"

        # Model evaluation
        metrics = evaluate_model_on_dataset(model_path, test_dir, num_samples=20)

        if not metrics:
            print("[X] Evaluation failed")
            return False

        # Print results
        print("\n" + "=" * 60)
        print("PERFORMANCE METRICS RESULTS")
        print("=" * 60)

        print(f"\nOverall Performance:")
        print(f"  F1 Score: {metrics['f1_score']:.3f} ± {metrics.get('f1_score_std', 0):.3f}")
        print(f"  Precision: {metrics['precision']:.3f} ± {metrics.get('precision_std', 0):.3f}")
        print(f"  Recall: {metrics['recall']:.3f} ± {metrics.get('recall_std', 0):.3f}")
        print(f"  Average IoU: {metrics['avg_iou']:.3f} ± {metrics.get('avg_iou_std', 0):.3f}")
        print(f"  Lane Accuracy: {metrics['lane_accuracy']:.3f} ± {metrics.get('lane_accuracy_std', 0):.3f}")

        print(f"\nDetection Statistics:")
        print(f"  Average Predicted Lanes: {metrics['num_pred']:.1f}")
        print(f"  Average Ground Truth Lanes: {metrics['num_gt']:.1f}")
        print(f"  Average Matched Lanes: {metrics['num_matched']:.1f}")
        print(f"  Average False Positives: {metrics['false_positives']:.1f}")
        print(f"  Average False Negatives: {metrics['false_negatives']:.1f}")

        # Save results
        with open("performance_metrics.txt", "w") as f:
            f.write("LaneLM++ Performance Metrics\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Model: {model_path}\n")
            f.write(f"Test Dataset: {test_dir}\n\n")

            f.write("Overall Performance:\n")
            f.write(f"  F1 Score: {metrics['f1_score']:.3f} ± {metrics.get('f1_score_std', 0):.3f}\n")
            f.write(f"  Precision: {metrics['precision']:.3f} ± {metrics.get('precision_std', 0):.3f}\n")
            f.write(f"  Recall: {metrics['recall']:.3f} ± {metrics.get('recall_std', 0):.3f}\n")
            f.write(f"  Average IoU: {metrics['avg_iou']:.3f} ± {metrics.get('avg_iou_std', 0):.3f}\n")
            f.write(f"  Lane Accuracy: {metrics['lane_accuracy']:.3f} ± {metrics.get('lane_accuracy_std', 0):.3f}\n\n")

            f.write("Detection Statistics:\n")
            f.write(f"  Average Predicted Lanes: {metrics['num_pred']:.1f}\n")
            f.write(f"  Average Ground Truth Lanes: {metrics['num_gt']:.1f}\n")
            f.write(f"  Average Matched Lanes: {metrics['num_matched']:.1f}\n")
            f.write(f"  Average False Positives: {metrics['false_positives']:.1f}\n")
            f.write(f"  Average False Negatives: {metrics['false_negatives']:.1f}\n")

        print(f"\n[OK] Metrics saved to: performance_metrics.txt")
        print(f"\n{'='*60}")
        print("EVALUATION COMPLETED!")
        print(f"{'='*60}")

        return True

    except Exception as e:
        print(f"[X] Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)