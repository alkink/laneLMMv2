"""
Lane Detection Metrics

Comprehensive metrics computation for lane detection evaluation.
Supports standard metrics like F1, precision, recall, and dataset-specific metrics.
"""

import torch
import numpy as np
from typing import List, Tuple, Dict, Optional, Union
from collections import defaultdict
import cv2

class LaneMetrics:
    """Comprehensive lane detection metrics computation"""

    def __init__(self, iou_threshold: float = 0.5, pixel_threshold: int = 20):
        """
        Args:
            iou_threshold: IoU threshold for lane matching
            pixel_threshold: Pixel distance threshold for point matching
        """
        self.iou_threshold = iou_threshold
        self.pixel_threshold = pixel_threshold

        # Metric accumulators
        self.reset()

    def reset(self):
        """Reset all metric accumulators"""
        self.true_positives = 0
        self.false_positives = 0
        self.false_negatives = 0
        self.total_iou = 0.0
        self.num_matches = 0

        # For detailed metrics
        self.per_image_results = []
        self.category_results = defaultdict(list)

    def compute_lane_iou(self, lane1: List[Tuple[float, float]],
                        lane2: List[Tuple[float, float]]) -> float:
        """
        Compute IoU between two lanes using point-to-point distance

        Args:
            lane1: First lane coordinates [(x1,y1), (x2,y2), ...]
            lane2: Second lane coordinates [(x1,y1), (x2,y2), ...]

        Returns:
            IoU score
        """
        if len(lane1) == 0 or len(lane2) == 0:
            return 0.0

        # Convert to numpy arrays
        lane1_np = np.array(lane1)
        lane2_np = np.array(lane2)

        # Compute pairwise distances
        distances = np.zeros((len(lane1), len(lane2)))
        for i, p1 in enumerate(lane1_np):
            for j, p2 in enumerate(lane2_np):
                distances[i, j] = np.linalg.norm(p1 - p2)

        # Find closest points
        lane1_to_lane2 = np.min(distances, axis=1)
        lane2_to_lane1 = np.min(distances, axis=0)

        # Count points within threshold
        lane1_correct = np.sum(lane1_to_lane2 < self.pixel_threshold)
        lane2_correct = np.sum(lane2_to_lane1 < self.pixel_threshold)

        # Compute IoU-like metric
        intersection = lane1_correct + lane2_correct
        union = len(lane1) + len(lane2)

        return intersection / union if union > 0 else 0.0

    def match_lanes(self, pred_lanes: List[List[Tuple[float, float]]],
                   gt_lanes: List[List[Tuple[float, float]]]) -> Tuple[List[int], List[int]]:
        """
        Match predicted lanes to ground truth lanes using Hungarian algorithm

        Args:
            pred_lanes: Predicted lanes
            gt_lanes: Ground truth lanes

        Returns:
            (pred_matches, gt_matches): Matching indices
        """
        if len(pred_lanes) == 0 or len(gt_lanes) == 0:
            return [], []

        # Compute IoU matrix
        iou_matrix = np.zeros((len(pred_lanes), len(gt_lanes)))
        for i, pred_lane in enumerate(pred_lanes):
            for j, gt_lane in enumerate(gt_lanes):
                iou = self.compute_lane_iou(pred_lane, gt_lane)
                iou_matrix[i, j] = iou

        # Greedy matching (for simplicity, could use Hungarian algorithm)
        pred_matches = []
        gt_matches = []

        # Sort by IoU in descending order
        matches = []
        for i in range(len(pred_lanes)):
            for j in range(len(gt_lanes)):
                if iou_matrix[i, j] >= self.iou_threshold:
                    matches.append((iou_matrix[i, j], i, j))

        matches.sort(reverse=True)

        used_pred = set()
        used_gt = set()

        for _, pred_idx, gt_idx in matches:
            if pred_idx not in used_pred and gt_idx not in used_gt:
                pred_matches.append(pred_idx)
                gt_matches.append(gt_idx)
                used_pred.add(pred_idx)
                used_gt.add(gt_idx)

        return pred_matches, gt_matches

    def compute_metrics(self, pred_lanes_list: List[List[List[Tuple[float, float]]]],
                       gt_lanes_list: List[List[List[Tuple[float, float]]]],
                       categories: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Compute comprehensive metrics for a batch of predictions

        Args:
            pred_lanes_list: List of predicted lanes for each image
            gt_lanes_list: List of ground truth lanes for each image
            categories: Optional category labels for each image

        Returns:
            Dictionary with computed metrics
        """
        self.reset()

        for img_idx, (pred_lanes, gt_lanes) in enumerate(zip(pred_lanes_list, gt_lanes_list)):
            # Match lanes
            pred_matches, gt_matches = self.match_lanes(pred_lanes, gt_lanes)

            # Update counters
            tp = len(pred_matches)
            fp = len(pred_lanes) - tp
            fn = len(gt_lanes) - len(gt_matches)

            self.true_positives += tp
            self.false_positives += fp
            self.false_negatives += fn

            # Compute IoU for matched lanes
            for pred_idx, gt_idx in zip(pred_matches, gt_matches):
                iou = self.compute_lane_iou(pred_lanes[pred_idx], gt_lanes[gt_idx])
                self.total_iou += iou
                self.num_matches += 1

            # Store per-image results
            self.per_image_results.append({
                'tp': tp,
                'fp': fp,
                'fn': fn,
                'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
                'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
                'f1': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
            })

            # Store category results if available
            if categories and img_idx < len(categories):
                category = categories[img_idx]
                self.category_results[category].append({
                    'tp': tp,
                    'fp': fp,
                    'fn': fn
                })

        # Compute overall metrics
        metrics = self._compute_overall_metrics()

        # Compute category-wise metrics
        if self.category_results:
            metrics['categories'] = self._compute_category_metrics()

        return metrics

    def _compute_overall_metrics(self) -> Dict[str, float]:
        """Compute overall metrics from accumulated values"""
        # Basic metrics
        precision = self.true_positives / (self.true_positives + self.false_positives) \
                   if (self.true_positives + self.false_positives) > 0 else 0.0
        recall = self.true_positives / (self.true_positives + self.false_negatives) \
                 if (self.true_positives + self.false_negatives) > 0 else 0.0
        f1_score = 2 * precision * recall / (precision + recall) \
                   if (precision + recall) > 0 else 0.0

        # Average IoU for matched lanes
        avg_iou = self.total_iou / self.num_matches if self.num_matches > 0 else 0.0

        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'avg_iou': avg_iou,
            'true_positives': self.true_positives,
            'false_positives': self.false_positives,
            'false_negatives': self.false_negatives
        }

    def _compute_category_metrics(self) -> Dict[str, Dict[str, float]]:
        """Compute metrics for each category"""
        category_metrics = {}

        for category, results in self.category_results.items():
            total_tp = sum(r['tp'] for r in results)
            total_fp = sum(r['fp'] for r in results)
            total_fn = sum(r['fn'] for r in results)

            precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
            recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
            f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            category_metrics[category] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'num_images': len(results)
            }

        return category_metrics

    def compute_tusimple_metrics(self, pred_lanes_list: List[List[List[Tuple[float, float]]]],
                                gt_lanes_list: List[List[List[Tuple[float, float]]]]) -> Dict[str, float]:
        """
        Compute TuSimple-specific metrics (accuracy, FP, FN)

        Args:
            pred_lanes_list: List of predicted lanes
            gt_lanes_list: List of ground truth lanes

        Returns:
            TuSimple metrics
        """
        total_correct = 0
        total_false_positives = 0
        total_false_negatives = 0
        total_samples = 0

        for pred_lanes, gt_lanes in zip(pred_lanes_list, gt_lanes_list):
            # TuSimple evaluation logic
            # This is a simplified version - actual TuSimple evaluation
            # requires specific coordinate sampling and thresholds

            pred_matches, gt_matches = self.match_lanes(pred_lanes, gt_lanes)

            # Count correct, false positives, false negatives
            correct = len(pred_matches)
            false_positives = len(pred_lanes) - correct
            false_negatives = len(gt_lanes) - len(gt_matches)

            total_correct += correct
            total_false_positives += false_positives
            total_false_negatives += false_negatives
            total_samples += 1

        # Compute accuracy
        accuracy = total_correct / (total_correct + total_false_positives + total_false_negatives) \
                   if (total_correct + total_false_positives + total_false_negatives) > 0 else 0.0

        return {
            'accuracy': accuracy,
            'false_positives': total_false_positives,
            'false_negatives': total_false_negatives,
            'total_samples': total_samples
        }

    def get_detailed_report(self) -> Dict:
        """Get detailed evaluation report"""
        report = {
            'summary': self._compute_overall_metrics(),
            'per_image_stats': {
                'avg_precision': np.mean([r['precision'] for r in self.per_image_results]),
                'avg_recall': np.mean([r['recall'] for r in self.per_image_results]),
                'avg_f1': np.mean([r['f1'] for r in self.per_image_results]),
                'std_precision': np.std([r['precision'] for r in self.per_image_results]),
                'std_recall': np.std([r['recall'] for r in self.per_image_results]),
                'std_f1': np.std([r['f1'] for r in self.per_image_results])
            }
        }

        if self.category_results:
            report['categories'] = self._compute_category_metrics()

        return report

    def print_summary(self):
        """Print a summary of the computed metrics"""
        metrics = self._compute_overall_metrics()

        print("=" * 50)
        print("Lane Detection Metrics Summary")
        print("=" * 50)
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print(f"Average IoU: {metrics['avg_iou']:.4f}")
        print(f"True Positives: {metrics['true_positives']}")
        print(f"False Positives: {metrics['false_positives']}")
        print(f"False Negatives: {metrics['false_negatives']}")
        print("=" * 50)

        if self.category_results:
            print("\nCategory-wise Results:")
            print("-" * 30)
            for category, cat_metrics in self._compute_category_metrics().items():
                print(f"{category:12s}: F1={cat_metrics['f1_score']:.3f}, "
                      f"P={cat_metrics['precision']:.3f}, R={cat_metrics['recall']:.3f}")

# Utility functions for coordinate conversion
def denormalize_lanes(lanes: List[List[Tuple[float, float]]],
                     img_width: int, img_height: int) -> List[List[Tuple[float, float]]]:
    """Denormalize lanes from [0,1] to pixel coordinates"""
    denorm_lanes = []
    for lane in lanes:
        denorm_lane = [(x * img_width, y * img_height) for x, y in lane]
        denorm_lanes.append(denorm_lane)
    return denorm_lanes

def normalize_lanes(lanes: List[List[Tuple[float, float]]],
                   img_width: int, img_height: int) -> List[List[Tuple[float, float]]]:
    """Normalize lanes from pixel coordinates to [0,1]"""
    norm_lanes = []
    for lane in lanes:
        norm_lane = [(x / img_width, y / img_height) for x, y in lane]
        norm_lanes.append(norm_lane)
    return norm_lanes