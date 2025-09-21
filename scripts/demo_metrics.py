#!/usr/bin/env python3
"""
Demo: Calculate performance metrics with synthetic data
"""

import numpy as np
from calculate_metrics import calculate_metrics, match_lanes, calculate_distance_based_iou

def demo_metrics():
    """Demo metrics calculation with synthetic lane data"""
    print("LaneLM++ Metrics Calculation Demo")
    print("=" * 40)

    # Create synthetic ground truth lanes (similar to CULane format)
    gt_lanes = [
        # Left lane
        [(400, 590), (410, 550), (420, 510), (430, 470), (440, 430), (450, 390), (460, 350)],
        # Center lane
        [(820, 590), (820, 550), (820, 510), (820, 470), (820, 430), (820, 390), (820, 350)],
        # Right lane
        [(1240, 590), (1230, 550), (1220, 510), (1210, 470), (1200, 430), (1190, 390), (1180, 350)]
    ]

    # Create synthetic predicted lanes (with some noise and errors)
    pred_lanes = [
        # Good detection of left lane (with small error)
        [(405, 590), (415, 550), (425, 510), (435, 470), (445, 430), (455, 390), (465, 350)],
        # Good detection of center lane
        [(820, 590), (820, 550), (820, 510), (820, 470), (820, 430), (820, 390), (820, 350)],
        # False positive - non-existent lane
        [(1000, 590), (1005, 550), (1010, 510), (1015, 470)]
    ]

    print(f"Ground truth lanes: {len(gt_lanes)}")
    print(f"Predicted lanes: {len(pred_lanes)}")

    # Test individual IoU calculation
    print(f"\n{'='*40}")
    print("Individual IoU Calculations")
    print(f"{'='*40}")

    for i, pred_lane in enumerate(pred_lanes):
        for j, gt_lane in enumerate(gt_lanes):
            iou = calculate_distance_based_iou(pred_lane, gt_lane, threshold=0.05)
            print(f"Pred {i} vs GT {j}: IoU = {iou:.3f}")

    # Test lane matching
    print(f"\n{'='*40}")
    print("Lane Matching")
    print(f"{'='*40}")

    matched_pred, matched_gt, matched_ious = match_lanes(pred_lanes, gt_lanes, iou_threshold=0.3)

    print(f"Matched pairs: {len(matched_pred)}")
    for i, (p_idx, g_idx, iou) in enumerate(zip(matched_pred, matched_gt, matched_ious)):
        print(f"  Match {i}: Pred {p_idx} <-> GT {g_idx} (IoU: {iou:.3f})")

    # Calculate comprehensive metrics
    print(f"\n{'='*40}")
    print("Comprehensive Metrics")
    print(f"{'='*40}")

    metrics = calculate_metrics(pred_lanes, gt_lanes)

    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"F1 Score: {metrics['f1_score']:.3f}")
    print(f"Average IoU: {metrics['avg_iou']:.3f}")
    print(f"Lane Accuracy: {metrics['lane_accuracy']:.3f}")
    print(f"False Positives: {metrics['false_positives']}")
    print(f"False Negatives: {metrics['false_negatives']}")

    # Test edge cases
    print(f"\n{'='*40}")
    print("Edge Cases")
    print(f"{'='*40}")

    # Empty predictions
    empty_metrics = calculate_metrics([], gt_lanes)
    print(f"Empty predictions - F1: {empty_metrics['f1_score']:.3f}")

    # Perfect predictions
    perfect_metrics = calculate_metrics(gt_lanes, gt_lanes)
    print(f"Perfect predictions - F1: {perfect_metrics['f1_score']:.3f}")

    # Completely wrong predictions
    wrong_lanes = [[(100, 100), (200, 200)], [(300, 300), (400, 400)]]
    wrong_metrics = calculate_metrics(wrong_lanes, gt_lanes)
    print(f"Wrong predictions - F1: {wrong_metrics['f1_score']:.3f}")

    print(f"\n{'='*40}")
    print("Demo completed successfully!")
    print(f"{'='*40}")

    return True

if __name__ == "__main__":
    demo_metrics()