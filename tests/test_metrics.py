"""
Tests for LaneLM++ metrics computation
"""

import pytest
import torch
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.metrics import LaneMetrics, normalize_lanes, denormalize_lanes

class TestLaneMetrics:
    """Test cases for LaneMetrics"""

    def setup_method(self):
        """Setup test fixtures"""
        self.metrics = LaneMetrics(iou_threshold=0.5, pixel_threshold=20)

    def test_lane_iou_identical_lanes(self):
        """Test IoU computation for identical lanes"""
        lane1 = [(0, 0), (100, 100), (200, 200)]
        lane2 = [(0, 0), (100, 100), (200, 200)]

        iou = self.metrics.compute_lane_iou(lane1, lane2)
        assert iou == 1.0  # Perfect match

    def test_lane_iou_different_lanes(self):
        """Test IoU computation for different lanes"""
        lane1 = [(0, 0), (100, 100), (200, 200)]
        lane2 = [(50, 50), (150, 150), (250, 250)]

        iou = self.metrics.compute_lane_iou(lane1, lane2)
        assert 0.0 <= iou <= 1.0
        assert iou < 1.0  # Should be less than perfect match

    def test_lane_iou_empty_lanes(self):
        """Test IoU computation with empty lanes"""
        lane1 = []
        lane2 = [(0, 0), (100, 100)]

        iou = self.metrics.compute_lane_iou(lane1, lane2)
        assert iou == 0.0

    def test_lane_iou_single_point_lanes(self):
        """Test IoU computation with single point lanes"""
        lane1 = [(0, 0)]
        lane2 = [(5, 5)]  # Close point

        iou = self.metrics.compute_lane_iou(lane1, lane2)
        assert iou >= 0.0

    def test_lane_matching_perfect(self):
        """Test lane matching with perfect correspondence"""
        pred_lanes = [
            [(0, 0), (100, 100), (200, 200)],
            [(300, 0), (400, 100), (500, 200)]
        ]
        gt_lanes = [
            [(0, 0), (100, 100), (200, 200)],
            [(300, 0), (400, 100), (500, 200)]
        ]

        pred_matches, gt_matches = self.metrics.match_lanes(pred_lanes, gt_lanes)

        assert len(pred_matches) == 2  # All lanes should match
        assert len(gt_matches) == 2
        assert set(pred_matches) == {0, 1}
        assert set(gt_matches) == {0, 1}

    def test_lane_matching_no_match(self):
        """Test lane matching with no correspondence"""
        pred_lanes = [
            [(0, 0), (100, 100)],
            [(200, 0), (300, 100)]
        ]
        gt_lanes = [
            [(500, 500), (600, 600)],  # Far from predictions
            [(700, 500), (800, 600)]
        ]

        pred_matches, gt_matches = self.metrics.match_lanes(pred_lanes, gt_lanes)

        assert len(pred_matches) == 0  # No lanes should match
        assert len(gt_matches) == 0

    def test_lane_matching_partial_match(self):
        """Test lane matching with partial correspondence"""
        pred_lanes = [
            [(0, 0), (100, 100)],  # Should match
            [(500, 500), (600, 600)]  # Should not match
        ]
        gt_lanes = [
            [(0, 0), (100, 100)],  # Should match
            [(700, 700), (800, 800)]  # Should not match
        ]

        pred_matches, gt_matches = self.metrics.match_lanes(pred_lanes, gt_lanes)

        assert len(pred_matches) == 1
        assert len(gt_matches) == 1
        assert pred_matches[0] == 0
        assert gt_matches[0] == 0

    def test_metrics_computation_simple(self):
        """Test metrics computation for simple case"""
        pred_lanes_list = [
            [[(0, 0), (100, 100)]],
            [[(200, 0), (300, 100)]]
        ]
        gt_lanes_list = [
            [[(0, 0), (100, 100)]],
            [[(200, 0), (300, 100)]]
        ]

        metrics = self.metrics.compute_metrics(pred_lanes_list, gt_lanes_list)

        # Should have perfect metrics
        assert metrics['f1_score'] == 1.0
        assert metrics['precision'] == 1.0
        assert metrics['recall'] == 1.0
        assert metrics['true_positives'] == 2
        assert metrics['false_positives'] == 0
        assert metrics['false_negatives'] == 0

    def test_metrics_computation_with_errors(self):
        """Test metrics computation with prediction errors"""
        pred_lanes_list = [
            [[(0, 0), (100, 100)]],  # Correct
            [[(500, 500), (600, 600)]]  # False positive
        ]
        gt_lanes_list = [
            [[(0, 0), (100, 100)]],  # Correct
            [[(200, 0), (300, 100)]]  # False negative
        ]

        metrics = self.metrics.compute_metrics(pred_lanes_list, gt_lanes_list)

        # Should have:
        # 1 true positive, 1 false positive, 1 false negative
        assert metrics['true_positives'] == 1
        assert metrics['false_positives'] == 1
        assert metrics['false_negatives'] == 1

        # Precision = TP / (TP + FP) = 1/2 = 0.5
        # Recall = TP / (TP + FN) = 1/2 = 0.5
        # F1 = 2 * P * R / (P + R) = 2 * 0.5 * 0.5 / (0.5 + 0.5) = 0.5
        assert abs(metrics['precision'] - 0.5) < 1e-6
        assert abs(metrics['recall'] - 0.5) < 1e-6
        assert abs(metrics['f1_score'] - 0.5) < 1e-6

    def test_metrics_computation_empty_predictions(self):
        """Test metrics computation with empty predictions"""
        pred_lanes_list = [[]]  # No predictions
        gt_lanes_list = [[[(0, 0), (100, 100)]]]  # One ground truth

        metrics = self.metrics.compute_metrics(pred_lanes_list, gt_lanes_list)

        # Should have 0 TP, 0 FP, 1 FN
        assert metrics['true_positives'] == 0
        assert metrics['false_positives'] == 0
        assert metrics['false_negatives'] == 1
        assert metrics['precision'] == 0.0
        assert metrics['recall'] == 0.0
        assert metrics['f1_score'] == 0.0

    def test_metrics_computation_empty_ground_truth(self):
        """Test metrics computation with empty ground truth"""
        pred_lanes_list = [[[(0, 0), (100, 100)]]]  # One prediction
        gt_lanes_list = [[]]  # No ground truth

        metrics = self.metrics.compute_metrics(pred_lanes_list, gt_lanes_list)

        # Should have 0 TP, 1 FP, 0 FN
        assert metrics['true_positives'] == 0
        assert metrics['false_positives'] == 1
        assert metrics['false_negatives'] == 0
        assert metrics['precision'] == 0.0
        assert metrics['recall'] == 1.0  # No FN means perfect recall
        assert metrics['f1_score'] == 0.0

    def test_metrics_reset(self):
        """Test metrics reset functionality"""
        # Compute some metrics first
        pred_lanes_list = [[[(0, 0), (100, 100)]]]
        gt_lanes_list = [[[(0, 0), (100, 100)]]]
        self.metrics.compute_metrics(pred_lanes_list, gt_lanes_list)

        # Reset metrics
        self.metrics.reset()

        # Metrics should be zeroed
        assert self.metrics.true_positives == 0
        assert self.metrics.false_positives == 0
        assert self.metrics.false_negatives == 0
        assert self.metrics.total_iou == 0.0
        assert self.metrics.num_matches == 0

    def test_category_wise_metrics(self):
        """Test category-wise metrics computation"""
        pred_lanes_list = [
            [[(0, 0), (100, 100)]],  # Image 1 - category 'normal'
            [[(500, 500), (600, 600)]]  # Image 2 - category 'hard'
        ]
        gt_lanes_list = [
            [[(0, 0), (100, 100)]],  # Perfect match
            [[(200, 0), (300, 100)]]  # No match
        ]
        categories = ['normal', 'hard']

        metrics = self.metrics.compute_metrics(pred_lanes_list, gt_lanes_list, categories)

        assert 'categories' in metrics
        assert 'normal' in metrics['categories']
        assert 'hard' in metrics['categories']

        # Normal category should have perfect metrics
        normal_metrics = metrics['categories']['normal']
        assert normal_metrics['f1_score'] == 1.0

        # Hard category should have poor metrics
        hard_metrics = metrics['categories']['hard']
        assert hard_metrics['f1_score'] == 0.0

    def test_tusimple_metrics(self):
        """Test TuSimple-specific metrics computation"""
        pred_lanes_list = [
            [[(0, 0), (100, 100)]],
            [[(200, 0), (300, 100)]]
        ]
        gt_lanes_list = [
            [[(0, 0), (100, 100)]],
            [[(200, 0), (300, 100)]]
        ]

        metrics = self.metrics.compute_tusimple_metrics(pred_lanes_list, gt_lanes_list)

        assert 'accuracy' in metrics
        assert 'false_positives' in metrics
        assert 'false_negatives' in metrics
        assert 'total_samples' in metrics
        assert metrics['accuracy'] > 0.0

    def test_detailed_report(self):
        """Test detailed report generation"""
        pred_lanes_list = [
            [[(0, 0), (100, 100)]],
            [[(500, 500), (600, 600)]]
        ]
        gt_lanes_list = [
            [[(0, 0), (100, 100)]],
            [[(200, 0), (300, 100)]]
        ]

        self.metrics.compute_metrics(pred_lanes_list, gt_lanes_list)
        report = self.metrics.get_detailed_report()

        assert 'summary' in report
        assert 'per_image_stats' in report
        assert 'f1_score' in report['summary']
        assert 'avg_precision' in report['per_image_stats']

    def test_print_summary(self, capsys):
        """Test summary printing"""
        pred_lanes_list = [
            [[(0, 0), (100, 100)]]
        ]
        gt_lanes_list = [
            [[(0, 0), (100, 100)]]
        ]

        self.metrics.compute_metrics(pred_lanes_list, gt_lanes_list)
        self.metrics.print_summary()

        captured = capsys.readouterr()
        assert "Lane Detection Metrics Summary" in captured.out
        assert "F1 Score:" in captured.out

class TestCoordinateConversion:
    """Test coordinate normalization/denormalization"""

    def test_normalize_lanes(self):
        """Test lane coordinate normalization"""
        lanes = [
            [(800, 600), (400, 300)],  # Corner and center
            [(200, 150), (600, 450)]   # Other points
        ]
        img_width, img_height = 800, 600

        normalized = normalize_lanes(lanes, img_width, img_height)

        # Check that all coordinates are in [0, 1]
        for lane in normalized:
            for x, y in lane:
                assert 0.0 <= x <= 1.0
                assert 0.0 <= y <= 1.0

        # Check specific values
        assert normalized[0][0] == (1.0, 1.0)  # (800, 600) -> (1, 1)
        assert normalized[0][1] == (0.5, 0.5)  # (400, 300) -> (0.5, 0.5)

    def test_denormalize_lanes(self):
        """Test lane coordinate denormalization"""
        lanes = [
            [(1.0, 1.0), (0.5, 0.5)],  # Corner and center
            [(0.25, 0.25), (0.75, 0.75)]  # Other points
        ]
        img_width, img_height = 800, 600

        denormalized = denormalize_lanes(lanes, img_width, img_height)

        # Check specific values
        assert denormalized[0][0] == (800.0, 600.0)  # (1, 1) -> (800, 600)
        assert denormalized[0][1] == (400.0, 300.0)  # (0.5, 0.5) -> (400, 300)

    def test_round_trip_conversion(self):
        """Test round-trip normalization/denormalization"""
        original_lanes = [
            [(100, 200), (300, 400), (500, 600)],
            [(150, 250), (350, 450)]
        ]
        img_width, img_height = 800, 600

        # Normalize then denormalize
        normalized = normalize_lanes(original_lanes, img_width, img_height)
        denormalized = denormalize_lanes(normalized, img_width, img_height)

        # Should be approximately equal (allowing for quantization)
        for orig_lane, denorm_lane in zip(original_lanes, denormalized):
            assert len(orig_lane) == len(denorm_lane)
            for (orig_x, orig_y), (denorm_x, denorm_y) in zip(orig_lane, denorm_lane):
                assert abs(orig_x - denorm_x) < 1e-6
                assert abs(orig_y - denorm_y) < 1e-6

if __name__ == '__main__':
    pytest.main([__file__])