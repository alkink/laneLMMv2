"""
LaneLM++ Evaluation Script

Evaluation script for LaneLM++ model with comprehensive metrics.
Supports multiple evaluation modes and prompt-based testing.
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
import json
from pathlib import Path
import time

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import LaneLMPP
from configs.config import Config
from data.dataset import LaneDataset  # To be implemented
from utils.metrics import LaneMetrics  # To be implemented
from utils.logger import setup_logger  # To be implemented
from utils.visualization import visualize_lane_detection  # To be implemented

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Evaluate LaneLM++ model')

    # Model settings
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='CULane',
                       choices=['CULane', 'TuSimple', 'LLAMAS'],
                       help='Dataset name')
    parser.add_argument('--data_root', type=str, default='./data',
                       help='Dataset root directory')
    parser.add_argument('--split', type=str, default='test',
                       choices=['val', 'test'],
                       help='Dataset split to evaluate')

    # Evaluation settings
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU ID to use')

    # Prompt evaluation
    parser.add_argument('--eval_prompts', action='store_true',
                       help='Evaluate with different prompt settings')
    parser.add_argument('--prompt_types', type=str, nargs='+',
                       default=['0kp', '2kp', '4kp'],
                       choices=['0kp', '2kp', '4kp'],
                       help='Types of prompts to evaluate')

    # Output settings
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                       help='Output directory')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save prediction results')
    parser.add_argument('--save_visualizations', action='store_true',
                       help='Save visualization images')
    parser.add_argument('--detailed_metrics', action='store_true',
                       help='Compute detailed category-wise metrics')

    # Performance settings
    parser.add_argument('--measure_latency', action='store_true',
                       help='Measure inference latency')
    parser.add_argument('--num_warmup', type=int, default=10,
                       help='Number of warmup iterations for latency measurement')
    parser.add_argument('--num_iterations', type=int, default=100,
                       help='Number of iterations for latency measurement')

    return parser.parse_args()

class LaneLMPPEvaluator:
    """LaneLM++ Evaluator"""
    def __init__(self, config: Config, args):
        self.config = config
        self.args = args
        self.device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')

        # Setup logging
        self.logger = setup_logger('evaluate', args.output_dir)

        # Setup output directory
        os.makedirs(args.output_dir, exist_ok=True)
        if args.save_visualizations:
            os.makedirs(os.path.join(args.output_dir, 'visualizations'), exist_ok=True)

        # Load model
        self.model = self._load_model()
        self.logger.info(f"Model loaded from {args.checkpoint}")

        # Setup dataset
        self.dataset = LaneDataset(
            root=args.data_root,
            dataset_name=args.dataset,
            split=args.split,
            config=config
        )
        self.data_loader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True
        )

        # Setup metrics
        self.metrics = LaneMetrics()

    def _load_model(self) -> LaneLMPP:
        """Load model from checkpoint"""
        checkpoint = torch.load(self.args.checkpoint, map_location='cpu')

        # Load config from checkpoint if available
        if 'config' in checkpoint:
            saved_config = checkpoint['config']
            for key, value in saved_config.items():
                setattr(self.config, key, value)

        # Initialize model
        model = LaneLMPP(self.config).to(self.device)

        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        return model

    def evaluate_standard(self) -> Dict[str, float]:
        """Standard evaluation without prompts"""
        self.logger.info("Starting standard evaluation...")

        all_pred_lanes = []
        all_gt_lanes = []
        inference_times = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.data_loader):
                images = batch['image'].to(self.device)
                target_lanes = batch['lanes']
                image_paths = batch.get('image_path', [])

                # Measure inference time
                start_time = time.time() if self.args.measure_latency else None

                # Forward pass
                output = self.model(
                    images=images,
                    target_lanes=None,
                    training=False
                )

                if self.args.measure_latency:
                    inference_time = time.time() - start_time
                    inference_times.append(inference_time)

                # Collect predictions
                all_pred_lanes.extend(output['pred_lanes'])
                all_gt_lanes.extend(target_lanes)

                # Save visualizations if requested
                if self.args.save_visualizations and batch_idx < 50:  # Save first 50 samples
                    for i in range(len(images)):
                        pred_lane = output['pred_lanes'][i]
                        gt_lane = target_lanes[i]
                        image_path = image_paths[i] if i < len(image_paths) else None

                        visualize_lane_detection(
                            images[i].cpu(),
                            pred_lane,
                            gt_lane,
                            save_path=os.path.join(
                                self.args.output_dir,
                                'visualizations',
                                f'sample_{batch_idx * self.args.batch_size + i}.png'
                            )
                        )

        # Compute metrics
        metrics = self.metrics.compute_metrics(all_pred_lanes, all_gt_lanes)

        # Add latency metrics if measured
        if self.args.measure_latency and inference_times:
            metrics.update({
                'avg_inference_time_ms': np.mean(inference_times) * 1000,
                'std_inference_time_ms': np.std(inference_times) * 1000,
                'fps': 1.0 / np.mean(inference_times)
            })

        return metrics

    def evaluate_prompts(self) -> Dict[str, Dict[str, float]]:
        """Evaluate with different prompt settings"""
        self.logger.info("Starting prompt-based evaluation...")

        prompt_results = {}

        for prompt_type in self.args.prompt_types:
            self.logger.info(f"Evaluating with {prompt_type} prompts...")

            all_pred_lanes = []
            all_gt_lanes = []

            with torch.no_grad():
                for batch_idx, batch in enumerate(self.data_loader):
                    images = batch['image'].to(self.device)
                    target_lanes = batch['lanes']

                    # Generate prompts based on type
                    keypoints_list = []
                    for gt_lane in target_lanes:
                        if prompt_type == '0kp':
                            keypoints = []
                        elif prompt_type == '2kp':
                            if len(gt_lane) >= 2:
                                keypoints = [gt_lane[0], gt_lane[-1]]
                            else:
                                keypoints = []
                        elif prompt_type == '4kp':
                            if len(gt_lane) >= 4:
                                n = len(gt_lane)
                                keypoints = [
                                    gt_lane[0],
                                    gt_lane[n//3],
                                    gt_lane[2*n//3],
                                    gt_lane[-1]
                                ]
                            else:
                                keypoints = []
                        else:
                            keypoints = []

                        keypoints_list.append(keypoints)

                    # Forward pass with prompts
                    output = self.model.prompt_generation(
                        images=images,
                        keypoints=keypoints_list
                    )

                    # Collect predictions
                    all_pred_lanes.extend(output['pred_lanes'])
                    all_gt_lanes.extend(target_lanes)

            # Compute metrics for this prompt type
            metrics = self.metrics.compute_metrics(all_pred_lanes, all_gt_lanes)
            prompt_results[prompt_type] = metrics

        return prompt_results

    def evaluate_categories(self) -> Dict[str, float]:
        """Evaluate on different categories (if supported by dataset)"""
        if not self.args.detailed_metrics:
            return {}

        self.logger.info("Starting category-wise evaluation...")

        # This would require dataset category information
        # Implementation depends on specific dataset format
        category_metrics = {}

        # Placeholder for category evaluation
        # Would need to modify dataset to return category information
        # and implement category-specific metrics computation

        return category_metrics

    def measure_performance(self) -> Dict[str, float]:
        """Measure detailed performance metrics"""
        if not self.args.measure_latency:
            return {}

        self.logger.info("Measuring performance metrics...")

        # Warmup
        for _ in range(self.args.num_warmup):
            batch = next(iter(self.data_loader))
            images = batch['image'].to(self.device)
            with torch.no_grad():
                _ = self.model(images=images, target_lanes=None, training=False)

        # Measure latency
        times = []
        for _ in range(self.args.num_iterations):
            batch = next(iter(self.data_loader))
            images = batch['image'].to(self.device)

            start_time = time.time()
            with torch.no_grad():
                _ = self.model(images=images, target_lanes=None, training=False)
            end_time = time.time()

            times.append(end_time - start_time)

        performance_metrics = {
            'mean_latency_ms': np.mean(times) * 1000,
            'std_latency_ms': np.std(times) * 1000,
            'min_latency_ms': np.min(times) * 1000,
            'max_latency_ms': np.max(times) * 1000,
            'p50_latency_ms': np.percentile(times, 50) * 1000,
            'p95_latency_ms': np.percentile(times, 95) * 1000,
            'p99_latency_ms': np.percentile(times, 99) * 1000,
            'fps': 1.0 / np.mean(times)
        }

        return performance_metrics

    def save_results(self, results: Dict):
        """Save evaluation results"""
        results_path = os.path.join(self.args.output_dir, 'evaluation_results.json')

        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        json_results = {}
        for key, value in results.items():
            json_results[key] = convert_numpy(value)

        with open(results_path, 'w') as f:
            json.dump(json_results, f, indent=2)

        self.logger.info(f"Results saved to {results_path}")

        # Save detailed results as text file
        results_text_path = os.path.join(self.args.output_dir, 'evaluation_results.txt')
        with open(results_text_path, 'w') as f:
            f.write("LaneLM++ Evaluation Results\n")
            f.write("=" * 50 + "\n\n")

            f.write(f"Dataset: {self.args.dataset}\n")
            f.write(f"Split: {self.args.split}\n")
            f.write(f"Model: {self.args.checkpoint}\n\n")

            for key, value in results.items():
                if isinstance(value, dict):
                    f.write(f"{key}:\n")
                    for sub_key, sub_value in value.items():
                        f.write(f"  {sub_key}: {sub_value:.4f}\n")
                else:
                    f.write(f"{key}: {value:.4f}\n")
                f.write("\n")

    def evaluate(self) -> Dict:
        """Main evaluation function"""
        self.logger.info("Starting evaluation...")

        results = {}

        # Standard evaluation
        standard_metrics = self.evaluate_standard()
        results['standard'] = standard_metrics

        # Prompt-based evaluation
        if self.args.eval_prompts:
            prompt_metrics = self.evaluate_prompts()
            results['prompts'] = prompt_metrics

        # Category-wise evaluation
        if self.args.detailed_metrics:
            category_metrics = self.evaluate_categories()
            if category_metrics:
                results['categories'] = category_metrics

        # Performance metrics
        if self.args.measure_latency:
            performance_metrics = self.measure_performance()
            results['performance'] = performance_metrics

        # Log summary
        self.logger.info("Evaluation Summary:")
        self.logger.info(f"Standard F1: {standard_metrics.get('f1_score', 0):.4f}")
        if 'prompts' in results:
            for prompt_type, metrics in results['prompts'].items():
                self.logger.info(f"{prompt_type} F1: {metrics.get('f1_score', 0):.4f}")

        # Save results
        self.save_results(results)

        return results

def main():
    """Main evaluation function"""
    args = parse_args()

    # Initialize config
    config = Config()

    # Create evaluator and run evaluation
    evaluator = LaneLMPPEvaluator(config, args)
    results = evaluator.evaluate()

    return results

if __name__ == '__main__':
    main()