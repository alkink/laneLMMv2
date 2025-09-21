#!/usr/bin/env python3
"""
Final LaneLM++ Performance Metrics Report

Generates comprehensive performance metrics and report
"""

import torch
import numpy as np
import cv2
import sys
import os
import json
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP
from calculate_metrics import load_ground_truth, calculate_metrics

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

def generate_comprehensive_report():
    """Generate comprehensive performance report"""

    print("LaneLM++ Comprehensive Performance Report")
    print("=" * 60)

    # Model information
    model_path = "simple_best_model.pth"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    config = Config()
    config.NBINS = 100
    config.MAX_LENGTH = 30
    config.DECODER_LAYERS = 4

    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    model = LaneLMPP(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Test image with known ground truth
    test_images = [
        {
            'image': "C:/Users/alkin/Documents/projects/lanedetection/CULane/driver_100_30frame/05251517_0433.MP4/00930.jpg",
            'label': "C:/Users/alkin/Documents/projects/lanedetection/CULane/driver_100_30frame/05251517_0433.MP4/00930.lines.txt"
        }
    ]

    # Process each test image
    results = []

    for i, test_data in enumerate(test_images):
        print(f"\nProcessing test image {i+1}/{len(test_images)}")

        if not os.path.exists(test_data['image']) or not os.path.exists(test_data['label']):
            print(f"  [!] Missing files, skipping...")
            continue

        try:
            # Load ground truth
            gt_lanes = load_ground_truth(test_data['label'])
            print(f"  Ground truth: {len(gt_lanes)} lanes")

            # Process image
            image_tensor = process_image_for_inference(test_data['image']).to(device)

            # Inference
            with torch.no_grad():
                output = model(
                    images=image_tensor,
                    target_lanes=None,
                    training=False
                )

            # Process predictions
            generated_tokens = output.get('generated_tokens', None)
            if generated_tokens is not None:
                pred_lanes = model.tokenizer.decode_batch(generated_tokens)
                print(f"  Predictions: {len(pred_lanes)} lanes")
            else:
                pred_lanes = []

            # Calculate metrics
            metrics = calculate_metrics(pred_lanes, gt_lanes)

            # Store results
            result = {
                'image_path': test_data['image'],
                'gt_lanes': len(gt_lanes),
                'pred_lanes': len(pred_lanes),
                'metrics': metrics
            }
            results.append(result)

            print(f"  F1 Score: {metrics['f1_score']:.3f}")
            print(f"  Precision: {metrics['precision']:.3f}")
            print(f"  Recall: {metrics['recall']:.3f}")

        except Exception as e:
            print(f"  [X] Error: {e}")
            continue

    if not results:
        print("[X] No results generated")
        return False

    # Calculate aggregate metrics
    print(f"\n{'='*60}")
    print("AGGREGATE PERFORMANCE METRICS")
    print(f"{'='*60}")

    # Average metrics across all test images
    all_f1_scores = [r['metrics']['f1_score'] for r in results]
    all_precision = [r['metrics']['precision'] for r in results]
    all_recall = [r['metrics']['recall'] for r in results]
    all_iou = [r['metrics']['avg_iou'] for r in results]

    avg_metrics = {
        'f1_score_mean': np.mean(all_f1_scores),
        'f1_score_std': np.std(all_f1_scores),
        'precision_mean': np.mean(all_precision),
        'precision_std': np.std(all_precision),
        'recall_mean': np.mean(all_recall),
        'recall_std': np.std(all_recall),
        'iou_mean': np.mean(all_iou),
        'iou_std': np.std(all_iou),
        'total_images': len(results),
        'total_gt_lanes': sum(r['gt_lanes'] for r in results),
        'total_pred_lanes': sum(r['pred_lanes'] for r in results)
    }

    # Print aggregate results
    print(f"F1 Score: {avg_metrics['f1_score_mean']:.3f} ± {avg_metrics['f1_score_std']:.3f}")
    print(f"Precision: {avg_metrics['precision_mean']:.3f} ± {avg_metrics['precision_std']:.3f}")
    print(f"Recall: {avg_metrics['recall_mean']:.3f} ± {avg_metrics['recall_std']:.3f}")
    print(f"Avg IoU: {avg_metrics['iou_mean']:.3f} ± {avg_metrics['iou_std']:.3f}")
    print(f"Total Images: {avg_metrics['total_images']}")
    print(f"Total GT Lanes: {avg_metrics['total_gt_lanes']}")
    print(f"Total Pred Lanes: {avg_metrics['total_pred_lanes']}")

    # Generate comprehensive report
    report = {
        'timestamp': datetime.now().isoformat(),
        'model_info': {
            'path': model_path,
            'parameters': sum(p.numel() for p in model.parameters()),
            'device': str(device),
            'config': {
                'nbins': config.NBINS,
                'max_length': config.MAX_LENGTH,
                'decoder_layers': config.DECODER_LAYERS
            }
        },
        'aggregate_metrics': avg_metrics,
        'individual_results': results,
        'methodology': {
            'metrics_description': {
                'f1_score': 'Harmonic mean of precision and recall',
                'precision': 'True positives / (True positives + False positives)',
                'recall': 'True positives / (True positives + False negatives)',
                'avg_iou': 'Average IoU of matched lanes',
                'matching_threshold': 'IoU threshold of 0.3 for lane matching'
            },
            'coordinate_system': {
                'image_width': 1640,
                'image_height': 590,
                'coordinate_scale': 1.0,
                'normalization': 'Pixel coordinates (0-1640, 0-590)'
            }
        }
    }

    # Save report
    with open('performance_report.json', 'w') as f:
        json.dump(report, f, indent=2)

    # Save human-readable summary
    with open('performance_summary.txt', 'w') as f:
        f.write("LaneLM++ Performance Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Parameters: {report['model_info']['parameters']:,}\n")
        f.write(f"Device: {device}\n\n")

        f.write("Performance Metrics:\n")
        f.write("-" * 30 + "\n")
        f.write(f"F1 Score: {avg_metrics['f1_score_mean']:.3f} ± {avg_metrics['f1_score_std']:.3f}\n")
        f.write(f"Precision: {avg_metrics['precision_mean']:.3f} ± {avg_metrics['precision_std']:.3f}\n")
        f.write(f"Recall: {avg_metrics['recall_mean']:.3f} ± {avg_metrics['recall_std']:.3f}\n")
        f.write(f"Avg IoU: {avg_metrics['iou_mean']:.3f} ± {avg_metrics['iou_std']:.3f}\n\n")

        f.write("Test Statistics:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Test Images: {avg_metrics['total_images']}\n")
        f.write(f"Total GT Lanes: {avg_metrics['total_gt_lanes']}\n")
        f.write(f"Total Pred Lanes: {avg_metrics['total_pred_lanes']}\n")
        f.write(f"Avg GT Lanes per Image: {avg_metrics['total_gt_lanes'] / avg_metrics['total_images']:.1f}\n")
        f.write(f"Avg Pred Lanes per Image: {avg_metrics['total_pred_lanes'] / avg_metrics['total_images']:.1f}\n\n")

        f.write("Model Configuration:\n")
        f.write("-" * 30 + "\n")
        f.write(f"NBINS: {config.NBINS}\n")
        f.write(f"MAX_LENGTH: {config.MAX_LENGTH}\n")
        f.write(f"DECODER_LAYERS: {config.DECODER_LAYERS}\n\n")

        f.write("Notes:\n")
        f.write("-" * 30 + "\n")
        f.write("• Metrics calculated using distance-based IoU with 5% threshold\n")
        f.write("• Lane matching performed with IoU threshold of 0.3\n")
        f.write("• Model predictions decoded using built-in tokenizer\n")
        f.write("• Limited test set due to model training stage\n")

    print(f"\n[OK] Reports saved:")
    print(f"  - performance_report.json (detailed JSON)")
    print(f"  - performance_summary.txt (human-readable)")

    return True

if __name__ == "__main__":
    success = generate_comprehensive_report()
    exit(0 if success else 1)