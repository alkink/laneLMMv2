#!/usr/bin/env python3
"""
Gerçek CULane Test Görüntüsü Üzerinde Inference Testi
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

def load_ground_truth(label_path):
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

def test_real_image():
    """Gerçek görüntü üzerinde inference testi"""
    print("LaneLM++ Real Image Inference Test")
    print("=" * 50)

    try:
        # Test görüntüsü yolu
        image_path = "C:/Users/alkin/Documents/projects/lanedetection/CULane/driver_100_30frame/05251517_0433.MP4/00930.jpg"
        label_path = "C:/Users/alkin/Documents/projects/lanedetection/CULane/driver_100_30frame/05251517_0433.MP4/00930.lines.txt"

        if not os.path.exists(image_path):
            print(f"[X] Image not found: {image_path}")
            return False

        # Model yükle
        model_path = "best_model.pth"
        if not os.path.exists(model_path):
            print(f"[X] Model not found: {model_path}")
            return False

        # Config ayarları
        config = Config()
        config.NBINS = 100
        config.MAX_LENGTH = 30
        config.DECODER_LAYERS = 4

        # Modeli yükle
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")

        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        model = LaneLMPP(config).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        print(f"[OK] Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")

        # Görüntüyü yükle ve ön işle
        image = cv2.imread(image_path)
        if image is None:
            print(f"[X] Could not load image: {image_path}")
            return False

        print(f"[OK] Image loaded: {image.shape}")

        # Görüntüyü model için hazırla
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

        # Ground truth yükle
        gt_lanes = load_ground_truth(label_path)
        print(f"[OK] Ground truth loaded: {len(gt_lanes)} lanes")

        # Inference yap
        with torch.no_grad():
            output = model(
                images=image_tensor,
                target_lanes=None,
                training=False
            )

        print(f"[OK] Inference completed")

        # Sonuçları işle
        pred_lanes = output.get('pred_lanes', [])
        print(f"Predicted {len(pred_lanes)} lanes")

        # Sonuçları karşılaştır
        print("\n" + "=" * 50)
        print("RESULTS COMPARISON")
        print("=" * 50)

        print(f"\nGround Truth Lanes: {len(gt_lanes)}")
        for i, lane in enumerate(gt_lanes):
            print(f"  GT Lane {i}: {len(lane)} points")
            if lane:
                print(f"    First: ({lane[0][0]:.1f}, {lane[0][1]:.1f})")
                print(f"    Last: ({lane[-1][0]:.1f}, {lane[-1][1]:.1f})")

        print(f"\nPredicted Lanes: {len(pred_lanes)}")
        for i, lane in enumerate(pred_lanes):
            print(f"  Pred Lane {i}: {len(lane)} points")
            if lane:
                print(f"    First: ({lane[0][0]:.2f}, {lane[0][1]:.2f})")
                print(f"    Last: ({lane[-1][0]:.2f}, {lane[-1][1]:.2f})")

        # Basit performans metrikleri
        print(f"\n" + "=" * 50)
        print("PERFORMANCE METRICS")
        print("=" * 50)

        # Lane sayısı karşılaştırması
        gt_count = len(gt_lanes)
        pred_count = len(pred_lanes)

        print(f"Ground Truth Count: {gt_count}")
        print(f"Predicted Count: {pred_count}")
        print(f"Count Accuracy: {max(0, 1 - abs(gt_count - pred_count) / max(gt_count, 1)):.3f}")

        # Koordinat ölçeğini ayarla (pred koordinatlar 0-1 aralığında)
        if pred_lanes and len(pred_lanes[0]) > 0:
            # İlk tahmin edilen şeridi görüntü koordinatlarına çevir
            scaled_pred_lane = []
            for point in pred_lanes[0]:
                x = float(point[0]) * 1640  # img_width
                y = float(point[1]) * 590   # img_height
                scaled_pred_lane.append((x, y))

            print(f"\nScaled Prediction:")
            print(f"  First: ({scaled_pred_lane[0][0]:.1f}, {scaled_pred_lane[0][1]:.1f})")
            if len(scaled_pred_lane) > 1:
                print(f"  Last: ({scaled_pred_lane[-1][0]:.1f}, {scaled_pred_lane[-1][1]:.1f})")

        print(f"\n[OK] Real image test completed successfully!")
        return True

    except Exception as e:
        print(f"[X] Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_real_image()
    exit(0 if success else 1)