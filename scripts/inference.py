#!/usr/bin/env python3
"""
LaneLM++ Model Inference Script

Test images üzerinde şerit tespiti yapar ve sonuçları görselleştirir.
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP
from data.transforms import get_transforms

class LaneLMPPredictor:
    """LaneLM++ için inference sınıfı"""

    def __init__(self, model_path: str, device: str = 'cuda'):
        """
        Args:
            model_path: Eğitilmiş model dosyası yolu
            device: 'cuda' veya 'cpu'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.config = Config()
        # Modelin eğitildiği config ayarlarını kullan
        self.config.NBINS = 100
        self.config.MAX_LENGTH = 30
        self.config.DECODER_LAYERS = 4
        self.config.IMG_WIDTH = 1640
        self.config.IMG_HEIGHT = 590
        self.model = None
        self.transform = get_transforms()

        print(f"Loading model from {model_path}")
        print(f"Using device: {self.device}")
        print(f"Config: NBINS={self.config.NBINS}, MAX_LENGTH={self.config.MAX_LENGTH}, DECODER_LAYERS={self.config.DECODER_LAYERS}")

        # Modeli yükle
        self._load_model(model_path)

    def _load_model(self, model_path: str):
        """Modeli checkpoint dosyasından yükle"""
        # PyTorch 2.6+ için weights_only=False kullan
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

        # Model oluştur
        self.model = LaneLMPP(self.config).to(self.device)

        # State dict yükle
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.eval()
        print(f"[OK] Model loaded successfully")
        print(f"[OK] Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        Görüntüyü model için ön işlemden geçir

        Args:
            image_path: Görüntü dosyası yolu

        Returns:
            Ön işlenmiş görüntü tensorü (1, 3, H, W)
        """
        # Görüntüyü oku
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        # BGR'dan RGB'ye çevir
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Boyutları kontrol et ve yeniden boyutlandır
        h, w = image.shape[:2]
        target_h, target_w = 590, 1640

        if h != target_h or w != target_w:
            image = cv2.resize(image, (target_w, target_h))

        # Normalize et
        image = image.astype(np.float32) / 255.0

        # ImageNet stats ile normalize et
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = (image - mean) / std

        # Tensor'e çevir ve channel değiştir
        image = torch.from_numpy(image).permute(2, 0, 1).float()

        # Batch dimension ekle
        image = image.unsqueeze(0)

        return image.to(self.device)

    def predict(self, image_path: str, use_prompts: bool = True) -> Dict:
        """
        Tek bir görüntü üzerinde şerit tespiti yap

        Args:
            image_path: Görüntü dosyası yolu
            use_prompts: Keypoint prompt kullan

        Returns:
            Tahmin sonuçları dict
        """
        # Görüntüyü ön işle
        image_tensor = self.preprocess_image(image_path)

        # Model inference
        with torch.no_grad():
            # Sadece görüntü ile tahmin yap (training=False)
            output = self.model(
                images=image_tensor,
                target_lanes=None,  # Ground truth yok
                training=False
            )

        # Sonuçları işle
        pred_lanes = output.get('pred_lanes', [])
        pred_tokens = output.get('pred_tokens', None)

        # Koordinatları normalize et (0-1 aralığına)
        processed_lanes = []
        for lane in pred_lanes:
            if lane and len(lane) > 0:
                # Lane koordinatlarını normalize et
                normalized_lane = []
                for point in lane:
                    if isinstance(point, (list, tuple)) and len(point) >= 2:
                        x, y = float(point[0]), float(point[1])
                        # Image koordinatlarına çevir
                        img_x = x * 1640  # img_width
                        img_y = y * 590   # img_height
                        normalized_lane.append((img_x, img_y))
                if normalized_lane:
                    processed_lanes.append(normalized_lane)

        return {
            'pred_lanes': processed_lanes,
            'pred_tokens': pred_tokens,
            'image_tensor': image_tensor,
            'raw_output': output
        }

    def visualize_prediction(self, image_path: str, predictions: Dict, save_path: Optional[str] = None):
        """
        Tahmin sonuçlarını görselleştir

        Args:
            image_path: Orijinal görüntü yolu
            predictions: predict() fonksiyonundan dönen sonuçlar
            save_path: Kaydetme yolu (opsiyonel)
        """
        # Orijinal görüntüyü oku
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        # Boyutları kontrol et
        h, w = image.shape[:2]
        target_h, target_w = 590, 1640

        if h != target_h or w != target_w:
            image = cv2.resize(image, (target_w, target_h))

        # Tahmin edilen şeritleri çiz
        pred_lanes = predictions['pred_lanes']
        colors = [
            (0, 255, 0),    # Yeşil
            (255, 0, 0),    # Kırmızı
            (0, 0, 255),    # Mavi
            (255, 255, 0),  # Sarı
            (255, 0, 255),  # Magenta
        ]

        for i, lane in enumerate(pred_lanes):
            if len(lane) > 1:
                color = colors[i % len(colors)]
                # Şerit noktalarını çiz
                for j in range(len(lane) - 1):
                    pt1 = (int(lane[j][0]), int(lane[j][1]))
                    pt2 = (int(lane[j + 1][0]), int(lane[j + 1][1]))
                    cv2.line(image, pt1, pt2, color, 3)

                # Şerit başlangıç noktalarını çemberle işaretle
                if lane:
                    center = (int(lane[0][0]), int(lane[0][1]))
                    cv2.circle(image, center, 5, color, -1)

        # Görüntüyü göster
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title(f"Lane Detection - {len(pred_lanes)} lanes detected")
        plt.axis('off')

        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            print(f"[OK] Visualization saved to: {save_path}")

        plt.show()

def main():
    """Ana inference fonksiyonu"""
    print("LaneLM++ Model Inference")
    print("=" * 50)

    try:
        # Model yolu
        model_path = "best_model.pth"
        if not os.path.exists(model_path):
            print(f"[X] Model file not found: {model_path}")
            return False

        # Predictor oluştur
        predictor = LaneLMPPredictor(model_path, device='cuda')

        # Test görüntüleri bul
        test_images = []
        culane_root = "C:/Users/alkin/Documents/projects/lanedetection/CULane"

        # Test setinden örnek görüntüler bul
        test_list_path = os.path.join(culane_root, "list", "test.txt")
        if os.path.exists(test_list_path):
            with open(test_list_path, 'r') as f:
                lines = f.readlines()
                for line in lines[:5]:  # İlk 5 test görüntüsü
                    line = line.strip()
                    if line:
                        image_path = os.path.join(culane_root, line)
                        if os.path.exists(image_path):
                            test_images.append(image_path)

        if not test_images:
            print("[!] No test images found, trying to find images in dataset...")
            # Manuel olarak test görüntüleri bul
            driver_dirs = [
                "driver_37_30frame",
                "driver_161_90frame"
            ]

            for driver_dir in driver_dirs:
                driver_path = os.path.join(culane_root, driver_dir)
                if os.path.exists(driver_path):
                    for video_dir in os.listdir(driver_path)[:2]:  # İlk 2 video
                        video_path = os.path.join(driver_path, video_dir)
                        if os.path.isdir(video_path):
                            images = [f for f in os.listdir(video_path) if f.endswith('.jpg')]
                            if images:
                                test_images.append(os.path.join(video_path, images[0]))
                                break

        print(f"Found {len(test_images)} test images")

        # Her görüntü için tahmin yap
        results_dir = "inference_results"
        os.makedirs(results_dir, exist_ok=True)

        for i, image_path in enumerate(test_images):
            print(f"\nProcessing image {i+1}/{len(test_images)}: {os.path.basename(image_path)}")

            try:
                # Tahmin yap
                predictions = predictor.predict(image_path, use_prompts=True)

                # Sonuçları yazdır
                pred_lanes = predictions['pred_lanes']
                print(f"  Detected {len(pred_lanes)} lanes")

                # Görselleştir
                save_path = os.path.join(results_dir, f"result_{i+1}.png")
                predictor.visualize_prediction(image_path, predictions, save_path)

                print(f"  [OK] Result saved to: {save_path}")

            except Exception as e:
                print(f"  [X] Error processing image: {e}")
                continue

        print(f"\n{'='*50}")
        print("INFERENCE COMPLETED!")
        print(f"{'='*50}")
        print(f"Processed {len(test_images)} images")
        print(f"Results saved to: {results_dir}")

        return True

    except Exception as e:
        print(f"[X] Inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)