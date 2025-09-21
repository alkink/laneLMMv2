#!/usr/bin/env python3
"""
LaneLM++ Tahmin Sonuçlarını Görselleştirme
"""

import torch
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os
import time

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP

class LaneVisualizer:
    """Şerit tahminlerini görselleştirme sınıfı"""

    def __init__(self, model_path: str):
        """
        Args:
            model_path: Eğitilmiş model yolu
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = Config()
        self.config.NBINS = 100
        self.config.MAX_LENGTH = 30
        self.config.DECODER_LAYERS = 4

        # Modeli yükle
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        self.model = LaneLMPP(self.config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"[OK] Model loaded for visualization")

    def load_image(self, image_path: str) -> torch.Tensor:
        """Görüntüyü yükle ve ön işle"""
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
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        return image_tensor, image_rgb

    def predict_lanes(self, image_tensor: torch.Tensor) -> list:
        """Şerit tahmini yap"""
        with torch.no_grad():
            output = self.model(
                images=image_tensor,
                target_lanes=None,
                training=False
            )

        pred_lanes = output.get('pred_lanes', [])
        return pred_lanes

    def draw_lanes(self, image: np.ndarray, lanes: list, color: tuple = (0, 255, 0), thickness: int = 3) -> np.ndarray:
        """
        Görüntü üzerine şeritleri çiz

        Args:
            image: RGB formatında görüntü
            lanes: Şerit listesi
            color: Çizgi rengi (BGR formatı)
            thickness: Çizgi kalınlığı

        Returns:
            Şeritler çizilmiş görüntü
        """
        result_image = image.copy()

        for lane in lanes:
            if len(lane) < 2:
                continue

            # Normalized koordinatları piksel koordinatlarına çevir
            points = []
            for point in lane:
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    x = float(point[0]) * 1640  # img_width
                    y = float(point[1]) * 590   # img_height
                    points.append((int(x), int(y)))

            if len(points) >= 2:
                # Şeriti çiz
                for i in range(len(points) - 1):
                    pt1 = points[i]
                    pt2 = points[i + 1]
                    cv2.line(result_image, pt1, pt2, color, thickness)

                # Şerit başlangıç ve bitiş noktalarını çemberle işaretle
                if points:
                    cv2.circle(result_image, points[0], 8, color, -1)  # Başlangıç
                    cv2.circle(result_image, points[-1], 6, (255, 255, 255), -1)  # Bitiş

        return result_image

    def create_comparison_visualization(self, image_path: str, save_path: str = None):
        """
        Karşılaştırma görselleştirmesi oluştur

        Args:
            image_path: Görüntü yolu
            save_path: Kaydetme yolu (opsiyonel)
        """
        try:
            # Görüntüyü yükle
            image_tensor, original_image = self.load_image(image_path)

            # Tahmin yap
            pred_lanes = self.predict_lanes(image_tensor)

            # Sonuçları çiz
            result_image = self.draw_lanes(original_image, pred_lanes)

            # Görselleştirme oluştur
            fig, axes = plt.subplots(1, 3, figsize=(20, 6))
            fig.suptitle('LaneLM++ Detection Results', fontsize=16)

            # Orijinal görüntü
            axes[0].imshow(original_image)
            axes[0].set_title('Original Image')
            axes[0].axis('off')

            # Tahmin sonuçları
            axes[1].imshow(result_image)
            axes[1].set_title(f'Predicted Lanes ({len(pred_lanes)} lanes)')
            axes[1].axis('off')

            # Detaylı analiz
            axes[2].imshow(result_image)
            axes[2].set_title('Detection Details')
            axes[2].axis('off')

            # Şerit bilgilerini ekle
            info_text = f"Detected Lanes: {len(pred_lanes)}\n"
            for i, lane in enumerate(pred_lanes):
                info_text += f"Lane {i}: {len(lane)} points\n"
                if lane:
                    info_text += f"  Start: ({lane[0][0]:.2f}, {lane[0][1]:.2f})\n"

            axes[2].text(0.02, 0.98, info_text, transform=axes[2].transAxes,
                       fontsize=10, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"[OK] Visualization saved to: {save_path}")
            else:
                # Default save path
                default_path = f"visualization_result_{int(time.time())}.png"
                plt.savefig(default_path, dpi=150, bbox_inches='tight')
                print(f"[OK] Visualization saved to: {default_path}")

            plt.close()

            return True

        except Exception as e:
            print(f"[X] Visualization failed: {e}")
            return False

    def batch_visualize(self, image_paths: list, output_dir: str = "visualization_results"):
        """
        Birden fazla görüntü üzerinde görselleştirme yap

        Args:
            image_paths: Görüntü yolları listesi
            output_dir: Çıktı dizini
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        print(f"Processing {len(image_paths)} images...")

        for i, image_path in enumerate(image_paths):
            print(f"Processing image {i+1}/{len(image_paths)}: {Path(image_path).name}")

            save_path = output_path / f"result_{i+1}.png"
            self.create_comparison_visualization(image_path, str(save_path))

        print(f"[OK] Batch visualization completed")
        print(f"Results saved to: {output_path}")

def main():
    """Ana görselleştirme fonksiyonu"""
    print("LaneLM++ Visualization")
    print("=" * 40)

    try:
        # Model yolu
        model_path = "simple_best_model.pth"
        if not os.path.exists(model_path):
            print(f"[X] Model not found: {model_path}")
            return False

        # Visualizer oluştur
        visualizer = LaneVisualizer(model_path)

        # Test görüntüleri bul
        test_images = []
        test_dir = "C:/Users/alkin/Documents/projects/lanedetection/CULane/driver_100_30frame/05251517_0433.MP4"

        if os.path.exists(test_dir):
            images = [f for f in os.listdir(test_dir) if f.endswith('.jpg')]
            # Her 30. görüntüyü al (farklı sahneler için)
            test_images = [os.path.join(test_dir, images[i]) for i in range(0, len(images), 30)]

        if not test_images:
            print("[!] No test images found")
            return False

        print(f"Found {len(test_images)} test images")

        # İlk birkaç görüntüyü görselleştir
        num_images_to_process = min(3, len(test_images))
        for i in range(num_images_to_process):
            image_path = test_images[i]
            print(f"\nProcessing image {i+1}/{num_images_to_process}: {Path(image_path).name}")

            save_path = f"visualization_result_{i+1}.png"
            success = visualizer.create_comparison_visualization(image_path, save_path)

            if success:
                print(f"[OK] Visualization saved: {save_path}")

        print(f"\n{'='*40}")
        print("VISUALIZATION COMPLETED!")
        print(f"{'='*40}")

        return True

    except Exception as e:
        print(f"[X] Visualization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)