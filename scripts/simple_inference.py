#!/usr/bin/env python3
"""
Basit LaneLM++ Inference Test
"""

import torch
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP

def test_inference():
    """Basit inference testi"""
    print("LaneLM++ Simple Inference Test")
    print("=" * 40)

    try:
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

        # Synthetic test image oluştur
        batch_size = 1
        test_image = torch.randn(batch_size, 3, 590, 1640).to(device)

        print(f"[OK] Test image created: {test_image.shape}")

        # Inference yap
        with torch.no_grad():
            output = model(
                images=test_image,
                target_lanes=None,
                training=False
            )

        print(f"[OK] Inference completed")
        print(f"Output keys: {list(output.keys())}")

        # Sonuçları analiz et
        pred_lanes = output.get('pred_lanes', [])
        print(f"Detected {len(pred_lanes)} lanes")

        for i, lane in enumerate(pred_lanes[:3]):  # İlk 3 şeridi göster
            print(f"  Lane {i}: {len(lane)} points")
            if lane:
                print(f"    First point: {lane[0]}")
                print(f"    Last point: {lane[-1]}")

        print("\n[OK] Inference test successful!")
        return True

    except Exception as e:
        print(f"[X] Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_inference()
    exit(0 if success else 1)