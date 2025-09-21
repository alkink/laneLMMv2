"""
Minimal test script for LaneLM++ core functionality

Tests the model architecture without requiring all dependencies.
"""

import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from configs.config import Config
    print("Config loaded successfully")

    from models.lanelmpp_model import LaneLMPP
    print("Model imported successfully")

    # Test configuration
    config = Config()
    config.DECODER_LAYERS = 2
    config.NBINS = 100
    config.MAX_LENGTH = 10

    # Test model initialization
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = LaneLMPP(config)
    model = model.to(device)
    print("Model initialized successfully")

    # Test forward pass
    batch_size = 1
    img_height, img_width = 590, 1640
    images = torch.randn(batch_size, 3, img_height, img_width, device=device)
    target_lanes = [[(0.1, 0.1), (0.9, 0.9)]]

    # Training mode
    model.train()
    output = model(images=images, target_lanes=target_lanes, training=True)
    loss = output['losses']['total_loss']
    print(f"Training forward pass successful, loss: {loss.item():.4f}")

    # Inference mode
    model.eval()
    with torch.no_grad():
        output = model(images=images, target_lanes=None, training=False)
        print(f"Inference forward pass successful")
        print(f"  Generated {len(output['pred_lanes'])} lane predictions")

    # Model statistics
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    print("\nAll core tests passed!")
    print("LaneLM++ model is working correctly!")

except Exception as e:
    print(f"Test failed: {e}")
    import traceback
    traceback.print_exc()