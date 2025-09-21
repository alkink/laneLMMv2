#!/usr/bin/env python3
"""
Debug model forward pass
"""

import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.lanelmpp_model import LaneLMPP

def debug_model():
    """Debug model forward pass"""
    print("Debugging Model Forward Pass")
    print("=" * 40)

    try:
        # Setup config
        config = Config()
        config.NBINS = 100
        config.MAX_LENGTH = 20
        config.DECODER_LAYERS = 2
        config.HR_V2_ENABLED = False
        config.BATCH_SIZE = 2
        config.LANE_IOU_WEIGHT = 0.0  # Disable problematic losses
        config.ROW_CONSISTENCY_WEIGHT = 0.0

        # Create model
        device = torch.device('cpu')  # Force CPU for debugging
        print(f"Using device: {device}")

        model = LaneLMPP(config).to(device)
        print(f"[OK] Model created: {sum(p.numel() for p in model.parameters()):,} parameters")
        print(f"Tokenizer vocab size: {model.tokenizer.vocab_size}")

        # Test sample data
        batch_size = config.BATCH_SIZE
        images = torch.randn(batch_size, 3, 590, 1640).to(device)

        # Sample target lanes
        target_lanes = [
            [(0.3, 0.2), (0.4, 0.3), (0.5, 0.4), (0.6, 0.5)],
            [(0.1, 0.1), (0.2, 0.2), (0.3, 0.3)]
        ] * (batch_size // 2 + 1)  # Duplicate to match batch size
        target_lanes = target_lanes[:batch_size]

        print(f"Input images shape: {images.shape}")
        print(f"Target lanes: {len(target_lanes)}")

        # Test inference
        print("\nTesting inference...")
        model.eval()
        with torch.no_grad():
            output = model(
                images=images,
                target_lanes=target_lanes,
                training=False
            )

            print(f"[OK] Inference successful")
            print(f"Generated lanes: {len(output['pred_lanes'])}")
            print(f"Generated tokens shape: {output['generated_tokens'].shape}")
            print(f"Generated token range: [{output['generated_tokens'].min().item()}, {output['generated_tokens'].max().item()}]")

            # Validate tokens
            vocab_size = model.tokenizer.vocab_size
            tokens_valid = torch.all(output['generated_tokens'] >= 0) and torch.all(output['generated_tokens'] < vocab_size)
            print(f"Generated tokens valid: {tokens_valid}")

        # Test training
        print("\nTesting training...")
        model.train()
        try:
            output = model(
                images=images,
                target_lanes=target_lanes,
                training=True
            )

            print(f"[OK] Training forward pass successful")
            print(f"Loss keys: {list(output['losses'].keys())}")
            print(f"Total loss: {output['losses']['total_loss'].item():.4f}")

            return True

        except Exception as e:
            print(f"[X] Training failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    except Exception as e:
        print(f"[X] Model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = debug_model()
    exit(0 if success else 1)