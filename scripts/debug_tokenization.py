#!/usr/bin/env python3
"""
Debug tokenization issues
"""

import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from models.tokenizer.lane_tokenizer import LaneTokenizer

def debug_tokenization():
    """Debug tokenization process"""
    print("Debugging Tokenization Process")
    print("=" * 40)

    try:
        # Setup config
        config = Config()
        config.NBINS = 100  # Smaller for debugging
        config.MAX_LENGTH = 20

        # Create tokenizer
        tokenizer = LaneTokenizer(
            nbins=config.NBINS,
            img_width=1640,
            img_height=590,
            max_length=config.MAX_LENGTH,
            max_lanes=4
        )

        print(f"Vocabulary size: {tokenizer.vocab_size}")
        print(f"Special tokens: pad={tokenizer.pad_token}, eos={tokenizer.eos_token}, start={tokenizer.start_token}")

        # Test sample lanes
        sample_lanes = [
            [(0.3, 0.2), (0.4, 0.3), (0.5, 0.4), (0.6, 0.5)],  # Normal lane
            [(0.1, 0.1), (0.2, 0.2), (0.3, 0.3)],  # Short lane
        ]

        print(f"\nSample lanes: {len(sample_lanes)}")

        # Test tokenization
        for i, lane in enumerate(sample_lanes):
            print(f"\nLane {i+1}: {lane}")

            # Convert to tokens
            tokens = tokenizer.lane_to_tokens(lane)
            print(f"Tokens: {tokens}")

            # Validate tokens
            max_token = max(tokens)
            print(f"Max token: {max_token}, Vocab size: {tokenizer.vocab_size}")
            print(f"Tokens valid: {all(0 <= t < tokenizer.vocab_size for t in tokens)}")

        # Test batch processing
        print(f"\nTesting batch processing...")
        training_pairs = tokenizer.create_training_pairs(sample_lanes, prompt_prob=0.0)

        print(f"Input IDs shape: {training_pairs['input_ids'].shape}")
        print(f"Target IDs shape: {training_pairs['target_ids'].shape}")
        print(f"Input ID range: [{training_pairs['input_ids'].min().item()}, {training_pairs['input_ids'].max().item()}]")
        print(f"Target ID range: [{training_pairs['target_ids'].min().item()}, {training_pairs['target_ids'].max().item()}]")

        # Validate all tokens
        input_valid = torch.all(training_pairs['input_ids'] >= 0) and torch.all(training_pairs['input_ids'] < tokenizer.vocab_size)
        target_valid = torch.all(training_pairs['target_ids'] >= 0) and torch.all(training_pairs['target_ids'] < tokenizer.vocab_size)

        print(f"Input tokens valid: {input_valid}")
        print(f"Target tokens valid: {target_valid}")

        if input_valid and target_valid:
            print("[OK] Tokenization working correctly!")
            return True
        else:
            print("[X] Tokenization has issues!")
            return False

    except Exception as e:
        print(f"[X] Debug failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = debug_tokenization()
    exit(0 if success else 1)