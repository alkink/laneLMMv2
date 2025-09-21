"""
Tests for LaneTokenizer
"""

import pytest
import torch
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.tokenizer.lane_tokenizer import LaneTokenizer

class TestLaneTokenizer:
    """Test cases for LaneTokenizer"""

    def setup_method(self):
        """Setup test fixtures"""
        self.tokenizer = LaneTokenizer(
            nbins=100,
            img_width=800,
            img_height=600,
            max_length=20,
            max_lanes=4
        )

    def test_tokenizer_initialization(self):
        """Test tokenizer initialization"""
        assert self.tokenizer.nbins == 100
        assert self.tokenizer.vocab_size == 104  # nbins + 4 special tokens
        assert self.tokenizer.pad_token == 100
        assert self.tokenizer.eos_token == 101
        assert self.tokenizer.start_token == 102
        assert self.tokenizer.no_lane_token == 103

    def test_coord_to_token_conversion(self):
        """Test coordinate to token conversion"""
        # Test corner cases
        x, y = 0, 0
        x_token, y_token = self.tokenizer.coord_to_token(x, y)
        assert 0 <= x_token < self.tokenizer.nbins
        assert 0 <= y_token < self.tokenizer.max_length

        # Test maximum values
        x, y = 800, 600
        x_token, y_token = self.tokenizer.coord_to_token(x, y)
        assert x_token == self.tokenizer.nbins - 1
        assert y_token == self.tokenizer.max_length - 1

        # Test middle values
        x, y = 400, 300
        x_token, y_token = self.tokenizer.coord_to_token(x, y)
        assert x_token == 50  # 400/800 * 100
        assert y_token == 10  # 300/600 * 20

    def test_token_to_coord_conversion(self):
        """Test token to coordinate conversion"""
        # Test conversion round trip
        x, y = 400, 300
        x_token, y_token = self.tokenizer.coord_to_token(x, y)
        x_recovered, y_recovered = self.tokenizer.token_to_coord(x_token, y_token)

        # Allow for quantization error
        assert abs(x - x_recovered) < 8.1  # img_width / nbins
        assert abs(y - y_recovered) < 30.1  # img_height / max_length

    def test_lane_to_tokens(self):
        """Test lane to token sequence conversion"""
        lane = [(100, 200), (300, 400), (500, 600)]
        tokens = self.tokenizer.lane_to_tokens(lane)

        assert tokens[0] == self.tokenizer.start_token
        assert tokens[-1] == self.tokenizer.eos_token
        assert len(tokens) == len(lane) * 2 + 2  # start + x,y pairs + eos

        # Verify token pairs
        for i in range(1, len(tokens) - 1, 2):
            assert tokens[i] < self.tokenizer.nbins  # x token
            assert tokens[i + 1] < self.tokenizer.max_length  # y token

    def test_tokens_to_lane(self):
        """Test token sequence to lane conversion"""
        tokens = [self.tokenizer.start_token, 25, 10, 50, 15, self.tokenizer.eos_token]
        lane = self.tokenizer.tokens_to_lane(tokens)

        assert len(lane) == 2
        assert len(lane[0]) == 2  # (x, y) pair
        assert len(lane[1]) == 2  # (x, y) pair

    def test_encode_decode_batch(self):
        """Test batch encoding and decoding"""
        lanes = [
            [(100, 200), (300, 400), (500, 600)],
            [(200, 300), (400, 500)]
        ]

        # Encode
        encoded = self.tokenizer.encode_batch(lanes)
        assert 'input_ids' in encoded
        assert 'attention_mask' in encoded
        assert 'lane_lengths' in encoded

        assert encoded['input_ids'].shape[0] == len(lanes)
        assert encoded['attention_mask'].shape == encoded['input_ids'].shape

        # Decode
        decoded_lanes = self.tokenizer.decode_batch(
            encoded['input_ids'],
            encoded['attention_mask']
        )

        assert len(decoded_lanes) == len(lanes)

    def test_keypoint_prompt_generation(self):
        """Test keypoint prompt generation"""
        lane = [(100, 200), (300, 400), (500, 600), (700, 800)]

        # Test 2-keypoint prompt
        prompt_2kp = self.tokenizer.create_keypoint_prompt(lane, 2)
        assert len(prompt_2kp) == 4  # 2 keypoints * 2 coordinates

        # Test 4-keypoint prompt
        prompt_4kp = self.tokenizer.create_keypoint_prompt(lane, 4)
        assert len(prompt_4kp) == 8  # 4 keypoints * 2 coordinates

        # Test empty lane
        empty_prompt = self.tokenizer.create_keypoint_prompt([], 2)
        assert len(empty_prompt) == 0

    def test_add_keypoint_prompts(self):
        """Test adding keypoint prompts to sequences"""
        batch_size = 2
        seq_len = 10
        input_ids = torch.randint(0, self.tokenizer.vocab_size, (batch_size, seq_len))

        prompt_tokens_list = [[10, 20], []]  # First sample has prompts, second doesn't

        result = self.tokenizer.add_keypoint_prompts(input_ids, prompt_tokens_list)

        assert result.shape[0] == batch_size
        assert result.shape[1] >= seq_len  # Should be longer or equal

        # Verify first sample has prompts added
        assert torch.equal(result[0, 1:3], torch.tensor([10, 20]))
        assert result[0, 0] == self.tokenizer.start_token  # Should preserve start token

    def test_cmd_token(self):
        """Test command token generation"""
        cmd_token = self.tokenizer.get_cmd_token('no_lane')
        assert cmd_token == self.tokenizer.no_lane_token

        cmd_token = self.tokenizer.get_cmd_token('unknown')
        assert cmd_token == self.tokenizer.no_lane_token  # Should default to no_lane

    def test_training_pairs_creation(self):
        """Test training pairs with mixed prompting"""
        lanes = [
            [(100, 200), (300, 400)],
            [(200, 300), (400, 500), (600, 700)]
        ]

        # Create training pairs
        training_data = self.tokenizer.create_training_pairs(
            lanes,
            prompt_prob=1.0,  # Always use prompts
            kp_distribution=[0.0, 1.0, 0.0]  # Always use 2-kp
        )

        assert 'input_ids' in training_data
        assert 'attention_mask' in training_data
        assert 'target_ids' in training_data
        assert 'target_mask' in training_data
        assert 'prompt_types' in training_data

        assert len(training_data['prompt_types']) == len(lanes)
        assert all(pt == 2 for pt in training_data['prompt_types'])  # All should be 2-kp

    def test_special_tokens_handling(self):
        """Test handling of special tokens"""
        # Test with sequence containing special tokens
        tokens = [self.tokenizer.start_token, 10, 20, self.tokenizer.eos_token]
        lane = self.tokenizer.tokens_to_lane(tokens)

        # Should properly handle special tokens
        assert len(lane) == 1
        assert len(lane[0]) == 2

    def test_empty_sequences(self):
        """Test handling of empty sequences"""
        # Test encoding empty lanes
        empty_lanes = [[]]
        encoded = self.tokenizer.encode_batch(empty_lanes)

        assert encoded['input_ids'].shape[0] == 1
        # Should at least have start and eos tokens
        assert encoded['lane_lengths'][0] >= 2

    def test_max_length_handling(self):
        """Test handling of maximum length constraints"""
        # Create a very long lane
        long_lane = [(i * 10, i * 10) for i in range(100)]  # 100 points

        tokens = self.tokenizer.lane_to_tokens(long_lane)

        # Should be truncated to max_length * 2 + 2
        expected_max_len = self.tokenizer.max_length * 2 + 2
        assert len(tokens) <= expected_max_len

    @pytest.mark.parametrize("nbins", [50, 100, 200])
    def test_different_nbins(self, nbins):
        """Test tokenizer with different nbins values"""
        tokenizer = LaneTokenizer(nbins=nbins)
        assert tokenizer.nbins == nbins
        assert tokenizer.vocab_size == nbins + 4

        # Test coordinate conversion
        x, y = 400, 300
        x_token, y_token = tokenizer.coord_to_token(x, y)
        assert 0 <= x_token < nbins

    def test_image_size_handling(self):
        """Test tokenizer with different image sizes"""
        tokenizer = LaneTokenizer(img_width=1024, img_height=768)

        x, y = 512, 384  # Center of image
        x_token, y_token = tokenizer.coord_to_token(x, y)

        # Should map to approximately center of bins
        assert abs(x_token - tokenizer.nbins // 2) <= 1
        assert abs(y_token - tokenizer.max_length // 2) <= 1

if __name__ == '__main__':
    pytest.main([__file__])