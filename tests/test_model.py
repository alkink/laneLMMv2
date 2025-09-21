"""
Tests for LaneLM++ model components
"""

import pytest
import torch
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.lanelmpp_model import LaneLMPP
from configs.config import Config

class TestLaneLMPP:
    """Test cases for LaneLMPP model"""

    def setup_method(self):
        """Setup test fixtures"""
        self.config = Config()
        self.config.DECODER_LAYERS = 2  # Use fewer layers for testing
        self.config.NBINS = 100  # Use smaller vocab for testing
        self.config.MAX_LANES = 2
        self.config.MAX_LENGTH = 10

        self.model = LaneLMPP(self.config)
        self.batch_size = 2
        self.img_height = 590
        self.img_width = 1640

    def test_model_initialization(self):
        """Test model initialization"""
        assert self.model is not None
        assert hasattr(self.model, 'visual_encoder')
        assert hasattr(self.model, 'decoder')
        assert hasattr(self.model, 'tokenizer')

        # Check tokenizer properties
        assert self.model.tokenizer.nbins == self.config.NBINS
        assert self.model.tokenizer.max_length == self.config.MAX_LENGTH

    def test_forward_pass_training(self):
        """Test forward pass in training mode"""
        # Create dummy input
        images = torch.randn(self.batch_size, 3, self.img_height, self.img_width)
        target_lanes = [
            [[(0.1, 0.1), (0.5, 0.5), (0.9, 0.9)]],
            [[(0.2, 0.2), (0.8, 0.8)]]
        ]

        # Forward pass
        output = self.model(
            images=images,
            target_lanes=target_lanes,
            training=True
        )

        # Check output structure
        assert 'losses' in output
        assert 'logits' in output
        assert 'pred_lanes' in output
        assert 'prompt_types' in output

        # Check loss components
        losses = output['losses']
        assert 'total_loss' in losses
        assert 'ce_loss' in losses
        assert torch.is_tensor(losses['total_loss'])
        assert losses['total_loss'].item() >= 0

        # Check logits shape
        logits = output['logits']
        expected_seq_len = self.config.MAX_LENGTH * 2 + 2  # x,y pairs + start + eos
        assert logits.shape == (self.batch_size, expected_seq_len, self.model.tokenizer.vocab_size)

    def test_forward_pass_inference(self):
        """Test forward pass in inference mode"""
        # Create dummy input
        images = torch.randn(self.batch_size, 3, self.img_height, self.img_width)

        # Forward pass
        output = self.model(
            images=images,
            target_lanes=None,
            training=False
        )

        # Check output structure
        assert 'generated_tokens' in output
        assert 'pred_lanes' in output
        assert 'cache' in output

        # Check generated tokens shape
        tokens = output['generated_tokens']
        assert tokens.shape[0] == self.batch_size
        assert tokens.shape[1] <= self.config.MAX_LENGTH * 2 + 2  # Should not exceed max length

    def test_prompt_generation(self):
        """Test prompt-based generation"""
        # Create dummy input
        images = torch.randn(self.batch_size, 3, self.img_height, self.img_width)
        keypoints = [
            [(0.1, 0.1), (0.9, 0.9)],  # First image: start and end
            [(0.5, 0.5)]  # Second image: center only
        ]

        # Generate with prompts
        output = self.model.prompt_generation(
            images=images,
            keypoints=keypoints
        )

        # Check output
        assert 'generated_tokens' in output
        assert 'pred_lanes' in output

        tokens = output['generated_tokens']
        assert tokens.shape[0] == self.batch_size

    def test_model_parameters(self):
        """Test model parameters"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        assert total_params > 0
        assert trainable_params > 0

        # With frozen encoder, most parameters should be in decoder
        encoder_params = sum(p.numel() for p in self.model.visual_encoder.parameters())
        decoder_params = sum(p.numel() for p in self.model.decoder.parameters())

        print(f"Total params: {total_params:,}")
        print(f"Trainable params: {trainable_params:,}")
        print(f"Encoder params: {encoder_params:,}")
        print(f"Decoder params: {decoder_params:,}")

    def test_model_train_eval_modes(self):
        """Test model train/eval modes"""
        # Test train mode
        self.model.train()
        for param in self.model.visual_encoder.parameters():
            if self.config.ENCODER_FROZEN:
                assert not param.requires_grad
            else:
                assert param.requires_grad

        # Test eval mode
        self.model.eval()
        # Should handle eval mode properly

    def test_batch_processing(self):
        """Test processing different batch sizes"""
        for batch_size in [1, 2, 4]:
            images = torch.randn(batch_size, 3, self.img_height, self.img_width)
            target_lanes = [[(0.1, 0.1), (0.9, 0.9)]] * batch_size

            output = self.model(
                images=images,
                target_lanes=target_lanes,
                training=True
            )

            # Check that output shapes match batch size
            assert output['logits'].shape[0] == batch_size
            assert len(output['pred_lanes']) == batch_size

    def test_gradient_flow(self):
        """Test gradient flow during training"""
        images = torch.randn(self.batch_size, 3, self.img_height, self.img_width, requires_grad=True)
        target_lanes = [
            [[(0.1, 0.1), (0.9, 0.9)]],
            [[(0.2, 0.2), (0.8, 0.8)]]
        ]

        # Enable gradient computation
        for param in self.model.parameters():
            param.requires_grad_(True)

        # Forward pass
        output = self.model(
            images=images,
            target_lanes=target_lanes,
            training=True
        )

        # Backward pass
        loss = output['losses']['total_loss']
        loss.backward()

        # Check that some gradients exist
        has_gradients = any(param.grad is not None and torch.any(param.grad != 0)
                           for param in self.model.parameters())

        assert has_gradients, "No gradients found in model parameters"

    def test_visual_encoder_output(self):
        """Test visual encoder output"""
        images = torch.randn(1, 3, self.img_height, self.img_width)

        # Get visual features
        visual_features = self.model.visual_encoder(images)
        processed_features, visual_mask = self.model.visual_processor(visual_features)

        # Check feature shapes
        assert isinstance(visual_features, list)
        assert len(visual_features) > 0

        # Check processed features
        assert processed_features.shape[0] == 1  # batch size
        assert processed_features.shape[2] == self.config.DECODER_DIM  # feature dim
        assert visual_mask.shape == (1, processed_features.shape[1])

    def test_decoder_generation(self):
        """Test decoder generation capability"""
        batch_size = 1
        seq_len = 10
        vocab_size = self.model.tokenizer.vocab_size

        # Create dummy input tokens
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

        # Create dummy visual features
        visual_features = torch.randn(batch_size, 100, self.config.DECODER_DIM)
        visual_mask = torch.ones(batch_size, 100)

        # Generate from decoder
        generated_tokens, cache = self.model.decoder.generate(
            start_token=self.model.tokenizer.start_token,
            max_length=20,
            visual_features=visual_features,
            visual_mask=visual_mask
        )

        assert generated_tokens.shape[0] == batch_size
        assert generated_tokens.shape[1] <= 20
        assert isinstance(cache, list)

    def test_tokenizer_integration(self):
        """Test tokenizer integration with model"""
        # Create sample lanes
        lanes = [
            [(100, 200), (300, 400), (500, 600)],
            [(150, 250), (350, 450)]
        ]

        # Tokenize lanes
        training_data = self.model.tokenizer.create_training_pairs(
            lanes,
            prompt_prob=0.5,
            kp_distribution=[0.4, 0.3, 0.3]
        )

        assert 'input_ids' in training_data
        assert 'target_ids' in training_data

        # Check that tokens are within vocab range
        input_ids = training_data['input_ids']
        assert torch.all(input_ids >= 0)
        assert torch.all(input_ids < self.model.tokenizer.vocab_size)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_compatibility(self):
        """Test model compatibility with GPU"""
        device = torch.device('cuda')
        model = self.model.to(device)

        # Create dummy input on GPU
        images = torch.randn(self.batch_size, 3, self.img_height, self.img_width, device=device)
        target_lanes = [
            [[(0.1, 0.1), (0.9, 0.9)]],
            [[(0.2, 0.2), (0.8, 0.8)]]
        ]

        # Forward pass on GPU
        output = model(
            images=images,
            target_lanes=target_lanes,
            training=True
        )

        # Check that outputs are on GPU
        assert output['logits'].device.type == 'cuda'
        assert output['losses']['total_loss'].device.type == 'cuda'

    def test_model_with_different_configs(self):
        """Test model with different configuration parameters"""
        # Test with different decoder layers
        config = Config()
        config.DECODER_LAYERS = 4
        config.NBINS = 200
        config.MAX_LENGTH = 20

        model = LaneLMPP(config)

        images = torch.randn(1, 3, self.img_height, self.img_width)
        target_lanes = [[(0.1, 0.1), (0.9, 0.9)]]

        output = model(
            images=images,
            target_lanes=target_lanes,
            training=True
        )

        assert 'losses' in output
        assert output['logits'].shape[-1] == model.tokenizer.vocab_size

    def test_hr_v2_integration(self):
        """Test hallucination removal v2 integration"""
        if self.model.hr_v2 is None:
            pytest.skip("HR v2 not enabled")

        # Create some lane data with potential hallucinations
        lanes = [
            torch.tensor([[0.0, 0.0], [100.0, 100.0], [200.0, 200.0]]),
            torch.tensor([[0.0, 0.0], [50.0, 50.0], [500.0, 500.0]])  # Sudden jump
        ]
        uncertainties = [
            torch.randn(3, self.config.DECODER_DIM),
            torch.randn(3, self.config.DECODER_DIM)
        ]

        # Apply HR v2
        filtered_lanes = self.model.hr_v2(lanes, uncertainties)

        assert len(filtered_lanes) == 2
        assert all(isinstance(lane, torch.Tensor) for lane in filtered_lanes)

if __name__ == '__main__':
    pytest.main([__file__])