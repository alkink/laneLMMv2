"""
LaneLM++: Enhanced Promptable Lane Detection Model

Combines visual encoder, language decoder, tokenizer, and prompting system.
Supports 0/2/4-kp mixed training with HR v2 hallucination removal.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Union
import numpy as np

from .encoder.simple_encoder import SimpleVisualEncoder
from .decoder.opt_decoder import OPTDecoder
from .tokenizer.lane_tokenizer import LaneTokenizer
from .heads.losses import LaneLM_losses
from .heads.hallucination_removal_v2 import HallucinationRemovalV2
from configs.config import Config

class VisualFeatureProcessor(nn.Module):
    """Process visual features for cross-attention"""
    def __init__(self, feature_dim: int, output_dim: int):
        super().__init__()
        self.projection = nn.Conv2d(feature_dim, output_dim, 1, bias=False)
        self.norm = nn.LayerNorm(output_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, output_dim))

    def forward(self, visual_features: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process multi-scale visual features for cross-attention

        Args:
            visual_features: List of feature maps at different scales

        Returns:
            features: Flattened visual features (B, N, C)
            feature_mask: Feature mask (B, N)
        """
        batch_size = visual_features[0].shape[0]
        processed_features = []

        for feat in visual_features:
            # For simple encoder, feat is already (B, C)
            if len(feat.shape) == 2:
                # Add spatial dimensions for compatibility
                feat = feat.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)

            # Project to decoder dimension
            feat = self.projection(feat)  # (B, C, H, W)

            # Flatten spatial dimensions
            b, c, h, w = feat.shape
            feat_flat = feat.view(b, c, -1).transpose(1, 2)  # (B, H*W, C)
            processed_features.append(feat_flat)

        # Concatenate all features
        features = torch.cat(processed_features, dim=1)  # (B, N, C)

        # Add positional embedding
        features = features + self.pos_embed.unsqueeze(0).expand(batch_size, -1, -1)

        # Apply normalization
        features = self.norm(features)

        # Create mask (all features are valid)
        feature_mask = torch.ones(batch_size, features.shape[1], device=features.device)

        return features, feature_mask

class HallucinationRemovalV2(nn.Module):
    """HR v2: Slope/second-derivative based anomaly detection with MLP"""
    def __init__(self,
                 input_dim: int,
                 slope_threshold: float = 0.3,
                 derivative_threshold: float = 0.1,
                 hidden_dim: int = 128):
        super().__init__()
        self.slope_threshold = slope_threshold
        self.derivative_threshold = derivative_threshold

        # MLP for anomaly detection
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, lanes: List[torch.Tensor], uncertainties: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Remove hallucinated lanes using slope/derivative analysis

        Args:
            lanes: List of predicted lane tensors [(N, 2), ...]
            uncertainties: List of uncertainty scores for each point

        Returns:
            Filtered lanes
        """
        filtered_lanes = []

        for lane, uncertainty in zip(lanes, uncertainties):
            # Convert list to tensor if needed
            if isinstance(lane, list):
                if len(lane) == 0:
                    filtered_lanes.append(lane)
                    continue
                lane = torch.tensor(lane, dtype=torch.float32, device=next(self.parameters()).device)

            if lane.shape[0] < 3:
                filtered_lanes.append(lane)
                continue

            # Extract coordinates
            x_coords = lane[:, 0]
            y_coords = lane[:, 1]

            # Compute slopes and derivatives
            x_slopes = torch.abs(x_coords[1:] - x_coords[:-1])
            x_derivatives = torch.abs(x_slopes[1:] - x_slopes[:-1])

            # Check for anomalies
            slope_anomalies = x_slopes > self.slope_threshold
            derivative_anomalies = x_derivatives > self.derivative_threshold

            # Combine with MLP-based uncertainty
            lane_features = torch.cat([
                lane.unsqueeze(1).expand(-1, uncertainty.shape[1], -1),
                uncertainty.unsqueeze(-1)
            ], dim=-1)

            anomaly_scores = self.mlp(lane_features).squeeze(-1)
            mlp_anomalies = anomaly_scores > 0.5

            # Combined anomaly detection
            combined_anomalies = torch.zeros_like(x_coords, dtype=torch.bool)
            combined_anomalies[:-1] = torch.logical_or(combined_anomalies[:-1], slope_anomalies)
            combined_anomalies[1:-1] = torch.logical_or(combined_anomalies[1:-1], derivative_anomalies)
            combined_anomalies = torch.logical_or(combined_anomalies, mlp_anomalies)

            # Filter lanes (remove points with anomalies)
            if combined_anomalies.sum() > lane.shape[0] * 0.3:  # If too many anomalies
                # Split lane at anomaly points
                filtered_lane = self._split_lane_at_anomalies(lane, combined_anomalies)
            else:
                # Remove anomalous points
                filtered_lane = lane[torch.logical_not(combined_anomalies)]

            filtered_lanes.append(filtered_lane)

        return filtered_lanes

    def _split_lane_at_anomalies(self, lane: torch.Tensor, anomalies: torch.Tensor) -> torch.Tensor:
        """Split lane at anomaly points and return the longest segment"""
        if anomalies.sum() == 0:
            return lane

        # Find anomaly boundaries
        anomaly_indices = torch.where(anomalies)[0]
        segments = []

        start_idx = 0
        for anomaly_idx in anomaly_indices:
            if anomaly_idx > start_idx + 1:  # Segment with at least 2 points
                segments.append(lane[start_idx:anomaly_idx])
            start_idx = anomaly_idx + 1

        # Add final segment
        if start_idx < len(lane):
            segments.append(lane[start_idx:])

        # Return longest segment
        if segments:
            longest_segment = max(segments, key=lambda x: len(x))
            return longest_segment
        else:
            return lane[:anomaly_indices[0]] if len(anomaly_indices) > 0 else lane

class LaneLMPP(nn.Module):
    """LaneLM++: Enhanced Promptable Lane Detection Model"""
    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        # Visual encoder
        self.visual_encoder = SimpleVisualEncoder(
            output_dim=config.DECODER_DIM,
            frozen=config.ENCODER_FROZEN
        )

        # Visual feature processor
        self.visual_processor = VisualFeatureProcessor(
            feature_dim=config.DECODER_DIM,
            output_dim=config.DECODER_DIM
        )

        # Tokenizer
        self.tokenizer = LaneTokenizer(
            nbins=config.NBINS,
            img_width=config.DATASET_CONFIGS["CULane"]["img_width"],
            img_height=config.DATASET_CONFIGS["CULane"]["img_height"],
            max_length=config.MAX_LENGTH,
            max_lanes=config.MAX_LANES
        )

        # Language decoder
        self.decoder = OPTDecoder(
            vocab_size=self.tokenizer.vocab_size,
            embed_dim=config.DECODER_DIM,
            num_layers=config.DECODER_LAYERS,
            num_heads=config.DECODER_HEADS,
            cross_attention_layers=config.CROSS_ATTENTION_LAYERS
        )

        # Hallucination removal
        if config.HR_V2_ENABLED:
            self.hr_v2 = HallucinationRemovalV2(
                input_dim=config.DECODER_DIM,
                slope_threshold=config.HR_V2_SLOPE_THRESHOLD,
                derivative_threshold=config.HR_V2_DERIVATIVE_THRESHOLD
            )
        else:
            self.hr_v2 = None

        # Loss functions
        self.criterion = LaneLM_losses(
            ce_weight=config.CE_WEIGHT,
            lane_iou_weight=config.LANE_IOU_WEIGHT,
            row_consistency_weight=config.ROW_CONSISTENCY_WEIGHT,
            prompt_consistency_weight=0.2,  # Fixed for now
            pad_token=self.tokenizer.pad_token
        )

        # Inference cache
        self.kv_cache_enabled = config.USE_KV_CACHE
        self.level_cache_enabled = config.USE_LEVEL_CACHE

    def forward(self,
                images: torch.Tensor,
                target_lanes: Optional[List[List[Tuple[float, float]]]] = None,
                prompt_types: Optional[torch.Tensor] = None,
                training: bool = True) -> Dict[str, torch.Tensor]:
        """
        Forward pass

        Args:
            images: Input images (B, 3, H, W)
            target_lanes: Ground truth lanes for training
            prompt_types: Types of prompts for each example
            training: Whether in training mode

        Returns:
            Dictionary with outputs
        """
        batch_size = images.shape[0]
        device = images.device

        # Extract visual features
        visual_features = self.visual_encoder(images)

        # Process visual features for cross-attention
        visual_context, visual_mask = self.visual_processor(visual_features)

        # Tokenize target lanes if provided
        if target_lanes is not None and training:
            # Create training pairs with mixed prompting
            training_data = self.tokenizer.create_training_pairs(
                target_lanes,
                prompt_prob=self.config.MIXED_PROMPT_PROB,
                kp_distribution=self.config.KP_PROMPT_DISTRIBUTION
            )

            # Prepare prompt coordinates for consistency loss
            prompt_coords_list = []
            for lane, prompt_type in zip(target_lanes, training_data['prompt_types']):
                if prompt_type > 0:  # Has prompts
                    kp_count = prompt_type.item() if prompt_type is not None else 0
                    prompt_tokens = self.tokenizer.create_keypoint_prompt(lane, kp_count)
                    prompt_coords = []
                    for i in range(0, len(prompt_tokens), 2):
                        if i + 1 < len(prompt_tokens):
                            x, y = self.tokenizer.token_to_coord(prompt_tokens[i], prompt_tokens[i+1])
                            prompt_coords.append((x, y))
                    prompt_coords_list.append(prompt_coords)
                else:
                    prompt_coords_list.append([])

            # Convert 1D attention mask to 2D for decoder
            attn_mask_1d = training_data['attention_mask'].to(device)
            # Create 2D attention mask: tokens can only attend to non-padded tokens
            attn_mask_2d = attn_mask_1d.unsqueeze(1) & attn_mask_1d.unsqueeze(2)

            # Forward through decoder
            logits, _ = self.decoder(
                training_data['input_ids'].to(device),
                attention_mask=attn_mask_2d,
                visual_features=visual_context,
                visual_mask=visual_mask
            )

            # Decode predictions to lanes
            pred_tokens = torch.argmax(logits, dim=-1)
            pred_lanes = self.tokenizer.decode_batch(pred_tokens, training_data['attention_mask'])

            # Convert to tensors for loss computation
            pred_lanes_tensors = []
            for lane in pred_lanes:
                if lane and len(lane) > 0:
                    # Convert lane points to proper format
                    lane_coords = []
                    for point in lane:
                        if isinstance(point, (list, tuple)) and len(point) >= 2:
                            if isinstance(point[0], (int, float)) and isinstance(point[1], (int, float)):
                                # Direct (x, y) format
                                lane_coords.append([float(point[0]), float(point[1])])
                            elif isinstance(point[0], (list, tuple)) and len(point[0]) >= 2:
                                # Nested format like [[x, y], ...]
                                lane_coords.append([float(point[0][0]), float(point[0][1])])
                        else:
                            continue

                    if lane_coords:
                        lane_tensor = torch.tensor(lane_coords, device=device)
                    else:
                        lane_tensor = torch.zeros(0, 2, device=device)
                    pred_lanes_tensors.append(lane_tensor)
                else:
                    pred_lanes_tensors.append(torch.zeros(0, 2, device=device))

            gt_lanes_tensors = []
            for lane in target_lanes:
                if lane and len(lane) > 0:
                    # Convert lane points to proper format
                    lane_coords = []
                    for point in lane:
                        if isinstance(point, (list, tuple)) and len(point) >= 2:
                            if isinstance(point[0], (int, float)) and isinstance(point[1], (int, float)):
                                # Direct (x, y) format
                                lane_coords.append([float(point[0]), float(point[1])])
                            elif isinstance(point[0], (list, tuple)) and len(point[0]) >= 2:
                                # Nested format like [[x, y], ...]
                                lane_coords.append([float(point[0][0]), float(point[0][1])])
                        else:
                            continue

                    if lane_coords:
                        lane_tensor = torch.tensor(lane_coords, device=device)
                    else:
                        lane_tensor = torch.zeros(0, 2, device=device)
                    gt_lanes_tensors.append(lane_tensor)
                else:
                    gt_lanes_tensors.append(torch.zeros(0, 2, device=device))

            # Compute losses
            losses = self.criterion(
                logits=logits,
                target_ids=training_data['target_ids'].to(device),
                target_mask=training_data['target_mask'].to(device),
                pred_lanes=pred_lanes_tensors,
                gt_lanes=gt_lanes_tensors,
                prompt_coords=prompt_coords_list
            )

            # Add additional info to output
            output = {
                'losses': losses,
                'logits': logits,
                'pred_lanes': pred_lanes,
                'prompt_types': training_data['prompt_types']
            }

        else:
            # Inference mode
            output = self._inference(images, visual_context, visual_mask)

        return output

    def _inference(self,
                   images: torch.Tensor,
                   visual_context: torch.Tensor,
                   visual_mask: torch.Tensor,
                   start_token: Optional[int] = None,
                   max_length: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """Inference mode with optional prompting"""
        batch_size = images.shape[0]
        device = images.device

        if start_token is None:
            start_token = self.tokenizer.start_token
        if max_length is None:
            max_length = self.config.MAX_LENGTH * 2 + 2  # x,y pairs + start + eos

        # Generate token sequences
        generated_tokens, cache = self.decoder.generate(
            start_token=start_token,
            max_length=max_length,
            visual_features=visual_context,
            visual_mask=visual_mask,
            temperature=1.0,
            eos_token=self.tokenizer.eos_token
        )

        # Decode to lanes
        pred_lanes = self.tokenizer.decode_batch(generated_tokens)

        # Apply hallucination removal if enabled
        if self.hr_v2 is not None:
            # Compute uncertainties (simplified version)
            uncertainties = [torch.zeros(len(lane), self.config.DECODER_DIM) for lane in pred_lanes]
            pred_lanes = self.hr_v2(pred_lanes, uncertainties)

        return {
            'generated_tokens': generated_tokens,
            'pred_lanes': pred_lanes,
            'cache': cache
        }

    def prompt_generation(self,
                        images: torch.Tensor,
                        keypoints: List[List[Tuple[float, float]]],
                        max_length: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """
        Generate lanes with keypoint prompts

        Args:
            images: Input images
            keypoints: List of keypoint prompts for each image
            max_length: Maximum generation length

        Returns:
            Generated lanes
        """
        batch_size = images.shape[0]
        device = images.device

        # Extract visual features
        visual_features = self.visual_encoder(images)
        visual_context, visual_mask = self.visual_processor(visual_features)

        # Convert keypoints to prompt tokens
        prompt_tokens_list = []
        for kp_list in keypoints:
            prompt_tokens = []
            for x, y in kp_list:
                x_token, y_token = self.tokenizer.coord_to_token(x, y)
                prompt_tokens.extend([x_token, y_token])
            prompt_tokens_list.append(prompt_tokens)

        # Create input sequences with prompts
        input_ids = torch.full((batch_size, len(prompt_tokens_list[0]) + 2),
                              self.tokenizer.pad_token, dtype=torch.long, device=device)

        for i, prompt_tokens in enumerate(prompt_tokens_list):
            seq = [self.tokenizer.start_token] + prompt_tokens
            input_ids[i, :len(seq)] = torch.tensor(seq, device=device)

        # Generate from prompts
        if max_length is None:
            max_length = self.config.MAX_LENGTH * 2 + 2

        # Use decoder's forward pass for prompted generation
        logits, cache = self.decoder(
            input_ids=input_ids,
            visual_features=visual_context,
            visual_mask=visual_mask
        )

        # Continue generation autoregressively
        current_tokens = input_ids
        for _ in range(max_length - input_ids.shape[1]):
            next_logits = logits[:, -1:, :]  # Get last token predictions
            next_tokens = torch.argmax(next_logits, dim=-1)

            # Check for EOS
            if torch.all(next_tokens == self.tokenizer.eos_token):
                break

            # Append and continue
            current_tokens = torch.cat([current_tokens, next_tokens], dim=1)

            # Forward pass with updated tokens
            logits, cache = self.decoder(
                input_ids=current_tokens,
                visual_features=visual_context,
                visual_mask=visual_mask,
                cache=cache
            )

        # Decode final sequences
        pred_lanes = self.tokenizer.decode_batch(current_tokens)

        return {
            'generated_tokens': current_tokens,
            'pred_lanes': pred_lanes
        }