"""
Lane Tokenizer for Discrete Coordinate Representation

Converts continuous lane coordinates into discrete tokens for language modeling.
Supports x/y coordinate quantization, sequence padding, and special tokens.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Optional, Dict, Union
import math

class LaneTokenizer:
    """
    Tokenizer for lane coordinates
    Converts continuous (x,y) coordinates to discrete tokens and vice versa
    """

    def __init__(self,
                 nbins: int = 800,
                 img_width: int = 1640,
                 img_height: int = 590,
                 max_length: int = 40,
                 max_lanes: int = 4,
                 coord_scale: float = 1.0):
        """
        Args:
            nbins: Number of bins for coordinate quantization (x-coordinate)
            img_width: Image width
            img_height: Image height
            max_length: Maximum sequence length (y-coordinate samples)
            max_lanes: Maximum number of lanes
            coord_scale: Coordinate scaling factor
        """
        self.nbins = nbins  # For x-coordinate quantization
        self.img_width = img_width
        self.img_height = img_height
        self.max_length = max_length  # For y-coordinate sampling
        self.max_lanes = max_lanes
        self.coord_scale = coord_scale

        # Special tokens
        self.pad_token = nbins  # Padding token
        self.eos_token = nbins + 1  # End of sequence token
        self.start_token = nbins + 2  # Start token
        self.no_lane_token = nbins + 3  # No lane token (for cmd token)
        self.vocab_size = nbins + 4  # Total vocabulary size

        # Create mapping dictionaries
        self._create_mappings()

    def _create_mappings(self):
        """Create token-to-index and index-to-token mappings"""
        self.token2idx = {i: i for i in range(self.vocab_size)}
        self.idx2token = {i: i for i in range(self.vocab_size)}

    def coord_to_token(self, x: float, y: float) -> Tuple[int, int]:
        """
        Convert continuous coordinates to discrete tokens

        Args:
            x: x coordinate (0 to img_width)
            y: y coordinate (0 to img_height)

        Returns:
            x_token, y_token: Discrete token indices
        """
        # Scale coordinates
        x_scaled = x * self.coord_scale
        y_scaled = y * self.coord_scale

        # Quantize x coordinate (horizontal position)
        x_token = min(int(x_scaled / self.img_width * self.nbins), self.nbins - 1)

        # Quantize y coordinate (row index - LaneLM approach)
        # LaneLM uses fixed row sampling instead of continuous y
        y_token = min(int(y_scaled / self.img_height * self.max_length), self.max_length - 1)

        return x_token, y_token

    def token_to_coord(self, x_token: int, y_token: int) -> Tuple[float, float]:
        """
        Convert discrete tokens back to continuous coordinates

        Args:
            x_token: x coordinate token
            y_token: y coordinate token (row index)

        Returns:
            x, y: Continuous coordinates
        """
        # Dequantize x coordinate
        x = (x_token + 0.5) * self.img_width / self.nbins / self.coord_scale

        # Dequantize y coordinate
        y = (y_token + 0.5) * self.img_height / self.max_length / self.coord_scale

        return x, y

    def lane_to_tokens(self, lane: Union[List[Tuple[float, float]], np.ndarray, torch.Tensor]) -> List[int]:
        """
        Convert a lane (list of coordinates) to token sequence

        Args:
            lane: Lane coordinates [(x1,y1), (x2,y2), ...]

        Returns:
            tokens: Token sequence [x1, y1, x2, y2, ..., eos]
        """
        if isinstance(lane, (np.ndarray, torch.Tensor)):
            lane = lane.tolist()

        tokens = [self.start_token]

        for point in lane:
            # Debug point structure
            if isinstance(point, (list, tuple)):
                if len(point) >= 2:
                    # Try to extract x and y
                    try:
                        if isinstance(point[0], (int, float)) and isinstance(point[1], (int, float)):
                            x, y = float(point[0]), float(point[1])
                            x_token, y_token = self.coord_to_token(x, y)
                            # Validate tokens are within vocabulary
                            x_token = min(x_token, self.nbins - 1)
                            y_token = min(y_token, self.max_length - 1)
                            tokens.extend([x_token, y_token])
                        else:
                            # Nested structure - try to flatten
                            if isinstance(point[0], (list, tuple)) and len(point[0]) >= 2:
                                x, y = float(point[0][0]), float(point[0][1])
                                x_token, y_token = self.coord_to_token(x, y)
                                # Validate tokens are within vocabulary
                                x_token = min(x_token, self.nbins - 1)
                                y_token = min(y_token, self.max_length - 1)
                                tokens.extend([x_token, y_token])
                            else:
                                continue
                    except (TypeError, ValueError, IndexError):
                        continue
                else:
                    continue
            else:
                continue

        tokens.append(self.eos_token)
        return tokens

    def tokens_to_lane(self, tokens: List[int]) -> List[Tuple[float, float]]:
        """
        Convert token sequence back to lane coordinates

        Args:
            tokens: Token sequence

        Returns:
            lane: Lane coordinates [(x1,y1), (x2,y2), ...]
        """
        lane = []

        # Skip start token
        for i in range(1, len(tokens) - 1, 2):  # Skip start and handle pairs
            if i + 1 >= len(tokens) - 1:  # Check if we have a complete pair
                break

            x_token = tokens[i]
            y_token = tokens[i + 1]

            if x_token < self.nbins and y_token < self.max_length:
                x, y = self.token_to_coord(x_token, y_token)
                lane.append((x, y))

        return lane

    def encode_batch(self, lanes: List[List[Tuple[float, float]]]) -> Dict[str, torch.Tensor]:
        """
        Encode a batch of lanes to tokens

        Args:
            lanes: List of lanes, each lane is list of coordinates

        Returns:
            Dictionary with:
                'input_ids': Token sequences (B, max_seq_len)
                'attention_mask': Attention mask (B, max_seq_len)
                'lane_lengths': Actual lengths of each lane (B,)
        """
        batch_size = len(lanes)
        # Maximum sequence: start + (max_length * 2) + eos = max_length * 2 + 2
        max_seq_len = self.max_length * 2 + 2

        input_ids = torch.full((batch_size, max_seq_len), self.pad_token, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.bool)
        lane_lengths = []

        for i, lane in enumerate(lanes):
            tokens = self.lane_to_tokens(lane)
            seq_len = min(len(tokens), max_seq_len)

            # Pad or truncate sequence
            input_ids[i, :seq_len] = torch.tensor(tokens[:seq_len])
            attention_mask[i, :seq_len] = True
            lane_lengths.append(seq_len)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'lane_lengths': torch.tensor(lane_lengths, dtype=torch.long)
        }

    def decode_batch(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> List[List[Tuple[float, float]]]:
        """
        Decode a batch of token sequences back to lanes

        Args:
            input_ids: Token sequences (B, T)
            attention_mask: Attention mask (B, T)

        Returns:
            List of lanes
        """
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_token)

        lanes = []

        for i in range(input_ids.shape[0]):
            # Extract tokens for this example
            seq_len = attention_mask[i].sum().item()
            tokens = input_ids[i, :seq_len].tolist()

            # Convert to lane coordinates
            lane = self.tokens_to_lane(tokens)
            lanes.append(lane)

        return lanes

    def create_keypoint_prompt(self, lane: List[Tuple[float, float]], num_keypoints: int = 2) -> List[int]:
        """
        Create keypoint prompt tokens from lane

        Args:
            lane: Full lane coordinates
            num_keypoints: Number of keypoints to extract (2 or 4)

        Returns:
            Prompt tokens
        """
        if len(lane) == 0:
            return []

        # Sample keypoints evenly
        if num_keypoints == 2:
            indices = [0, -1]  # Start and end points
        elif num_keypoints == 4:
            indices = [0, len(lane)//3, 2*len(lane)//3, -1]  # 4 points
        else:
            indices = [0, -1]  # Default to 2 points

        prompt_tokens = []
        for idx in indices:
            if idx < len(lane):
                point = lane[idx]
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    # Handle nested structure - try to extract x and y coordinates
                    if isinstance(point[0], (int, float)) and isinstance(point[1], (int, float)):
                        x, y = float(point[0]), float(point[1])
                    elif isinstance(point[0], (list, tuple)) and len(point[0]) >= 2:
                        # Nested structure like [[x, y], ...]
                        x, y = float(point[0][0]), float(point[0][1])
                    else:
                        # Skip invalid point structure
                        continue

                    x_token, y_token = self.coord_to_token(x, y)
                    prompt_tokens.extend([x_token, y_token])
                else:
                    # Skip invalid point
                    continue

        return prompt_tokens

    def add_keypoint_prompts(self, input_ids: torch.Tensor, prompt_tokens_list: List[List[int]], position: str = 'start') -> torch.Tensor:
        """
        Add keypoint prompts to input sequences

        Args:
            input_ids: Original input sequences (B, T)
            prompt_tokens_list: List of prompt tokens for each example
            position: Where to add prompts ('start' or 'middle')

        Returns:
            Updated input_ids with prompts (B, T + prompt_length)
        """
        batch_size = input_ids.shape[0]
        max_prompt_len = max(len(prompt) for prompt in prompt_tokens_list) if prompt_tokens_list else 0

        if max_prompt_len == 0:
            return input_ids

        # Create new input_ids with space for prompts
        new_seq_len = input_ids.shape[1] + max_prompt_len
        new_input_ids = torch.full((batch_size, new_seq_len), self.pad_token, dtype=torch.long)

        for i in range(batch_size):
            prompt_tokens = prompt_tokens_list[i] if i < len(prompt_tokens_list) else []
            original_seq = input_ids[i]

            if position == 'start':
                # Add prompts at the beginning
                new_seq = prompt_tokens + original_seq.tolist()
            else:
                # Add prompts in the middle (after start token)
                if len(original_seq) > 1:
                    new_seq = [original_seq[0]] + prompt_tokens + original_seq[1:].tolist()
                else:
                    new_seq = original_seq.tolist()

            # Pad or truncate to new_seq_len
            new_seq = new_seq[:new_seq_len]
            new_input_ids[i, :len(new_seq)] = torch.tensor(new_seq)

        return new_input_ids

    def get_cmd_token(self, cmd_type: str = 'no_lane') -> int:
        """
        Get command token for different commands

        Args:
            cmd_type: Type of command ('no_lane', 'cross_road', etc.)

        Returns:
            Command token ID
        """
        cmd_tokens = {
            'no_lane': self.no_lane_token,
            'cross_road': self.no_lane_token + 1,  # Could be extended
        }
        return cmd_tokens.get(cmd_type, self.no_lane_token)

    def create_training_pairs(self, lanes: List[List[Tuple[float, float]]],
                            prompt_prob: float = 0.5,
                            kp_distribution: List[float] = None) -> Dict[str, torch.Tensor]:
        """
        Create training pairs with mixed prompting strategy

        Args:
            lanes: List of ground truth lanes
            prompt_prob: Probability of using prompts
            kp_distribution: Distribution of keypoint counts [0-kp, 2-kp, 4-kp]

        Returns:
            Dictionary with training data
        """
        if kp_distribution is None:
            kp_distribution = [0.4, 0.3, 0.3]  # [0-kp, 2-kp, 4-kp]

        batch_size = len(lanes)
        prompt_tokens_list = []
        prompt_types = []

        for lane in lanes:
            if np.random.random() < prompt_prob:
                # Use prompts
                kp_type = np.random.choice(3, p=kp_distribution)
                if kp_type == 0:  # 0-kp
                    prompt_tokens = []
                    prompt_types.append(0)
                elif kp_type == 1:  # 2-kp
                    prompt_tokens = self.create_keypoint_prompt(lane, 2)
                    prompt_types.append(2)
                else:  # 4-kp
                    prompt_tokens = self.create_keypoint_prompt(lane, 4)
                    prompt_types.append(4)
            else:
                # No prompts
                prompt_tokens = []
                prompt_types.append(0)

            prompt_tokens_list.append(prompt_tokens)

        # Encode lanes to get target sequences
        encoded = self.encode_batch(lanes)
        max_seq_len = self.max_length * 2 + 2

        # Add prompts to input sequences
        input_ids_with_prompts = self.add_keypoint_prompts(
            encoded['input_ids'], prompt_tokens_list, position='start'
        )

        # Ensure target sequences have same length as input sequences
        target_ids = torch.full_like(input_ids_with_prompts, self.pad_token)
        target_mask = torch.zeros_like(input_ids_with_prompts, dtype=torch.bool)

        for i in range(batch_size):
            # Copy original target sequence
            original_seq_len = encoded['lane_lengths'][i].item()
            target_ids[i, :original_seq_len] = encoded['input_ids'][i, :original_seq_len]
            target_mask[i, :original_seq_len] = True

        # Validate all tokens are within vocabulary bounds
        input_ids_with_prompts = torch.clamp(input_ids_with_prompts, 0, self.vocab_size - 1)
        target_ids = torch.clamp(target_ids, 0, self.vocab_size - 1)

        return {
            'input_ids': input_ids_with_prompts,
            'attention_mask': (input_ids_with_prompts != self.pad_token),
            'target_ids': target_ids,
            'target_mask': target_mask,
            'prompt_types': torch.tensor(prompt_types, dtype=torch.long)
        }