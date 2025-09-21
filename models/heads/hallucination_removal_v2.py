"""
Hallucination Removal v2 for LaneLM++

Implements slope/derivative anomaly detection with MLP threshold
for filtering hallucinated lane predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Union
import numpy as np


class HallucinationRemovalV2(nn.Module):
    """Hallucination Removal v2 with slope/derivative detection"""

    def __init__(self,
                 input_dim: int = 256,
                 slope_threshold: float = 0.3,
                 derivative_threshold: float = 0.5):
        super().__init__()
        self.input_dim = input_dim
        self.slope_threshold = slope_threshold
        self.derivative_threshold = derivative_threshold

        # Small MLP for confidence prediction
        self.confidence_mlp = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def _lane_to_tensor(self, lane: Union[List[Tuple], torch.Tensor],
                       device: torch.device) -> torch.Tensor:
        """Convert lane to tensor format"""
        if isinstance(lane, torch.Tensor):
            return lane.to(device)

        # Convert list of tuples to tensor
        lane_array = np.array(lane, dtype=np.float32)
        return torch.tensor(lane_array, device=device)

    def _calculate_slopes(self, lane: torch.Tensor) -> torch.Tensor:
        """Calculate slopes between consecutive points"""
        if lane.shape[0] < 2:
            return torch.tensor([], device=lane.device)

        # Calculate slopes between consecutive points
        diffs = lane[1:] - lane[:-1]
        slopes = diffs[:, 1] / (diffs[:, 0] + 1e-6)  # dy/dx
        return slopes

    def _calculate_derivatives(self, slopes: torch.Tensor) -> torch.Tensor:
        """Calculate second derivatives (curvature)"""
        if len(slopes) < 2:
            return torch.tensor([], device=slopes.device)

        # Calculate second derivatives
        derivative_diffs = slopes[1:] - slopes[:-1]
        return derivative_diffs

    def _detect_anomalies(self, lane: torch.Tensor) -> bool:
        """Detect slope/derivative anomalies"""
        if lane.shape[0] < 3:
            return True  # Too short, likely hallucination

        slopes = self._calculate_slopes(lane)
        derivatives = self._calculate_derivatives(slopes)

        # Check for slope anomalies
        if len(slopes) > 0:
            slope_anomaly = torch.any(torch.abs(slopes) > self.slope_threshold)
            if slope_anomaly:
                return True

        # Check for derivative anomalies
        if len(derivatives) > 0:
            derivative_anomaly = torch.any(torch.abs(derivatives) > self.derivative_threshold)
            if derivative_anomaly:
                return True

        return False

    def _predict_confidence(self, lane: torch.Tensor,
                          uncertainty: Optional[torch.Tensor] = None) -> float:
        """Predict lane confidence using MLP"""
        # Create simple features from lane geometry
        features = []

        # Basic geometric features
        features.append(lane.shape[0])  # Number of points
        features.append(torch.mean(lane[:, 0]).item())  # Mean x
        features.append(torch.mean(lane[:, 1]).item())  # Mean y
        features.append(torch.std(lane[:, 0]).item())  # Std x
        features.append(torch.std(lane[:, 1]).item())  # Std y

        # Slope features
        slopes = self._calculate_slopes(lane)
        if len(slopes) > 0:
            features.append(torch.mean(slopes).item())
            features.append(torch.std(slopes).item())
        else:
            features.extend([0.0, 0.0])

        # Convert to tensor
        feature_tensor = torch.tensor(features, dtype=torch.float32,
                                    device=lane.device)

        # Pad to match input dimension
        if len(feature_tensor) < self.input_dim:
            padding = torch.zeros(self.input_dim - len(feature_tensor),
                                device=lane.device)
            feature_tensor = torch.cat([feature_tensor, padding])
        elif len(feature_tensor) > self.input_dim:
            feature_tensor = feature_tensor[:self.input_dim]

        # Predict confidence
        with torch.no_grad():
            confidence = self.confidence_mlp(feature_tensor.unsqueeze(0)).item()

        # Combine with uncertainty if provided
        if uncertainty is not None:
            uncertainty_score = uncertainty.mean().item()
            confidence = confidence * (1.0 - uncertainty_score)

        return confidence

    def forward(self,
                lanes: List[List[Tuple[float, float]]],
                uncertainties: Optional[List[torch.Tensor]] = None) -> List[List[Tuple[float, float]]]:
        """
        Filter hallucinated lanes

        Args:
            lanes: List of predicted lanes, each lane is a list of (x, y) tuples
            uncertainties: Optional list of uncertainty tensors for each lane

        Returns:
            Filtered list of lanes
        """
        filtered_lanes = []

        for i, lane in enumerate(lanes):
            try:
                # Convert to tensor
                lane_tensor = self._lane_to_tensor(lane, next(self.parameters()).device)

                # Skip if lane is too short
                if lane_tensor.shape[0] < 3:
                    continue

                # Check for anomalies
                if self._detect_anomalies(lane_tensor):
                    continue

                # Predict confidence
                uncertainty = uncertainties[i] if uncertainties and i < len(uncertainties) else None
                confidence = self._predict_confidence(lane_tensor, uncertainty)

                # Filter based on confidence threshold
                if confidence > 0.5:  # Can be made configurable
                    filtered_lanes.append(lane)

            except Exception as e:
                # Skip lanes that cause errors
                continue

        return filtered_lanes