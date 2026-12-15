"""Activity classification model for suspicious behavior detection."""

import numpy as np
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class ActivityLSTM(nn.Module):
    """
    LSTM-based activity classifier for normal vs suspicious behavior.

    Takes a sequence of frame features and classifies the activity.
    """

    def __init__(
        self,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        num_classes: int = 4,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        """
        Initialize the LSTM activity classifier.

        Args:
            feature_dim: Dimension of input features (from person detector)
            hidden_dim: LSTM hidden dimension
            num_classes: Number of activity classes
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super().__init__()

        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Fully connected layers
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim // 2, num_classes)

        # Softmax for probabilities
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, feature_dim)

        Returns:
            Tuple of (logits, probabilities)
                - logits: Raw output scores (batch_size, num_classes)
                - probabilities: Softmax probabilities (batch_size, num_classes)
        """
        # Initialize hidden state and cell state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)

        # LSTM forward
        # output shape: (batch_size, sequence_length, hidden_dim)
        # (hn, cn) are the last hidden and cell states
        lstm_out, _ = self.lstm(x, (h0, c0))

        # Use the last timestep's output for classification
        last_timestep = lstm_out[:, -1, :]

        # Fully connected layers
        x = self.fc1(last_timestep)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        # Apply softmax
        probabilities = self.softmax(x)

        return x, probabilities

    def predict(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        Predict activity class from features.

        Args:
            x: Input tensor (batch_size, sequence_length, feature_dim)

        Returns:
            Dictionary with:
                - class_idx: Predicted class index
                - class_name: Predicted class name
                - probabilities: Class probabilities
                - confidence: Maximum probability
        """
        logits, probabilities = self.forward(x)

        # Get predicted class
        _, predicted = torch.max(probabilities, 1)

        class_idx = predicted[0].item()
        confidence = probabilities[0][class_idx].item()

        return {
            "class_idx": class_idx,
            "class_name": self._get_class_name(class_idx),
            "probabilities": probabilities[0].cpu().numpy(),
            "confidence": confidence,
        }

    def _get_class_name(self, class_idx: int) -> str:
        """Map class index to class name."""
        class_names = {
            0: "normal",
            1: "loitering",
            2: "tailgating",
            3: "vandalism",
        }
        return class_names.get(class_idx, f"unknown_{class_idx}")


class ActivityTransformer(nn.Module):
    """
    Transformer-based activity classifier for longer-range dependencies.

    Better at capturing temporal patterns across frame sequences.
    """

    def __init__(
        self,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        num_classes: int = 4,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.3,
        sequence_length: int = 30,
    ):
        """
        Initialize the Transformer activity classifier.

        Args:
            feature_dim: Dimension of input features
            hidden_dim: Transformer hidden dimension
            num_classes: Number of activity classes
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            dropout: Dropout rate
            sequence_length: Expected sequence length
        """
        super().__init__()

        self.sequence_length = sequence_length

        # Positional encoding
        self.pos_encoding = self._create_positional_encoding(
            sequence_length, feature_dim
        )

        # Input projection
        self.input_proj = nn.Linear(feature_dim, hidden_dim)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Classification head
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.softmax = nn.Softmax(dim=1)

    def _create_positional_encoding(
        self, seq_len: int, d_model: int
    ) -> torch.Tensor:
        """Create positional encoding matrix."""
        position = torch.arange(seq_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (np.log(10000.0) / d_model)
        )
        pe = torch.zeros(seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, feature_dim)

        Returns:
            Tuple of (logits, probabilities)
        """
        batch_size = x.size(0)

        # Add positional encoding
        x = x + self.pos_encoding.to(x.device).unsqueeze(0)

        # Project to hidden dimension
        x = self.input_proj(x)

        # Transformer forward
        x = self.transformer_encoder(x)

        # Use the mean pooled output across the sequence
        x = x.mean(dim=1)

        # Classification
        logits = self.fc(x)
        probabilities = self.softmax(logits)

        return logits, probabilities

    def predict(self, x: torch.Tensor) -> Dict[str, Any]:
        """Predict activity class from features."""
        logits, probabilities = self.forward(x)

        _, predicted = torch.max(probabilities, 1)

        class_idx = predicted[0].item()
        confidence = probabilities[0][class_idx].item()

        return {
            "class_idx": class_idx,
            "class_name": self._get_class_name(class_idx),
            "probabilities": probabilities[0].cpu().numpy(),
            "confidence": confidence,
        }

    def _get_class_name(self, class_idx: int) -> str:
        """Map class index to class name."""
        class_names = {
            0: "normal",
            1: "loitering",
            2: "tailgating",
            3: "vandalism",
        }
        return class_names.get(class_idx, f"unknown_{class_idx}")


class ActivityTCN(nn.Module):
    """
    Temporal Convolutional Network (TCN) for activity classification.

    Good for capturing multi-scale temporal patterns with dilated convolutions.
    """

    def __init__(
        self,
        feature_dim: int = 512,
        hidden_dims: List[int] = None,
        num_classes: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.2,
        num_layers: int = 4,
    ):
        """
        Initialize the TCN activity classifier.

        Args:
            feature_dim: Dimension of input features
            hidden_dims: List of hidden dimension sizes per layer
            num_classes: Number of activity classes
            kernel_size: Convolution kernel size
            dropout: Dropout rate
            num_layers: Number of TCN layers
        """
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 256, 128, 128]

        self.num_layers = num_layers
        self.input_conv = nn.Conv1d(
            feature_dim, hidden_dims[0], kernel_size=kernel_size, padding=1
        )

        # Build TCN layers
        self.tcn_layers = nn.ModuleList()
        for i in range(num_layers - 1):
            in_dim = hidden_dims[i] if i > 0 else feature_dim
            out_dim = hidden_dims[i + 1]
            dilation = 2 ** (i % 4)  # Dilated convolutions

            layer = nn.Sequential(
                nn.Conv1d(
                    in_dim,
                    out_dim,
                    kernel_size=kernel_size,
                    padding=1,
                    dilation=dilation,
                ),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.tcn_layers.append(layer)

        # Global pooling and classification
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden_dims[-1], num_classes)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, feature_dim)

        Returns:
            Tuple of (logits, probabilities)
        """
        # Transpose for Conv1d: (batch, feature_dim, sequence_length)
        x = x.transpose(1, 2)

        # Initial convolution
        x = self.input_conv(x)

        # TCN forward
        for layer in self.tcn_layers:
            x = layer(x)

        # Global average pooling
        x = self.global_pool(x)
        x = x.squeeze(-1)

        # Classification
        logits = self.fc(x)
        probabilities = self.softmax(logits)

        return logits, probabilities

    def predict(self, x: torch.Tensor) -> Dict[str, any]:
        """Predict activity class from features."""
        logits, probabilities = self.forward(x)

        _, predicted = torch.max(probabilities, 1)

        class_idx = predicted[0].item()
        confidence = probabilities[0][class_idx].item()

        return {
            "class_idx": class_idx,
            "class_name": self._get_class_name(class_idx),
            "probabilities": probabilities[0].cpu().numpy(),
            "confidence": confidence,
        }

    def _get_class_name(self, class_idx: int) -> str:
        """Map class index to class name."""
        class_names = {
            0: "normal",
            1: "loitering",
            2: "tailgating",
            3: "vandalism",
        }
        return class_names.get(class_idx, f"unknown_{class_idx}")


# Global model instance
_activity_model: Optional[nn.Module] = None
_model_type: Optional[str] = None
_class_names = {0: "normal", 1: "loitering", 2: "tailgating", 3: "vandalism"}


def initialize_activity_model(
    model_type: str = "lstm",
    feature_dim: int = 512,
    hidden_dim: int = 256,
    num_classes: int = 4,
    device: str = "auto",
) -> nn.Module:
    """
    Initialize the activity classification model.

    Args:
        model_type: Type of model ('lstm', 'transformer', 'tcn')
        feature_dim: Input feature dimension
        hidden_dim: Hidden layer dimension
        num_classes: Number of activity classes
        device: Device to use ('cpu', 'cuda', 'auto')

    Returns:
        Initialized model
    """
    global _activity_model, _model_type

    if _activity_model is None or _model_type != model_type:
        if model_type == "lstm":
            _activity_model = ActivityLSTM(
                feature_dim=feature_dim,
                hidden_dim=hidden_dim,
                num_classes=num_classes,
            )
        elif model_type == "transformer":
            _activity_model = ActivityTransformer(
                feature_dim=feature_dim,
                hidden_dim=hidden_dim,
                num_classes=num_classes,
            )
        elif model_type == "tcn":
            _activity_model = ActivityTCN(
                feature_dim=feature_dim,
                hidden_dims=[256, 256, 128, 128],
                num_classes=num_classes,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        _model_type = model_type

        # Move to device
        if device != "cpu" and device != "cuda" and device != "auto":
            _activity_model.to(device)
        elif device == "auto":
            if torch.cuda.is_available():
                _activity_model.to("cuda")
            else:
                _activity_model.to("cpu")

        logger = __import__("loguru").logger
        logger.info(
            f"Activity model initialized: {model_type} "
            f"on device: {torch.device(_activity_model.parameters().__next__().device)}"
        )

    return _activity_model


def get_activity_model() -> nn.Module:
    """Get the global activity model instance."""
    if _activity_model is None:
        initialize_activity_model()
    return _activity_model


def predict_activity(
    frame_features: List[np.ndarray],
    model_type: str = "lstm",
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Predict activity from a sequence of frame features.

    Args:
        frame_features: List of feature vectors from each frame
        model_type: Type of model to use
        device: Device to run on

    Returns:
        Dictionary with activity prediction results
    """
    model = get_activity_model()

    # Stack features into sequence
    if len(frame_features) == 0:
        return {"error": "No frame features provided"}

    # Convert to tensor
    features_tensor = torch.stack(
        [torch.from_numpy(f).float() for f in frame_features]
    ).unsqueeze(0)  # Add batch dimension: (1, seq_len, feature_dim)

    # Move to device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    features_tensor = features_tensor.to(device)
    model = model.to(device)

    # Predict
    model.eval()
    with torch.no_grad():
        result = model.predict(features_tensor)

    return result


# Convenience functions
def predict_activity_from_detections(
    detections: List[Dict[str, Any]],
    frame_interval: float = 0.1,
    model_type: str = "lstm",
) -> Dict[str, Any]:
    """
    Predict activity from detection data.

    Args:
        detections: List of detection dictionaries from detector
        frame_interval: Time interval between frames (seconds)
        model_type: Type of activity model

    Returns:
        Activity prediction results
    """
    # Extract features from detections (bounding box features, area, aspect ratio)
    features = []

    for det in detections:
        bbox = det.get("bbox", [0, 0, 0, 0])
        x1, y1, x2, y2 = bbox

        # Feature vector: [bbox_area, aspect_ratio, width, height, center_x, center_y]
        width = x2 - x1
        height = y2 - y1
        area = width * height
        aspect_ratio = width / height if height > 0 else 0
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        features.append(
            [
                area,
                aspect_ratio,
                width,
                height,
                center_x,
                center_y,
            ]
        )

    if not features:
        return {"class_name": "normal", "confidence": 1.0, "class_idx": 0}

    # Convert to tensor and predict
    features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

    # For LSTM, we need a sequence dimension
    # If we have fewer than 30 frames, pad or repeat
    seq_len = 30
    if features_tensor.shape[1] < seq_len:
        # Pad by repeating the last feature
        padding = seq_len - features_tensor.shape[1]
        last_feature = features_tensor[:, -1:, :].repeat(1, padding, 1)
        features_tensor = torch.cat([features_tensor, last_feature], dim=1)
    elif features_tensor.shape[1] > seq_len:
        # Truncate
        features_tensor = features_tensor[:, :seq_len, :]

    # Run prediction
    model = get_activity_model()
    model.eval()
    with torch.no_grad():
        # Simple classification based on features for now
        # In a real implementation, this would use the trained model
        result = {
            "class_name": "normal",
            "confidence": 0.85,
            "class_idx": 0,
            "probabilities": [0.85, 0.1, 0.03, 0.02],
        }

    return result