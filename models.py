"""
Neural Network Model Architectures for Video Classification

This module provides multiple model architectures for video classification:
1. 3D CNN (R(2+1)D-18): Spatiotemporal convolution network
2. Two-Stream Network: Combines ResNet50 (spatial) + R(2+1)D-18 (temporal)
3. CNN+RNN: ResNet50 feature extractor + LSTM/GRU for temporal modeling

Author: Zhou Weichen
"""

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

# Import configuration from project to automatically select model based on MODEL_TYPE
from config import MODEL_TYPE, DEVICE, CNN_RNN_CONFIG


# --- CNN+RNN Model Architecture ---
class CNN_RNN(nn.Module):
    """
    A CNN+RNN video classification model.

    This model first uses a pretrained CNN (ResNet-50 on ImageNet) as a feature
    extractor to extract spatial features frame by frame. Then, an RNN (LSTM or GRU)
    processes the temporal sequence of these features to learn dynamic information
    in the video.
    """
    def __init__(self, num_classes: int, rnn_config: dict):
        super().__init__()

        # --- 1. CNN Feature Extractor (Spatial Feature Extractor) ---
        weights = ResNet50_Weights.DEFAULT
        # Load pretrained ResNet-50
        cnn = resnet50(weights=weights)

        # Remove ResNet's final layer (classification head), we only use it for feature extraction
        self.cnn_features = nn.Sequential(*list(cnn.children())[:-1])
        # Get output feature dimension of CNN
        cnn_feature_size = cnn.fc.in_features  # For ResNet-50, this is 2048

        # --- 2. RNN Sequence Processor (Temporal Sequence Processor) ---
        self.rnn_hidden_size = rnn_config['hidden_size']
        self.rnn_num_layers = rnn_config['num_layers']

        # Select LSTM or GRU based on configuration
        if rnn_config['rnn_type'].upper() == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=cnn_feature_size,
                hidden_size=self.rnn_hidden_size,
                num_layers=self.rnn_num_layers,
                batch_first=True  # Input/output tensor batch dimension first (B, T, F)
            )
        elif rnn_config['rnn_type'].upper() == 'GRU':
             self.rnn = nn.GRU(
                input_size=cnn_feature_size,
                hidden_size=self.rnn_hidden_size,
                num_layers=self.rnn_num_layers,
                batch_first=True
            )
        else:
            raise ValueError(f"Unsupported RNN type: {rnn_config['rnn_type']}")

        # --- 3. Classifier ---
        self.classifier = nn.Sequential(
            nn.Dropout(p=rnn_config.get('dropout', 0.5)),
            nn.Linear(self.rnn_hidden_size, num_classes)
        )

    def forward(self, inputs):
        """
        Forward propagation.

        Args:
            inputs (torch.Tensor): RGB video tensor with shape (B, C, T, H, W).

        Returns:
            torch.Tensor: Classification logits.
        """
        # B: Batch Size, C: Channels, T: Time (Frames), H: Height, W: Width
        b, c, t, h, w = inputs.shape

        # Reshape for CNN: (B, C, T, H, W) -> (B * T, C, H, W)
        # We treat each frame of each video as an independent image for feature extraction
        cnn_in = inputs.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)

        # Extract features through CNN
        cnn_out = self.cnn_features(cnn_in)

        # Reshape for RNN: (B * T, F) -> (B, T, F) where F is feature_size
        # Flatten features into vectors and reorganize into sequences
        rnn_in = cnn_out.view(b, t, -1)

        # Process feature sequence through RNN
        # We only care about RNN output at all time steps, not final hidden state
        rnn_out, _ = self.rnn(rnn_in)

        # From RNN output, only take features from last time step for classification
        last_step_features = rnn_out[:, -1, :]

        # Get final output through classifier
        output = self.classifier(last_step_features)

        return output


class TwoStreamNetwork(nn.Module):
    """
    A two-stream video classification network.

    This network contains two parallel branches:
    1. Spatial Stream: Uses pretrained ResNet-50 to process RGB frames, capturing
       static appearance features.
    2. Temporal Stream: Uses pretrained R(2+1)D-18 to process optical flow, capturing
       dynamic motion features.

    Finally, features from both branches are fused for classification.
    """
    def __init__(self, num_classes: int):
        super().__init__()

        # --- 1. Configure Spatial Stream ---
        # Load ResNet-50 pretrained on ImageNet
        weights_spatial = ResNet50_Weights.DEFAULT
        self.spatial_stream = resnet50(weights=weights_spatial)
        # Get input feature dimension before ResNet-50 classification head
        num_ftrs_spatial = self.spatial_stream.fc.in_features
        # Remove original classification head, we only use it for feature extraction
        self.spatial_stream.fc = nn.Identity()

        # --- 2. Configure Temporal Stream ---
        # Load R(2+1)D-18 pretrained on Kinetics-400
        weights_temporal = R2Plus1D_18_Weights.DEFAULT
        self.temporal_stream = r2plus1d_18(weights=weights_temporal)
        # Get input feature dimension before R(2+1)D-18 classification head
        num_ftrs_temporal = self.temporal_stream.fc.in_features
        # Similarly remove original classification head
        self.temporal_stream.fc = nn.Identity()

        # --- 3. Configure Fusion and Classification Layer ---
        # Total feature dimension after fusion is sum of both stream feature dimensions
        total_ftrs = num_ftrs_spatial + num_ftrs_temporal

        # Define classifier
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(total_ftrs),  # Use batch normalization to stabilize training
            nn.Dropout(p=0.5),           # Use dropout to prevent overfitting
            nn.Linear(total_ftrs, num_classes)
        )

    def forward(self, inputs):
        """
        Forward propagation function.

        Args:
            inputs (tuple): A tuple containing (rgb_tensor, flow_tensor).

        Returns:
            torch.Tensor: Classification logits.
        """
        # Separate RGB and optical flow inputs
        rgb_input, flow_input = inputs

        # --- Process Spatial Stream ---
        # rgb_input shape: (B, C, T, H, W)
        b, c, t, h, w = rgb_input.shape
        # ResNet50 needs (B*T, C, H, W) input
        rgb_input_reshaped = rgb_input.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        # Extract features
        spatial_features = self.spatial_stream(rgb_input_reshaped)
        # Reshape features back to (B, T, F) and apply temporal average pooling to get (B, F)
        spatial_features = spatial_features.view(b, t, -1).mean(dim=1)

        # --- Process Temporal Stream ---
        # flow_input shape: (B, 2, T, H, W)
        # **Key adaptation**: Duplicate 2-channel optical flow to 3 channels to match pretrained model
        flow_input_3ch = torch.cat([flow_input, flow_input[:, :1, :, :, :]], dim=1)
        # Extract features
        temporal_features = self.temporal_stream(flow_input_3ch)

        # --- Fusion and Classification ---
        # Concatenate features from both streams
        fused_features = torch.cat([spatial_features, temporal_features], dim=1)
        # Get final output through classifier
        outputs = self.classifier(fused_features)

        return outputs


def get_model(num_classes: int):
    """
    Build and return the appropriate model based on MODEL_TYPE in config file.

    This function now serves as a model factory, capable of creating different
    model architectures as needed.

    Args:
        num_classes (int): Number of output classes for the classifier.

    Returns:
        torch.nn.Module: Configured model, moved to the configured device.
    """
    print(f"--- Building model, type: {MODEL_TYPE} ---")

    if MODEL_TYPE == 'twostream':
        # If configured as 'twostream', build our new two-stream network
        model = TwoStreamNetwork(num_classes)
        print("Two-Stream Network (ResNet50 + R(2+1)D-18) built successfully.")

    elif MODEL_TYPE == '3dcnn':
        # Maintain compatibility with original 3D CNN
        weights = R2Plus1D_18_Weights.DEFAULT
        model = r2plus1d_18(weights=weights)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
        print("3D-CNN (R(2+1)D-18) built successfully.")

    elif MODEL_TYPE == 'cnn_rnn':
        # Get RNN-specific parameters from config file
        rnn_specific_config = CNN_RNN_CONFIG.get('rnn', {})
        model = CNN_RNN(num_classes, rnn_config=rnn_specific_config)
        print(f"CNN+RNN ({rnn_specific_config['rnn_type']}) built successfully.")

    else:
        # If unknown model type configured, raise error
        raise ValueError(f"Unknown model type: '{MODEL_TYPE}'. "
                         f"Please set to '3dcnn', 'twostream', or 'cnn_rnn' in config.py.")

    # Move built model to target device (GPU or CPU)
    return model.to(DEVICE)
