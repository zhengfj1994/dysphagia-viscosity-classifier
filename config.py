"""
Configuration File for Video Classification Training Pipeline

This file contains all configurable parameters for the entire training pipeline including:
- File paths and directories
- Model architecture selection
- Training hyperparameters
- Data augmentation settings

Modify these settings to customize the training pipeline for different experiments.

Author: Zhou Weichen
"""

import torch

# --- 1. File and Directory Paths ---
# Directory containing original raw video files
VIDEO_DATA_DIR = './videos/videos_training'

# Directory for storing videos with extracted foreground (with alpha channel)
MATTED_DATA_DIR = './videos/videos_training_matted_alpha'

# Directory for storing final augmented videos after compositing
AUGMENTED_VIDEO_DIR = './videos/videos_training_augmented'

# Directory for storing final preprocessed tensor files (.pt files)
PREPROCESSED_DATA_DIR = './videos/preprocessed_data'

# Background images directory for data augmentation
BACKGROUND_DIR = './videos/backgrounds'

# Model checkpoint and output save path
OUTPUT_SAVE_PATH = './output_twostream_background_augmentation_50x'

# YOLOv8 segmentation model path for foreground extraction
YOLO_MODEL_PATH = './yolo_models/yolov8l-seg-finetune.pt'

# --- 2. Model and Training Parameters ---
# Number of output classes for classification
NUM_CLASSES = 5

# Model type selection
# Options: '3dcnn', 'twostream', 'cnn_rnn'
MODEL_TYPE = 'twostream'

# Number of frames to sample from each video
NUM_FRAMES = 30

# Frame sampling interval (1 = every frame, 2 = every other frame, etc.)
FRAME_SKIP = 5

# Target frame size for preprocessing (height, width)
TARGET_SIZE = (224, 224)

# --- 3. Training Hyperparameters (Legacy, for backward compatibility) ---
EPOCHS = 25
BATCH_SIZE = 6
LEARNING_RATE = 0.0001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 4

# --- 4. CNN Model Configuration ---
# Used when MODEL_TYPE = '3dcnn' or 'twostream'
CNN_CONFIG = {
    "epochs": 25,
    "batch_size": 4,
    "learning_rate": 0.0001
}

# --- 5. CNN+RNN Model Configuration ---
# Used when MODEL_TYPE = 'cnn_rnn'
CNN_RNN_CONFIG = {
    "epochs": 25,
    "batch_size": 4,  # Recommend smaller batch size to prevent GPU OOM
    "learning_rate": 0.0001,
    # RNN specific parameters
    "rnn": {
        "hidden_size": 512,      # RNN hidden layer dimension
        "num_layers": 2,         # Number of RNN layers
        "rnn_type": "LSTM",      # Can be 'LSTM' or 'GRU'
        "dropout": 0.5           # Dropout rate before classifier
    }
}

# --- 6. Data Augmentation Configuration ---
AUGMENTATION_CONFIG = {
    # Number of augmented versions to create for each training video
    "multiplier": 50,

    # Enable background replacement with random background images
    "enable_background_replacement": True,

    # Rotation augmentation
    "rotate": {
        "enable": True,
        "limit": 20,             # Rotation angle range: [-20, 20] degrees
        "p": 0.5                 # Probability of applying this augmentation
    },

    # Random resized crop augmentation
    "random_resized_crop": {
        "enable": True,
        "scale": (0.8, 1.0),     # Scale range for cropping
        "ratio": (0.75, 1.33),   # Aspect ratio range
        "p": 0.7
    },

    # Horizontal flip augmentation
    "horizontal_flip": {
        "enable": True,
        "p": 0.5
    },

    # Color jitter augmentation (brightness, contrast, saturation, hue)
    "color_jitter": {
        "enable": True,
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.2,
        "hue": 0.1,
        "p": 0.5
    },

    # Gaussian noise augmentation
    "gauss_noise": {
        "enable": True,
        "std_range": (0.1, 0.2),  # Standard deviation range for noise
        "p": 0.3
    },

    # Normalization parameters (ImageNet statistics)
    "normalize": {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225]
    },

    # Optional: Foreground shrinking augmentation
    "foreground_shrink": {
        "enable": False,          # Set to True to enable
        "scale_range": (0.7, 0.9),  # Scale range for shrinking
        "p": 0.3
    }
}
