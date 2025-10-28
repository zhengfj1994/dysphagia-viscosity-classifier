# Video-Based Dysphagia Dietary Fluid Viscosity Classification

A deep learning framework for classifying dietary fluid viscosity levels from smartphone videos using multiple neural network architectures.

## Overview

This project implements an automated system to classify the viscosity of dietary fluids for dysphagia patients by analyzing videos captured with smartphones. The system leverages deep learning models to process video data and accurately classify viscosity levels, which is crucial for managing dysphagia (swallowing disorders).

### Key Features

- **Multi-Model Support**: Implements multiple state-of-the-art architectures
  - 3D CNN (R(2+1)D-18)
  - Two-Stream Networks (ResNet50 + R(2+1)D-18)
  - CNN+RNN (ResNet50 + LSTM/GRU)

- **Advanced Data Augmentation**:
  - YOLOv8-based foreground extraction
  - Background replacement with random images
  - Comprehensive augmentation techniques (rotation, cropping, color jitter, etc.)
  - Temporal consistency preservation across video frames

- **Parallel Processing**: Efficient multi-core processing for faster data preparation

- **Resume Training**: Checkpoint-based training with early stopping mechanism

- **Comprehensive Evaluation**: Detailed performance metrics and confusion matrices

## Project Structure

```
.
├── extract_foreground.py        # Step 1: Foreground extraction with YOLO segmentation
├── augment_videos.py           # Step 2: Data augmentation with background replacement
├── check_videos.py             # Step 3: Video integrity validation
├── preprocess_data.py          # Step 4: Video preprocessing to tensor format
├── train_main.py               # Step 5: Model training with multi-architecture support
├── evaluate_external.py        # Step 6: External dataset evaluation
├── config.py                   # Configuration file for all parameters
├── models.py                   # Neural network model definitions
├── dataset.py                  # PyTorch dataset class
├── utils.py                    # Utility functions
└── README.md                   # This file
```

## Requirements

### Environment
- Python 3.8+
- CUDA-capable GPU (recommended for training)
- 16GB+ RAM (for parallel processing)

### Dependencies

```bash
pip install torch torchvision
pip install ultralytics  # YOLOv8
pip install opencv-python
pip install albumentations
pip install numpy pandas matplotlib seaborn
pip install scikit-learn
pip install tqdm
```

## Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/dysphagia-viscosity-classification.git
cd dysphagia-viscosity-classification
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Prepare your directory structure:
```
./videos/
├── videos_training/          # Original training videos organized by class
│   ├── class1/
│   ├── class2/
│   └── ...
├── backgrounds/              # Background images for augmentation
└── videos_external_validation/  # External validation videos (optional)
```

4. Download or train a YOLOv8 segmentation model:
```bash
# Place your YOLO model at:
./yolo_models/yolov8l-seg-finetune.pt
```

## Usage

### Complete Training Pipeline

Follow these steps in order to train a model:

#### Step 1: Extract Foreground
```bash
python extract_foreground.py
```
- Uses YOLOv8 to segment foreground from training videos
- Splits data into train/val sets (80/20)
- Generates foreground and mask videos for training set
- Directly copies original videos for validation set

#### Step 2: Augment Videos
```bash
python augment_videos.py
```
- Composites foreground with random background images
- Applies data augmentation (rotation, crop, color jitter, etc.)
- Generates multiple augmented versions per video (configurable multiplier)
- Ensures temporal consistency across frames

#### Step 3: Check Video Integrity (Optional)
```bash
python check_videos.py
```
- Validates all augmented videos
- Detects corrupted or incomplete files
- Optionally removes problematic files

#### Step 4: Preprocess Data
```bash
# Standard mode (resume capability, skip existing valid files)
python preprocess_data.py

# Clean mode (start fresh, delete existing preprocessed data)
python preprocess_data.py --clean
```
- Samples frames from videos at specified intervals
- Converts frames to PyTorch tensors
- Calculates optical flow for two-stream models
- Saves preprocessed data as .pt files

#### Step 5: Train Model
```bash
# Start new training
python train_main.py

# Resume from checkpoint
python train_main.py --resume

# Custom early stopping patience
python train_main.py --early-stopping-patience 15
```
- Supports multiple model architectures (configure in config.py)
- Automatic best model saving
- Training logs and confusion matrix generation
- Early stopping to prevent overfitting

#### Step 6: Evaluate on External Dataset (Optional)
```bash
python evaluate_external.py
```
- Evaluates trained model on external validation set
- Generates detailed performance reports
- Creates confusion matrix and misclassification analysis

### Configuration

Edit `config.py` to customize:

```python
# Model selection
MODEL_TYPE = 'twostream'  # Options: '3dcnn', 'twostream', 'cnn_rnn'

# Data parameters
NUM_CLASSES = 5
NUM_FRAMES = 30
FRAME_SKIP = 5
TARGET_SIZE = (224, 224)

# Training hyperparameters
BATCH_SIZE = 4
LEARNING_RATE = 0.0001
EPOCHS = 25

# Augmentation settings
AUGMENTATION_CONFIG = {
    "multiplier": 50,  # Number of augmented versions per video
    "enable_background_replacement": True,
    # ... additional augmentation parameters
}
```

## Model Architectures

### 1. 3D CNN (R(2+1)D-18)
- Spatiotemporal convolution network
- Pretrained on Kinetics-400
- Best for capturing joint spatial-temporal patterns

### 2. Two-Stream Network
- **Spatial Stream**: ResNet50 (ImageNet pretrained) processes RGB frames
- **Temporal Stream**: R(2+1)D-18 (Kinetics-400 pretrained) processes optical flow
- Features fused for final classification

### 3. CNN+RNN
- ResNet50 extracts spatial features frame-by-frame
- LSTM/GRU processes temporal sequences
- Flexible for variable-length videos

## Output Files

After training, the following files are generated in `OUTPUT_SAVE_PATH`:

- `best_model.pth` or `best_model/` - Best performing model weights
- `latest_checkpoint.pth` - Latest training checkpoint (for resuming)
- `training_log.csv` - Training and validation metrics per epoch
- `confusion_matrix_final.png` - Confusion matrix visualization

## Performance Tips

1. **Parallel Processing**: Adjust `num_processes` in scripts based on your CPU cores
2. **GPU Memory**: Reduce batch size if encountering OOM errors
3. **Data Augmentation**: Start with moderate multiplier (20-50) and adjust based on results
4. **Early Stopping**: Use patience of 10-15 epochs to balance training time and performance

## Citation

If you use this code in your research, please cite:

```bibtex
@article{zhou2025dysphagia,
  title={A Smartphone Video and Deep Learning Based Method for Classifying Dietary Fluid Viscosity for Dysphagia Management},
  author={Zhou, Weichen and [Other Authors]},
  journal={[Journal Name]},
  year={2025}
}
```

## License

[Specify your license here, e.g., MIT, Apache 2.0, etc.]

## Acknowledgments

- YOLOv8 by Ultralytics
- PyTorch and torchvision teams
- Pretrained models from ImageNet and Kinetics datasets

## Contact

For questions or collaborations, please contact:
- Author: Zheng Fujian
- Email: 2472700387@qq.com

## Version History

- v1.0.0 (2025): Initial release with multi-model support
  - Integrated YOLO-based foreground extraction
  - Implemented two-stream architecture
  - Added comprehensive data augmentation pipeline
  - Parallel processing for efficiency

