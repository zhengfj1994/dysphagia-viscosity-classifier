"""
PyTorch Dataset for Loading Preprocessed Video Tensors

This dataset is designed to efficiently load preprocessed video tensors that have
been saved as .pt files by the preprocessing script.

Author: Zhou Weichen
"""

import os
import torch
from torch.utils.data import Dataset

class PreprocessedViscosityDataset(Dataset):
    """
    A PyTorch Dataset for loading preprocessed video tensors.

    This dataset assumes data has already been processed by the preprocessing script
    and saved as .pt files on disk. Its sole purpose is to efficiently load these files
    during training or evaluation.
    """
    def __init__(self, data_dir, model_type):
        """
        Initialize the dataset.

        Args:
            data_dir (str): Directory containing preprocessed .pt files
                           (e.g., './preprocessed_data/train').
            model_type (str): Model type ('3dcnn', 'twostream', 'cnn_rnn'),
                             determines which data to load.
        """
        self.data_dir = data_dir
        self.model_type = model_type

        self.file_paths = []
        self.labels = []

        # Scan directory to discover all .pt files and extract labels
        # Expected directory structure: data_dir/class_name/video_name.pt
        if not os.path.isdir(data_dir):
             raise FileNotFoundError(f"Specified preprocessed data directory does not exist: {data_dir}")

        class_names = sorted(os.listdir(data_dir))
        self.class_to_idx = {name: i for i, name in enumerate(class_names)}

        for class_name in class_names:
            class_path = os.path.join(data_dir, class_name)
            if os.path.isdir(class_path):
                label_idx = self.class_to_idx[class_name]
                for filename in os.listdir(class_path):
                    if filename.endswith('.pt'):
                        self.file_paths.append(os.path.join(class_path, filename))
                        self.labels.append(label_idx)

        print(f"Found {len(self.file_paths)} preprocessed samples in '{data_dir}'.")
        print(f"Discovered class mapping: {self.class_to_idx}")

    def __len__(self):
        """Return the total number of samples in the dataset."""
        return len(self.file_paths)

    def __getitem__(self, idx):
        """
        Load a preprocessed data sample by index.

        Args:
            idx (int): Index of the sample.

        Returns:
            tuple: Based on model type, returns (input_tensor, label).
                   For '3dcnn' or 'cnn_rnn', input is RGB tensor.
                   For 'twostream', input is a tuple (RGB tensor, optical flow tensor).
        """
        file_path = self.file_paths[idx]
        label = self.labels[idx]

        try:
            # Load .pt file containing data dictionary
            data = torch.load(file_path)

            # Return data based on model type
            if self.model_type == 'twostream':
                # Note: This requires your model to accept a tuple as input
                return (data['rgb'], data['flow']), torch.tensor(label, dtype=torch.long)
            else:  # Default for '3dcnn' or 'cnn_rnn'
                return data['rgb'], torch.tensor(label, dtype=torch.long)

        except Exception as e:
            print(f"Error: Unable to load or process file {file_path}. Error: {e}")
            # Return zero tensors to avoid training interruption
            import config
            if self.model_type == 'twostream':
                dummy_rgb = torch.zeros((3, config.NUM_FRAMES, *config.TARGET_SIZE))
                dummy_flow = torch.zeros((2, config.NUM_FRAMES, *config.TARGET_SIZE))
                return (dummy_rgb, dummy_flow), torch.tensor(0, dtype=torch.long)
            else:
                dummy_rgb = torch.zeros((3, config.NUM_FRAMES, *config.TARGET_SIZE))
                return dummy_rgb, torch.tensor(0, dtype=torch.long)