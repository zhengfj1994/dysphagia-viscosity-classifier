# evaluate_external.py
#
# Description:
# This script evaluates a pre-trained video classification model on an external,
# unprocessed dataset. It performs the following steps:
# 1. Scans a specified directory for video files, organizing them by class.
# 2. Preprocesses each video in parallel using a pipeline consistent with the
#    original project's validation set processing (frame sampling, resizing,
#    optical flow calculation if required).
# 3. Loads the best-performing model saved during training.
# 4. Runs inference on the preprocessed external data.
# 5. Generates and saves a detailed evaluation report, including:
#    - Overall accuracy.
#    - A detailed classification report (precision, recall, F1-score).
#    - A confusion matrix visualization.
#    - A list of misclassified videos with their true and predicted labels.
#
# All results are saved to a dedicated output directory.

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import shutil
import multiprocessing
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# --- Import project-specific configurations and functions ---
# These imports assume this script is in the same root directory as the other files.
try:
    import config as config
    from models import get_model
    from utils import calculate_optical_flow
except ImportError:
    print("Error: Make sure 'config.py', 'models.py', and 'utils.py' are in the same directory.")
    exit()

# --- Configuration for External Evaluation ---

# Directory containing the raw external validation videos.
# Expected structure: .../videos_external_validation/class_name/video.mp4
EXTERNAL_VIDEO_DIR = './videos/videos_external_validation'

# Directory to save all evaluation results (reports, images).
OUTPUT_DIR = './output_twostream_背景图片正常扩增50倍/external_validation_output'

# Path to the trained model weights.
# This should point to the best model saved by the training script.
# MODEL_PATH = os.path.join(config.OUTPUT_SAVE_PATH, 'best_model.pth')
MODEL_PATH = os.path.join(config.OUTPUT_SAVE_PATH, 'latest_checkpoint.pth')

# --- Helper Functions and Classes ---

def preprocess_video(video_path):
    """
    Reads a single video file, preprocesses it, and returns it as a PyTorch tensor.

    This function mirrors the processing applied to the validation set in the
    original `4_preprocess_data.py` script, but returns the tensor in memory
    instead of saving it to a file. For deterministic evaluation, frame sampling
    starts from the beginning of the video, not a random point.

    Args:
        video_path (str): The full path to the video file.

    Returns:
        dict or None: A dictionary containing the processed 'rgb' and optionally
                      'flow' tensors if successful, otherwise None.
    """
    cap = None
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Warning: Could not open video file: {video_path}")
            return None

        # Check if the video has enough frames for sampling.
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < config.NUM_FRAMES: # Need at least NUM_FRAMES to process
             print(f"Warning: Video '{os.path.basename(video_path)}' has only {total_frames} frames (less than the required {config.NUM_FRAMES}), skipping.")
             return None

        frames_rgb = []
        frames_read_count = 0
        
        # Sample frames deterministically from the start of the video.
        while len(frames_rgb) < config.NUM_FRAMES:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Apply frame skip logic
            if frames_read_count % config.FRAME_SKIP == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_rgb = cv2.resize(frame_rgb, (config.TARGET_SIZE[1], config.TARGET_SIZE[0]), interpolation=cv2.INTER_AREA)
                frames_rgb.append(frame_rgb)
            
            frames_read_count += 1
            # Stop reading if we have enough frames to avoid unnecessary processing
            if len(frames_rgb) == config.NUM_FRAMES:
                break

        # If frames were extracted, proceed.
        if not frames_rgb:
            print(f"Warning: Could not sample any frames from '{video_path}', skipping.")
            return None

        # If video ended early, pad with the last frame.
        while len(frames_rgb) < config.NUM_FRAMES:
            frames_rgb.append(frames_rgb[-1].copy())

        # Convert RGB frames to a tensor.
        frames_np = np.array(frames_rgb, dtype=np.uint8)
        # Permute to (C, T, H, W) for the model, saved as uint8 to save memory.
        rgb_tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).permute(1, 0, 2, 3)
        
        data_to_return = {'rgb': rgb_tensor.to(torch.uint8)}

        # If the model is a Two-Stream network, also calculate optical flow.
        if config.MODEL_TYPE == 'twostream':
            flow_frames = []
            # Use the first frame's grayscale version as the initial previous frame.
            prev_gray = cv2.cvtColor(frames_rgb[0], cv2.COLOR_RGB2GRAY)
            for i in range(1, len(frames_rgb)):
                current_gray = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2GRAY)
                flow = calculate_optical_flow(prev_gray, current_gray)
                flow_frames.append(flow)
                prev_gray = current_gray
            
            # Pad the flow list to match the number of RGB frames.
            if flow_frames:
                flow_frames.insert(0, flow_frames[0].copy()) # Duplicate first flow for first frame
            while len(flow_frames) < config.NUM_FRAMES:
                flow_frames.append(np.zeros((config.TARGET_SIZE[0], config.TARGET_SIZE[1], 2), dtype=np.float32))

            # Convert flow frames to a tensor, clip values, and normalize.
            flow_np = np.array(flow_frames[:config.NUM_FRAMES])
            flow_np = np.clip(flow_np, -20, 20) / 20.0
            # Permute to (C, T, H, W) and use float16 for memory efficiency.
            flow_tensor = torch.from_numpy(flow_np).permute(3, 0, 1, 2).to(torch.float16)
            data_to_return['flow'] = flow_tensor

        return data_to_return

    except Exception as e:
        print(f"Error processing video {video_path}: {e}")
        return None
    finally:
        if cap:
            cap.release()

class InMemoryDataset(Dataset):
    """
    A PyTorch Dataset that holds preprocessed data directly in memory.
    It now also carries the original video path for detailed error reporting.
    """
    def __init__(self, data_list, model_type):
        """
        Args:
            data_list (list): A list of tuples, where each tuple is
                              (data_dict, label_idx, video_path).
            model_type (str): The type of model ('3dcnn' or 'twostream').
        """
        self.data_list = data_list
        self.model_type = model_type

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        # Unpack the data, label, and the video path
        data_dict, label, video_path = self.data_list[idx]
        
        if self.model_type == 'twostream':
            # For two-stream models, return (RGB, Flow), label, and path.
            inputs = (data_dict['rgb'], data_dict['flow'])
        else:
            # For 3D-CNN models, return RGB, label, and path.
            inputs = data_dict['rgb']
            
        return inputs, torch.tensor(label, dtype=torch.long), video_path


def plot_and_save_confusion_matrix(true_labels, pred_labels, class_names, output_path):
    """
    Calculates, plots, and saves a confusion matrix heatmap.
    """
    cm = confusion_matrix(true_labels, pred_labels)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix for External Validation Set', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"\nConfusion matrix saved to '{output_path}'")

def generate_and_save_misclassification_report(true_labels, pred_labels, video_paths, class_names, output_path):
    """
    Identifies incorrect predictions and saves them to a CSV file.
    """
    misclassified_data = []
    for i in range(len(true_labels)):
        if true_labels[i] != pred_labels[i]:
            misclassified_data.append({
                'video_path': video_paths[i],
                'true_label': class_names[true_labels[i]],
                'predicted_label': class_names[pred_labels[i]]
            })

    if misclassified_data:
        df = pd.DataFrame(misclassified_data)
        df.to_csv(output_path, index=False)
        print(f"Misclassification report saved to '{output_path}'")
        print("\nExample Misclassified Videos:")
        print(df.head())
    else:
        print("\nNo misclassifications found. Excellent!")


# --- Main Evaluation Script ---

def main():
    """
    Main function to run the entire evaluation pipeline.
    """
    print("--- Starting Evaluation on External Dataset ---")

    # --- 1. Setup and Sanity Checks ---
    if os.path.exists(OUTPUT_DIR):
        print(f"Output directory '{OUTPUT_DIR}' already exists. Removing old results.")
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Results will be saved in: '{OUTPUT_DIR}'")

    if not os.path.exists(EXTERNAL_VIDEO_DIR):
        print(f"Error: External validation data directory not found at '{EXTERNAL_VIDEO_DIR}'")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Trained model not found at '{MODEL_PATH}'")
        return

    # --- 2. Scan for Videos and Create Task List ---
    tasks = []
    class_names = sorted([d for d in os.listdir(EXTERNAL_VIDEO_DIR) if os.path.isdir(os.path.join(EXTERNAL_VIDEO_DIR, d))])
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    
    print("\nScanning for video files...")
    for class_name, label_idx in class_to_idx.items():
        class_dir = os.path.join(EXTERNAL_VIDEO_DIR, class_name)
        for filename in os.listdir(class_dir):
            if filename.lower().endswith(('.mp4', '.avi', '.mov')):
                video_path = os.path.join(class_dir, filename)
                tasks.append((video_path, label_idx))
    
    if not tasks:
        print("No video files found in the specified directory. Exiting.")
        return
        
    print(f"Found {len(tasks)} videos across {len(class_names)} classes.")
    print(f"Class mapping: {class_to_idx}")

    # --- 3. Preprocess Videos in Parallel ---
    print("\nStarting parallel video preprocessing...")
    # num_processes = max(1, multiprocessing.cpu_count() - 2) # Use N-2 cores
    num_processes = 20 # Or set manually
    
    processed_data = []
    with multiprocessing.Pool(processes=num_processes) as pool:
        # Use tqdm to show progress for the parallel processing
        results = list(tqdm(pool.imap(preprocess_video, [t[0] for t in tasks]), total=len(tasks), desc="Preprocessing"))

    # Collect successful results along with their labels and original paths
    for i, data_dict in enumerate(results):
        if data_dict is not None:
            # Append (data, label, path)
            processed_data.append((data_dict, tasks[i][1], tasks[i][0]))
    
    num_successful = len(processed_data)
    num_failed = len(tasks) - num_successful
    print(f"Preprocessing complete. Successfully processed: {num_successful}, Failed/Skipped: {num_failed}.")

    if not processed_data:
        print("No videos were successfully processed. Cannot proceed with evaluation.")
        return

    # --- 4. Load Model ---
    print("\nLoading the trained model...")
    model = get_model(num_classes=config.NUM_CLASSES)
    
    # Load the checkpoint dictionary
    print(f"Loading checkpoint from: {MODEL_PATH}")
    checkpoint = torch.load(MODEL_PATH, map_location=config.DEVICE)
    
    # Extract the model's state_dict from the checkpoint
    print("Extracting model state_dict from checkpoint...")
    model_weights = checkpoint['model']
    
    # Load the weights into the model
    model.load_state_dict(model_weights)
    
    model.to(config.DEVICE)
    model.eval() # Set model to evaluation mode
    print("Model loaded successfully.")

    # --- 5. Create DataLoader ---
    eval_dataset = InMemoryDataset(processed_data, config.MODEL_TYPE)
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.BATCH_SIZE, # Use batch size from config
        shuffle=False, # No need to shuffle for evaluation
        num_workers=config.NUM_WORKERS
    )

    # --- 6. Run Evaluation ---
    print("\nRunning inference on the external validation set...")
    all_preds = []
    all_labels = []
    all_paths = [] # List to store video paths
    
    with torch.no_grad():
        progress_bar = tqdm(eval_loader, desc="Evaluating")
        # The loader now yields inputs, labels, and paths
        for inputs, labels, paths in progress_bar:
            
            # Move data to the configured device and handle data types
            if isinstance(inputs, (list, tuple)): # Handle twostream
                rgb, flow = inputs
                rgb = rgb.to(config.DEVICE, non_blocking=True).float().div(255.0)
                flow = flow.to(config.DEVICE, non_blocking=True).float()
                inputs = (rgb, flow)
            else: # Handle 3dcnn
                inputs = inputs.to(config.DEVICE, non_blocking=True).float().div(255.0)
    
            labels = labels.to(config.DEVICE, non_blocking=True)
    
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
    
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_paths.extend(paths) # Collect the paths for this batch

    # --- 7. Generate and Save Reports ---
    print("\n--- Evaluation Complete. Generating Reports ---")

    # Overall Accuracy
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"\nOverall Accuracy: {accuracy:.4f}")

    # Classification Report (Precision, Recall, F1-Score)
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_path = os.path.join(OUTPUT_DIR, 'classification_report.csv')
    report_df.to_csv(report_path)
    print(f"\nClassification report saved to '{report_path}'")
    print("\nClassification Report:")
    print(pd.DataFrame(report).transpose())

    # Confusion Matrix
    cm_path = os.path.join(OUTPUT_DIR, 'confusion_matrix.png')
    plot_and_save_confusion_matrix(all_labels, all_preds, class_names, cm_path)

    # ** NEW ** Misclassification Report
    misclassified_path = os.path.join(OUTPUT_DIR, 'misclassified_videos.csv')
    generate_and_save_misclassification_report(all_labels, all_preds, all_paths, class_names, misclassified_path)

    print("\n--- Evaluation script finished. ---")


if __name__ == '__main__':
    # Set multiprocessing start method to 'spawn' for CUDA compatibility.
    # This is crucial for systems using GPUs.
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass # The context has already been set.
    
    main()