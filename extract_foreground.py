"""
Foreground Extraction Script with YOLO Segmentation and Parallel Processing

This script performs the first step in the video preprocessing pipeline:
1. Uses YOLOv8 segmentation model to extract foreground from training videos
2. Generates two separate video outputs for each training video:
   - Foreground video (with background removed)
   - Binary mask video (segmentation mask)
3. Splits dataset into train/val sets using stratified sampling
4. For validation set, directly copies original videos without processing
5. Uses parallel processing for efficiency

The extracted foreground videos will be used for data augmentation with
different backgrounds in the next step.

Author: Zhou Weichen
"""

import os
import cv2
import numpy as np
import shutil
from tqdm import tqdm
from ultralytics import YOLO
import torch
from sklearn.model_selection import train_test_split
import multiprocessing
from functools import partial

import config


# --- Parallel Processing Core Components ---

# 1. Global model variable
g_yolo_model = None


# 2. Worker initialization function
def init_worker():
    """
    Called when each subprocess starts to independently load YOLO model for that process.
    """
    global g_yolo_model
    g_yolo_model = YOLO(config.YOLO_MODEL_PATH).to(config.DEVICE)


# 3. Batch processing function
def process_and_write_batch(batch_data, yolo_model, out_fg, out_mask):
    """
    Process a small batch of frames, perform YOLO inference, and write results
    directly to corresponding video files.

    Args:
        batch_data (list): List of dictionaries containing frame data.
        yolo_model: Loaded YOLO model instance.
        out_fg: VideoWriter for foreground output.
        out_mask: VideoWriter for mask output.
    """
    frames_bgr = [item['bgr'] for item in batch_data]
    frames_rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames_bgr]

    # Perform inference on current batch
    results = yolo_model(frames_rgb, verbose=False)

    for i, res in enumerate(results):
        h, w, _ = frames_bgr[i].shape
        original_frame = frames_bgr[i]

        if res.masks is not None and len(res.masks.data) > 0:
            # Get mask (single channel, 0 or 1)
            mask_tensor = torch.any(res.masks.data, dim=0).cpu().numpy()
            mask = cv2.resize(mask_tensor.astype(np.uint8), (w, h),
                            interpolation=cv2.INTER_NEAREST)

            # Generate foreground frame (foreground = original frame * mask)
            frame_fg = original_frame * np.expand_dims(mask, axis=-1)
            out_fg.write(frame_fg.astype(np.uint8))

            # Generate mask frame (3-channel grayscale)
            mask_frame = cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2BGR)
            out_mask.write(mask_frame)
        else:
            # If no foreground detected, write black frames
            black_frame = np.zeros_like(original_frame)
            out_fg.write(black_frame)
            out_mask.write(black_frame)


# 4. Main worker function (called by each subprocess)
def extract_matted_videos_worker(task_args, yolo_batch_size):
    """
    Core worker function logic: open video, process in batches, write to two output videos.

    Args:
        task_args (tuple): Contains (video_path, fg_output_path, mask_output_path).
        yolo_batch_size (int): Batch size for YOLO inference.
    """
    video_path, fg_output_path, mask_output_path = task_args
    global g_yolo_model

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Warning: Video {video_path} cannot be opened, skipping.")
            return

        # Get video dimensions
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Create two separate VideoWriters
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out_fg = cv2.VideoWriter(fg_output_path, fourcc, 30, (w, h))
        out_mask = cv2.VideoWriter(mask_output_path, fourcc, 30, (w, h))

        frame_buffer = []
        frame_index = 0
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                if frame_buffer:  # Process last batch
                    process_and_write_batch(frame_buffer, g_yolo_model, out_fg, out_mask)
                break

            frame_buffer.append({'bgr': frame_bgr, 'index': frame_index})
            frame_index += 1

            if len(frame_buffer) >= yolo_batch_size:
                process_and_write_batch(frame_buffer, g_yolo_model, out_fg, out_mask)
                frame_buffer = []  # Clear buffer

        cap.release()
        out_fg.release()
        out_mask.release()

    except Exception as e:
        print(f"Error occurred while processing video {video_path}: {e}")


def main():
    """
    Main function that coordinates the entire foreground extraction pipeline.
    """
    print("--- Step 1: Starting Foreground and Mask Extraction (Robust Parallel Version) ---")
    print(f"Using device: {config.DEVICE} for computation.")

    os.makedirs(config.MATTED_DATA_DIR, exist_ok=True)
    print("Created new foreground data directory.")

    # --- Task Preparation ---
    all_videos, all_labels = [], []
    for class_name in sorted(os.listdir(config.VIDEO_DATA_DIR)):
        class_path = os.path.join(config.VIDEO_DATA_DIR, class_name)
        if os.path.isdir(class_path):
            for filename in os.listdir(class_path):
                if filename.lower().endswith(('.mp4', '.avi', '.mov')):
                    all_videos.append(os.path.join(class_path, filename))
                    all_labels.append(class_name)

    train_videos, val_videos, train_labels, val_labels = train_test_split(
        all_videos, all_labels, test_size=0.2, random_state=42, stratify=all_labels
    )

    # --- Part 1: Prepare matting tasks for training set (with skip logic) ---
    print("\n--- Preparing matting tasks for [Training Set] (will skip completed ones) ---")
    tasks = []
    skipped_train_count = 0
    for video_path, label in tqdm(zip(train_videos, train_labels),
                                  total=len(train_videos),
                                  desc="Checking training tasks"):
        original_filename = os.path.splitext(os.path.basename(video_path))[0]
        fg_filename = f"{original_filename}_fg.avi"
        mask_filename = f"{original_filename}_mask.avi"
        output_class_dir = os.path.join(config.MATTED_DATA_DIR, 'train', label)

        fg_output_path = os.path.join(output_class_dir, fg_filename)
        mask_output_path = os.path.join(output_class_dir, mask_filename)

        # Check: if both foreground and mask videos exist, skip
        if os.path.exists(fg_output_path) and os.path.exists(mask_output_path):
            skipped_train_count += 1
            continue

        os.makedirs(output_class_dir, exist_ok=True)
        tasks.append((video_path, fg_output_path, mask_output_path))

    print(f"Training set task preparation complete:")
    print(f"  - {len(tasks)} new matting tasks.")
    print(f"  - Skipped {skipped_train_count} videos (results already exist).")

    # --- Part 2: Directly copy validation set videos (with skip logic) ---
    print("\n--- [Directly copying] validation set original videos (will skip existing ones) ---")
    copied_count = 0
    skipped_val_count = 0
    for video_path, label in tqdm(zip(val_videos, val_labels),
                                  total=len(val_videos),
                                  desc="Checking and copying validation set"):
        original_filename = os.path.basename(video_path)
        output_class_dir = os.path.join(config.MATTED_DATA_DIR, 'val', label)
        destination_path = os.path.join(output_class_dir, original_filename)

        # Check: if target file already exists, skip
        if os.path.exists(destination_path):
            skipped_val_count += 1
            continue

        try:
            os.makedirs(output_class_dir, exist_ok=True)
            shutil.copy2(video_path, destination_path)
            copied_count += 1
        except Exception as e:
            print(f"Failed to copy file {video_path}: {e}")

    print(f"Validation set copy complete:")
    print(f"  - Newly copied {copied_count} videos.")
    print(f"  - Skipped {skipped_val_count} videos (files already exist).")

    # --- Part 3: Execute parallel matting tasks for training set ---
    if not tasks:
        print("\nAll training tasks already completed, no parallel processing needed.")
    else:
        num_processes = 4
        yolo_batch_size = 32
        tasks_per_child = 10
        print(f"\nTotal {len(tasks)} new training videos to process...")
        print(f"Will use {num_processes} subprocesses for parallel processing.")
        print(f"Each process has YOLO batch size of {yolo_batch_size}, "
              f"restarts after processing {tasks_per_child} tasks.")
        worker_func = partial(extract_matted_videos_worker, yolo_batch_size=yolo_batch_size)
        with multiprocessing.Pool(processes=num_processes, initializer=init_worker,
                                 maxtasksperchild=tasks_per_child) as pool:
            list(tqdm(pool.imap_unordered(worker_func, tasks), total=len(tasks),
                     desc="Extracting foreground & mask"))
        print("\n--- All new [Training Set] video foreground and mask extraction complete! ---")

    print("\n--- Step 1 all operations complete! ---")


if __name__ == '__main__':
    # Set start method to 'spawn' for CUDA multiprocessing compatibility
    multiprocessing.set_start_method('spawn', force=True)
    main()
