"""
Video Preprocessing Script with Parallel Processing and Integrity Validation

This script preprocesses video files for deep learning model training by:
1. Sampling frames from videos at specified intervals
2. Converting frames to RGB tensors
3. Calculating optical flow for two-stream models (if enabled)
4. Saving preprocessed data as PyTorch tensor files (.pt)

Features:
- Parallel processing with multiprocessing for speed
- File integrity validation to skip corrupted files
- Resume capability to avoid reprocessing existing valid files
- Optional clean mode to start fresh

Author: Zhou Weichen
"""

import os
import cv2
import numpy as np
import torch
from tqdm import tqdm
import shutil
import random
import multiprocessing
import pickle
import argparse

# Import global settings from configuration file
import config
# Import utility functions from utils module
from utils import calculate_optical_flow


# -----------------------------------------------------------------------------
# File Integrity Validation Function
# -----------------------------------------------------------------------------
def is_file_valid(file_path):
    """
    Check if a .pt file exists and can be successfully loaded by torch.

    This is more reliable than just checking file existence, as it can catch
    files that were corrupted due to unexpected interruptions.

    Args:
        file_path (str): Path to the .pt file to check.

    Returns:
        bool: True if the file is valid and loadable, False otherwise.
    """
    # Quick check: does file exist and is non-empty?
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        return False

    # Core check: attempt to load the file
    try:
        # Try loading the file. We don't need to use the loaded data,
        # the operation itself validates the file.
        # map_location='cpu' avoids unnecessary GPU memory usage.
        torch.load(file_path, map_location='cpu')
        return True  # File loaded successfully, it's valid
    except (EOFError, RuntimeError, pickle.UnpicklingError) as e:
        # Common exceptions for corrupted files
        print(f"Warning: File '{os.path.basename(file_path)}' is corrupted and will be reprocessed. Error: {e}")
        try:
            os.remove(file_path)  # Delete corrupted file
            print(f"Deleted corrupted file: '{os.path.basename(file_path)}'")
        except OSError as oe:
            print(f"Error: Unable to delete corrupted file '{file_path}'. Error: {oe}")
        return False  # File is invalid


# -----------------------------------------------------------------------------
# Parallel Task Wrapper Function
# -----------------------------------------------------------------------------
def process_video_task(task_args):
    """
    Wrapper function designed for multiprocessing pool workers.

    This function receives a tuple containing task parameters, unpacks them,
    and passes them along with fixed configuration parameters to the core
    video processing function. This design is necessary to adapt to
    multiprocessing.Pool.imap_unordered, which can only pass a single argument
    to worker functions.

    Args:
        task_args (tuple): A tuple containing (video_path, output_path).
    """
    video_path, output_path = task_args
    try:
        # Call the core processing function with all necessary parameters
        process_and_save_tensor_optimized(
            video_path=video_path,
            output_path=output_path,
            num_frames=config.NUM_FRAMES,
            frame_skip=config.FRAME_SKIP,
            target_size=config.TARGET_SIZE,
            model_type=config.MODEL_TYPE
        )
    except Exception as e:
        # In parallel environments, catching and reporting individual task
        # exceptions is crucial
        print(f"Worker process failed while processing {video_path}. Error: {e}")


# -----------------------------------------------------------------------------
# Core Video Processing Function
# -----------------------------------------------------------------------------
def process_and_save_tensor_optimized(video_path, output_path, num_frames,
                                     frame_skip, target_size, model_type):
    """
    Read a single video file, perform sampling and preprocessing, and save it
    as a PyTorch tensor file (.pt) in a storage-efficient manner.

    All logic and optimizations (resource management, storage optimization) are
    preserved and will be executed independently in each parallel process.

    Args:
        video_path (str): Path to input video file.
        output_path (str): Path where the .pt file will be saved.
        num_frames (int): Number of frames to sample from the video.
        frame_skip (int): Frame sampling interval (e.g., 1 = every frame,
                         2 = every other frame).
        target_size (tuple): Target frame size (height, width).
        model_type (str): Model type ('3dcnn' or 'twostream'), determines
                         whether to compute optical flow.
    """
    cap = None
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Warning: Unable to open video file: {video_path}, skipping.")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < num_frames:
            print(f"Warning: Video '{video_path}' has insufficient frames ({total_frames}), skipping.")
            return

        frames_rgb = []
        max_start_frame = total_frames - (num_frames * frame_skip)
        start_frame_idx = random.randint(0, max(0, max_start_frame))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame_idx)
        frames_read_count = 0

        while len(frames_rgb) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frames_read_count % frame_skip == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_rgb = cv2.resize(frame_rgb, (target_size[1], target_size[0]),
                                      interpolation=cv2.INTER_AREA)
                frames_rgb.append(frame_rgb)
            frames_read_count += 1

        if not frames_rgb:
            print(f"Warning: Unable to sample any valid frames from '{video_path}', skipping.")
            return

        # Pad with last frame if insufficient frames were sampled
        while len(frames_rgb) < num_frames:
            frames_rgb.append(frames_rgb[-1].copy())

        # Convert to numpy array and create RGB tensor
        frames_np = np.array(frames_rgb, dtype=np.uint8)
        rgb_tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2)
        rgb_tensor = rgb_tensor.permute(1, 0, 2, 3)
        rgb_tensor = rgb_tensor.to(torch.uint8)

        data_to_save = {'rgb': rgb_tensor}

        # Calculate optical flow for two-stream models
        if model_type == 'twostream':
            flow_frames = []
            prev_gray = cv2.cvtColor(frames_rgb[0], cv2.COLOR_RGB2GRAY)
            for i in range(1, len(frames_rgb)):
                current_gray = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2GRAY)
                flow = calculate_optical_flow(prev_gray, current_gray)
                flow_frames.append(flow)
                prev_gray = current_gray

            if flow_frames:
                flow_frames.insert(0, flow_frames[0].copy())
            while len(flow_frames) < num_frames:
                flow_frames.append(np.zeros((target_size[0], target_size[1], 2),
                                           dtype=np.float32))

            flow_np = np.array(flow_frames[:num_frames])
            flow_np = np.clip(flow_np, -20, 20) / 20.0
            flow_tensor = torch.from_numpy(flow_np).permute(3, 0, 1, 2)
            flow_tensor = flow_tensor.to(torch.float16)
            data_to_save['flow'] = flow_tensor

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        torch.save(data_to_save, output_path)

    except Exception as e:
        print(f"Error occurred while processing {video_path}: {e}")
    finally:
        if cap:
            cap.release()


# -----------------------------------------------------------------------------
# Main Function with Parallel Processing and Integrity Validation
# -----------------------------------------------------------------------------
def main(clean_mode=False):
    """
    Main execution function, refactored to implement parallel processing and
    file integrity validation.

    Workflow:
    1. Clean or validate old data directory.
    2. Task Collection: Scan all video files and package processing information
       (input/output paths) into tasks, adding them to a task list.
    3. Parallel Execution: Set up a process pool (typically using N-1 CPU cores)
       and distribute tasks to it. The pool automatically assigns tasks to
       idle processes.
    4. Progress Tracking: Use tqdm to monitor completion progress of all
       parallel tasks.

    Args:
        clean_mode (bool): If True, delete existing preprocessed directory and
                          start fresh. If False, skip valid existing files.
    """
    print("\n--- Step 2: Video Preprocessing and Tensor Saving (Parallel + Validation) ---")

    # Step 1: Clean or ensure directory exists
    if clean_mode:
        if os.path.exists(config.PREPROCESSED_DATA_DIR):
            print(f"Clean mode enabled. Removing old preprocessed directory '{config.PREPROCESSED_DATA_DIR}'...")
            shutil.rmtree(config.PREPROCESSED_DATA_DIR)
        os.makedirs(config.PREPROCESSED_DATA_DIR, exist_ok=True)
        print("Created new preprocessed data directory.")
    else:
        print(f"Ensuring preprocessed directory '{config.PREPROCESSED_DATA_DIR}' exists...")
        os.makedirs(config.PREPROCESSED_DATA_DIR, exist_ok=True)
        print("Directory ready. Will skip valid files and reprocess corrupted or missing ones.")

    # Step 2: Collect all tasks to process
    print("Scanning and validating all files, collecting tasks to process...")
    tasks = []
    total_videos_found = 0

    # Collect all video paths first
    all_video_paths = []
    for split in ['train', 'val']:
        source_split_dir = os.path.join(config.AUGMENTED_VIDEO_DIR, split)
        if not os.path.isdir(source_split_dir):
            continue
        for class_name in sorted(os.listdir(source_split_dir)):
            class_path = os.path.join(source_split_dir, class_name)
            if os.path.isdir(class_path):
                video_files = [f for f in os.listdir(class_path)
                             if f.lower().endswith(('.mp4', '.avi', '.mov'))]
                for filename in video_files:
                    all_video_paths.append(os.path.join(class_path, filename))

    if not all_video_paths:
        print("No video files found. Exiting.")
        return

    for video_path in tqdm(all_video_paths, desc="Scanning & validating files"):
        total_videos_found += 1
        split = os.path.basename(os.path.dirname(os.path.dirname(video_path)))
        class_name = os.path.basename(os.path.dirname(video_path))
        filename = os.path.basename(video_path)

        output_filename = os.path.splitext(filename)[0] + '.pt'
        output_path = os.path.join(config.PREPROCESSED_DATA_DIR, split,
                                  class_name, output_filename)

        # Ensure target subdirectory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Use validation function (skip if clean mode or file is invalid)
        if clean_mode or not is_file_valid(output_path):
            tasks.append((video_path, output_path))

    print(f"\nScan complete! Found {total_videos_found} videos total, "
          f"{len(tasks)} need to be processed or reprocessed.")

    if not tasks:
        print("All videos have been processed and files are valid. No new tasks needed. Exiting.")
        return

    # Step 3: Use multiprocessing pool for parallel execution
    num_processes = 25
    print(f"Will launch {num_processes} parallel worker processes to handle remaining tasks...")

    with multiprocessing.Pool(processes=num_processes) as pool:
        list(tqdm(pool.imap_unordered(process_video_task, tasks),
                 total=len(tasks), desc="Parallel preprocessing"))

    print(f"\n--- All pending video preprocessing complete! Data updated to '{config.PREPROCESSED_DATA_DIR}' ---")


# Execute main() function when this script is run directly
if __name__ == '__main__':
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Preprocess video data for deep learning training'
    )
    parser.add_argument(
        '--clean',
        action='store_true',
        help='Clean mode: delete existing preprocessed data and start fresh'
    )
    args = parser.parse_args()

    # IMPORTANT: When using multiprocessing, especially on non-Linux systems
    # (such as Windows, macOS), it is essential to place main logic within
    # if __name__ == '__main__': block. This prevents child processes from
    # accidentally re-importing and executing parent process code, avoiding
    # infinite loops or other errors.
    # Set start method to 'spawn' for better cross-platform compatibility.
    multiprocessing.set_start_method('spawn', force=True)
    main(clean_mode=args.clean)
