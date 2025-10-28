"""
Utility Functions for Video Processing and Data Augmentation

This module provides helper functions for:
- Video frame loading and sampling
- Background image selection
- Foreground segmentation with YOLO
- Optical flow calculation

Author: Zhou Weichen
"""

import cv2
import numpy as np
import os
import random
import torch
from ultralytics.engine.results import Results


def load_video_frames(video_path: str, num_frames: int, frame_skip: int = 1,
                      target_size: tuple = (224, 224)) -> list:
    """
    Load a specified number of frames from a video file.

    Args:
        video_path (str): Path to the video file.
        num_frames (int): Desired total number of frames to load.
        frame_skip (int): Frame sampling interval. For example, 2 means take every other frame.
        target_size (tuple): Target size (height, width) for resizing each frame.

    Returns:
        list: List containing processed RGB image frames (as NumPy arrays).
              If video has insufficient frames, pads by repeating the last frame.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Warning: Unable to open video file {video_path}")
        # If unable to open, return black frames as fallback
        black_frame = np.zeros((*target_size, 3), dtype=np.uint8)
        return [black_frame] * num_frames

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    # If video has too few frames, return directly
    if total_frames < 1:
        cap.release()
        print(f"Warning: Video file {video_path} is empty or corrupted.")
        black_frame = np.zeros((*target_size, 3), dtype=np.uint8)
        return [black_frame] * num_frames

    # For increased randomness, randomly select video's starting sampling point
    max_start_frame = total_frames - (num_frames * frame_skip)
    start_frame = random.randint(0, max(0, max_start_frame))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_count = 0
    while len(frames) < num_frames:
        ret, frame = cap.read()
        if not ret:
            # If video ends prematurely, break loop
            break

        # Apply frame skip logic
        if frame_count % frame_skip == 0:
            # Convert OpenCV default BGR format to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Resize frame
            if target_size:
                frame = cv2.resize(frame, (target_size[1], target_size[0]),
                                  interpolation=cv2.INTER_AREA)
            frames.append(frame)

        frame_count += 1

    cap.release()

    # If loaded frames are less than num_frames, pad by copying last frame
    while len(frames) > 0 and len(frames) < num_frames:
        frames.append(frames[-1].copy())

    # Check again, if list is still empty, return black frames
    if not frames:
        black_frame = np.zeros((*target_size, 3), dtype=np.uint8)
        return [black_frame] * num_frames

    return frames


def get_random_background(background_dir: str, target_size: tuple) -> np.ndarray:
    """
    Randomly select a background image from specified directory and resize it.

    Args:
        background_dir (str): Path to folder containing background images.
        target_size (tuple): Target size (height, width).

    Returns:
        np.ndarray: Background image as NumPy array.
    """
    bg_files = [os.path.join(background_dir, f) for f in os.listdir(background_dir)
                if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not bg_files:
        # If no background images found, return gray background as fallback
        print("Warning: No background images found. Will use gray background.")
        return np.full((*target_size, 3), 128, dtype=np.uint8)

    bg_path = random.choice(bg_files)
    # Use OpenCV to open image and convert to RGB
    background = cv2.imread(bg_path)
    background = cv2.cvtColor(background, cv2.COLOR_BGR2RGB)
    background = cv2.resize(background, (target_size[1], target_size[0]),
                           interpolation=cv2.INTER_LANCZOS4)
    return background


def get_foreground_mask_yolo(frame_rgb: np.ndarray, yolo_model) -> np.ndarray:
    """
    Use YOLOv8 segmentation model to obtain foreground mask (e.g., spoon and liquid).

    Args:
        frame_rgb (np.ndarray): Input RGB image frame.
        yolo_model: Loaded YOLOv8 model instance.

    Returns:
        np.ndarray: Boolean mask, True represents foreground regions.
    """
    # Run model inference, verbose=False avoids printing too much info to console
    results: list[Results] = yolo_model(frame_rgb, verbose=False)

    # Check if inference results contain masks
    if results[0].masks is None or len(results[0].masks.data) == 0:
        # If no objects detected, return all-black (all-False) mask
        return np.zeros(frame_rgb.shape[:2], dtype=bool)

    # results[0].masks.data is an (N, H, W) tensor where N is number of detected objects
    # We use torch.any(dim=0) to merge all object masks into one
    combined_mask_tensor = torch.any(results[0].masks.data, dim=0).cpu().numpy()

    # YOLO mask output size may not exactly match original image, need to resize to ensure consistency
    # Use nearest neighbor interpolation (INTER_NEAREST) to maintain mask binary nature
    final_mask = cv2.resize(
        combined_mask_tensor.astype(np.uint8),
        (frame_rgb.shape[1], frame_rgb.shape[0]),  # (width, height)
        interpolation=cv2.INTER_NEAREST
    )

    return final_mask.astype(bool)


def calculate_optical_flow(prev_frame_gray: np.ndarray,
                           current_frame_gray: np.ndarray) -> np.ndarray:
    """
    Calculate dense optical flow between two grayscale frames (Farneback algorithm).

    Args:
        prev_frame_gray (np.ndarray): Previous frame's grayscale image.
        current_frame_gray (np.ndarray): Current frame's grayscale image.

    Returns:
        np.ndarray: Array containing optical flow (x, y) components with shape (height, width, 2).
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev=prev_frame_gray,
        next=current_frame_gray,
        flow=None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )
    return flow


def load_all_video_frames(video_path: str) -> list:
    """
    Load ALL frames from a video file without sampling or skipping.

    Args:
        video_path (str): Path to the video file.

    Returns:
        list: List containing original BGR image frames (as NumPy arrays).
              Returns empty list if video cannot be opened or is empty.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Warning: Unable to open video file {video_path}")
        return []

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames
