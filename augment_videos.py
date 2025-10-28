"""
Video Augmentation Script with Background Replacement and Data Augmentation

This script performs the second step in the video preprocessing pipeline:
1. Combines foreground videos with random background images
2. Applies various data augmentations (rotation, crop, color jitter, etc.)
3. Ensures temporal consistency across all frames in a video
4. Generates multiple augmented versions of each training video
5. Uses parallel processing for efficiency

The augmented videos are used for training deep learning models.

Author: Zhou Weichen
"""

import os
import cv2
import numpy as np
import shutil
from tqdm import tqdm
os.environ['ALBUMENTATIONS_CHECK_VERSION'] = '0'
import albumentations as A
import multiprocessing
from functools import partial
import random
import time

import config
from utils import get_random_background


def shrink_foreground(fg_img, mask_img, scale_factor):
    """
    Shrink foreground and mask by a fixed scale factor and place them in the
    center of a canvas with original dimensions.

    This function now receives a determined scale_factor instead of a range
    to ensure reproducibility of the transformation.

    Args:
        fg_img (np.ndarray): Foreground image (H, W, C).
        mask_img (np.ndarray): Mask image (H, W).
        scale_factor (float): A fixed scaling ratio, e.g., 0.75.

    Returns:
        tuple: Processed foreground and mask (new_fg, new_mask).
    """
    h, w, _ = fg_img.shape

    # Calculate new dimensions after scaling
    new_h, new_w = int(h * scale_factor), int(w * scale_factor)
    new_h, new_w = max(1, new_h), max(1, new_w)

    # Shrink foreground and mask
    shrunk_fg = cv2.resize(fg_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    shrunk_mask = cv2.resize(mask_img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    # Create black (zero) canvas with original dimensions
    new_fg = np.zeros_like(fg_img)
    new_mask = np.zeros_like(mask_img)

    # Calculate paste position (center it)
    y_offset = (h - new_h) // 2
    x_offset = (w - new_w) // 2

    # Paste shrunken content to canvas center
    new_fg[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = shrunk_fg
    new_mask[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = shrunk_mask

    return new_fg, new_mask


def init_worker_random_seed():
    """
    This function is called by each subprocess at startup via initializer.
    Purpose is to set a unique random seed for each independent subprocess.
    """
    unique_number = int(time.time() * 1000) + os.getpid()
    seed = unique_number % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def build_augmentations(cfg, target_size):
    """
    Build albumentations data augmentation pipeline.

    Args:
        cfg (dict): Augmentation configuration dictionary.
        target_size (tuple): Target frame size (height, width).

    Returns:
        A.ReplayCompose: Augmentation pipeline that can replay transformations.
    """
    transform_list = []

    if cfg['random_resized_crop']['enable']:
        transform_list.append(A.RandomResizedCrop(
            size=target_size,
            scale=cfg['random_resized_crop']['scale'],
            ratio=cfg['random_resized_crop']['ratio'],
            p=cfg['random_resized_crop']['p']))

    transform_list.append(A.Resize(height=target_size[0], width=target_size[1]))

    if cfg['rotate']['enable']:
        transform_list.append(A.Rotate(limit=cfg['rotate']['limit'],
                                       p=cfg['rotate']['p']))
    if cfg['horizontal_flip']['enable']:
        transform_list.append(A.HorizontalFlip(p=cfg['horizontal_flip']['p']))
    if cfg['color_jitter']['enable']:
        transform_list.append(A.ColorJitter(
            brightness=cfg['color_jitter']['brightness'],
            contrast=cfg['color_jitter']['contrast'],
            saturation=cfg['color_jitter']['saturation'],
            hue=cfg['color_jitter']['hue'],
            p=cfg['color_jitter']['p']))
    if cfg['gauss_noise']['enable']:
        transform_list.append(A.GaussNoise(std_range=cfg['gauss_noise']['std_range'],
                                           p=cfg['gauss_noise']['p']))

    return A.ReplayCompose(transform_list)


def composite_and_augment_worker(task_args):
    """
    Core worker function called independently by each subprocess.
    Modified to ensure temporal consistency for custom augmentations
    (such as foreground shrinking).

    Args:
        task_args (tuple): Contains (fg_video_path, mask_video_path, output_path).
    """
    aug_pipeline = build_augmentations(config.AUGMENTATION_CONFIG, config.TARGET_SIZE)
    aug_pipeline.add_targets({'background': 'image'})

    fg_video_path, mask_video_path, output_path = task_args

    cap_fg, cap_mask, out = None, None, None

    try:
        cap_fg = cv2.VideoCapture(fg_video_path)
        cap_mask = cv2.VideoCapture(mask_video_path)
        if not cap_fg.isOpened() or not cap_mask.isOpened():
            print(f"Warning: Unable to open foreground or mask video {fg_video_path}, skipping.")
            return

        w, h = config.TARGET_SIZE[1], config.TARGET_SIZE[0]
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_path, fourcc, 30, (w, h))

        ret_fg, first_fg_frame = cap_fg.read()
        if not ret_fg:
            return
        orig_h, orig_w, _ = first_fg_frame.shape
        cap_fg.set(cv2.CAP_PROP_POS_FRAMES, 0)
        background_rgb = get_random_background(config.BACKGROUND_DIR, (orig_h, orig_w))

        # --- Core modification: Pre-determine all random parameters for current video ---
        # 1. Albumentations random parameters will be recorded in replay_params when processing first frame
        replay_params = None

        # 2. Custom augmentation "foreground shrinking" random parameters are determined once here
        should_shrink_this_video = False
        shrink_scale_factor = 1.0  # Default is 1.0, meaning no scaling

        shrink_cfg = config.AUGMENTATION_CONFIG.get('foreground_shrink', {})
        # Decide once whether to apply shrinking for this video
        if shrink_cfg.get('enable') and random.random() < shrink_cfg.get('p', 0.5):
            should_shrink_this_video = True
            # If shrinking, decide the specific scale factor once
            scale_range = shrink_cfg.get('scale_range', (0.7, 0.9))
            shrink_scale_factor = random.uniform(scale_range[0], scale_range[1])
        # --- Modification end ---

        while True:
            ret_fg, fg_frame_bgr = cap_fg.read()
            ret_mask, mask_frame_bgr = cap_mask.read()
            if not ret_fg or not ret_mask:
                break

            fg_frame_rgb = cv2.cvtColor(fg_frame_bgr, cv2.COLOR_BGR2RGB)
            mask = cv2.cvtColor(mask_frame_bgr, cv2.COLOR_BGR2GRAY)

            # Apply consistent albumentations data augmentation
            if replay_params is None:
                aug_data = aug_pipeline(image=fg_frame_rgb, mask=mask,
                                       background=background_rgb)
                replay_params = aug_data['replay']
            else:
                aug_data = A.ReplayCompose.replay(replay_params, image=fg_frame_rgb,
                                                 mask=mask, background=background_rgb)

            aug_fg_rgb, aug_mask, aug_bg_rgb = aug_data['image'], aug_data['mask'], aug_data['background']

            # --- Core modification: Apply pre-calculated random parameters ---
            # (Optional) Apply foreground random shrinking
            # No random decision here, directly use pre-determined should_shrink_this_video
            if should_shrink_this_video:
                # Pass pre-calculated shrink_scale_factor to function
                aug_fg_rgb, aug_mask = shrink_foreground(
                    aug_fg_rgb,
                    aug_mask,
                    shrink_scale_factor
                )
            # --- Modification end ---

            # Alpha blending to composite final frame
            aug_mask_3d = np.expand_dims(aug_mask, axis=-1) / 255.0
            final_frame_rgb = (aug_fg_rgb * aug_mask_3d + aug_bg_rgb * (1 - aug_mask_3d)).astype(np.uint8)

            # Write processed frame to file
            final_frame_bgr = cv2.cvtColor(final_frame_rgb, cv2.COLOR_RGB2BGR)
            out.write(final_frame_bgr)

    except Exception as e:
        print(f"Critical error occurred while processing video {fg_video_path}: {e}")
    finally:
        if cap_fg:
            cap_fg.release()
        if cap_mask:
            cap_mask.release()
        if out:
            out.release()


def main():
    """
    Main function that coordinates the entire augmentation pipeline.
    """
    print("\n--- Step 2: Starting Foreground-Background Compositing and Data Augmentation ---")

    os.makedirs(config.AUGMENTED_VIDEO_DIR, exist_ok=True)

    source_dir = os.path.join(config.MATTED_DATA_DIR, 'train')
    target_dir = os.path.join(config.AUGMENTED_VIDEO_DIR, 'train')
    os.makedirs(target_dir, exist_ok=True)

    tasks = []
    skipped_count = 0
    multiplier = config.AUGMENTATION_CONFIG.get('multiplier', 1)

    print("Preparing augmentation task list (will skip all existing augmented results)...")

    class_names = sorted([d for d in os.listdir(source_dir)
                         if os.path.isdir(os.path.join(source_dir, d))])

    for class_name in class_names:
        class_path = os.path.join(source_dir, class_name)
        output_class_dir = os.path.join(target_dir, class_name)
        os.makedirs(output_class_dir, exist_ok=True)

        for filename in os.listdir(class_path):
            if not filename.endswith('_fg.avi'):
                continue

            original_filename_base = filename.replace('_fg.avi', '')
            all_augmented_files_exist = True

            for i in range(multiplier):
                expected_filename = f"{original_filename_base}_aug_{i:03d}.avi"
                expected_output_path = os.path.join(output_class_dir, expected_filename)
                if not os.path.exists(expected_output_path):
                    all_augmented_files_exist = False
                    break

            if all_augmented_files_exist:
                skipped_count += 1
                continue

            fg_video_path = os.path.join(class_path, filename)
            mask_video_path = fg_video_path.replace('_fg.avi', '_mask.avi')
            if not os.path.exists(mask_video_path):
                print(f"Warning: Found foreground {fg_video_path} but cannot find "
                      f"corresponding mask {mask_video_path}, skipping.")
                continue

            for i in range(multiplier):
                new_filename = f"{original_filename_base}_aug_{i:03d}.avi"
                output_path = os.path.join(output_class_dir, new_filename)
                tasks.append((fg_video_path, mask_video_path, output_path))

    print(f"Task list preparation complete.")
    print(f"  - Will generate/overwrite {len(tasks)} augmented videos.")
    print(f"  - Skipped {skipped_count} original videos (results already complete).")

    val_matted_dir = os.path.join(config.MATTED_DATA_DIR, 'val')
    val_augmented_dir = os.path.join(config.AUGMENTED_VIDEO_DIR, 'val')
    if os.path.exists(val_matted_dir) and not os.path.exists(val_augmented_dir):
        print("\nCopying validation set foreground and mask videos...")
        shutil.copytree(val_matted_dir, val_augmented_dir)
        print("Validation set copy complete.")
    elif os.path.exists(val_augmented_dir):
        print("\nValidation set directory already exists, skipping copy.")
    else:
        print("\nMatted validation set directory not found, skipping copy.")

    if not tasks:
        print("\nAll tasks already complete, no augmentation compositing needed. Exiting.")
        return

    num_processes = 32
    tasks_per_child = 20

    print(f"\nWill launch {num_processes} parallel processes for augmentation compositing.")
    print(f"Each process will automatically restart after processing {tasks_per_child} "
          f"videos to free memory.")

    with multiprocessing.Pool(
        processes=num_processes,
        initializer=init_worker_random_seed,
        maxtasksperchild=tasks_per_child
    ) as pool:
        list(tqdm(pool.imap_unordered(composite_and_augment_worker, tasks),
                 total=len(tasks), desc="Augmentation compositing"))

    print("\n--- All training data augmentation compositing complete! ---")


if __name__ == '__main__':
    if multiprocessing.get_start_method(allow_none=True) != 'spawn':
        multiprocessing.set_start_method('spawn', force=True)
    main()
