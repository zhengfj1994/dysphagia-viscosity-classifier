"""
Video Integrity Checker with Auto-Delete Functionality

This script scans all video files in the augmented video directory and checks
their integrity. It can detect:
- Files that don't exist or are empty (0 bytes)
- Files that cannot be opened by OpenCV
- Files with no frames or corrupted frame data

Optionally, it can automatically delete all detected problematic files.

Author: Zhou Weichen
"""

import os
import cv2
from tqdm import tqdm

# --- Configuration for directory to check ---
AUGMENTED_VIDEO_DIR = './videos/videos_training_augmented'


def check_video_file(video_path):
    """
    Check the integrity of a single video file.

    Args:
        video_path (str): Path to the video file to check.

    Returns:
        tuple: (is_valid, message)
            - is_valid (bool): True if video is valid, False otherwise.
            - message (str): Description of the problem if invalid.
    """
    if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        return False, "File doesn't exist or size is 0 bytes"

    cap = None
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return False, "Cannot be opened by OpenCV (isOpened() returns False)"

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < 1:
            return False, f"Video reports total frames as {total_frames}"

        ret, frame = cap.read()
        if not ret:
            return False, "Can be opened but cannot read any frame (read() returns False)"

        return True, "OK"

    except Exception as e:
        return False, f"Unknown exception occurred during checking: {e}"
    finally:
        if cap:
            cap.release()


def main():
    """
    Main function to scan and check all video files in the configured directory.
    """
    print(f"--- Starting integrity check for all video files in '{AUGMENTED_VIDEO_DIR}' ---")

    video_files_to_check = []
    for root, _, files in os.walk(AUGMENTED_VIDEO_DIR):
        for file in files:
            if file.lower().endswith(('.mp4', '.avi', '.mov')):
                video_files_to_check.append(os.path.join(root, file))

    if not video_files_to_check:
        print("No video files found.")
        return

    bad_files = []
    progress_bar = tqdm(video_files_to_check, desc="Checking files")
    for video_path in progress_bar:
        is_valid, message = check_video_file(video_path)
        if not is_valid:
            bad_files.append((video_path, message))

    print("\n--- Check Complete ---")

    if not bad_files:
        print("Congratulations! All video files passed the check, no issues found.")
    else:
        print(f"Found {len(bad_files)} problematic video files:")
        for path, reason in bad_files:
            print(f"  - Path: {path}")
            print(f"    Reason: {reason}")

        # --- Auto-delete functionality ---
        print("\n" + "="*50)
        try:
            # Ask for user confirmation
            confirm = input("Do you want to automatically delete all listed problematic files? "
                          "(Enter 'y' or 'yes' to confirm): ").lower().strip()

            if confirm in ['y', 'yes']:
                print("\nDeleting files...")
                deleted_count = 0
                for path, _ in bad_files:
                    try:
                        os.remove(path)
                        print(f"  Deleted: {path}")
                        deleted_count += 1
                    except OSError as e:
                        print(f"  Failed to delete: {path} (Error: {e})")
                print(f"\nOperation complete. Total deleted: {deleted_count} files.")
            else:
                print("\nDeletion cancelled. No files were modified.")
        except KeyboardInterrupt:
            print("\nOperation interrupted by user. No files were modified.")


if __name__ == '__main__':
    main()
