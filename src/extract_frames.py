import cv2
import os
import argparse
from pathlib import Path

def extract_frames(video_path, output_dir, fps_interval=1):
    """
    Extract frames from a single video file.
    
    video_path   : path to the input video file
    output_dir   : folder where extracted frames will be saved
    fps_interval : extract 1 frame every N seconds (default: 1)
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Open the video file
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"  ERROR: Could not open {video_path}")
        return 0

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)          # frames per second of the video
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    # How many frames to skip between each save
    frame_interval = max(1, int(fps * fps_interval))

    frame_count = 0
    saved_count = 0
    video_name = Path(video_path).stem       # filename without extension

    while True:
        ret, frame = cap.read()              # read next frame
        if not ret:
            break                            # end of video

        # Save frame only at every interval
        if frame_count % frame_interval == 0:
            frame_filename = f"{video_name}_frame{saved_count:04d}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    return saved_count


def process_dataset(input_dir, output_dir, label, fps_interval=1):
    """
    Process all videos in a folder and save frames to output_dir.
    
    input_dir  : folder containing .mp4 videos
    output_dir : destination folder (e.g. data/train/real)
    label      : 'real' or 'fake' — just for display
    """
    input_path = Path(input_dir)
    video_files = list(input_path.glob("*.mp4"))

    if not video_files:
        print(f"  No .mp4 files found in {input_dir}")
        return

    print(f"\nProcessing {len(video_files)} {label} videos from {input_dir}")
    print(f"Saving frames to: {output_dir}\n")

    total_saved = 0

    for i, video_path in enumerate(video_files):
        print(f"  [{i+1}/{len(video_files)}] {video_path.name}", end=" ... ")
        saved = extract_frames(video_path, output_dir, fps_interval)
        print(f"{saved} frames saved")
        total_saved += saved

    print(f"\nDone! Total frames saved: {total_saved}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract frames from FF++ videos")
    parser.add_argument("--input",    required=True, help="Folder containing input videos")
    parser.add_argument("--output",   required=True, help="Folder to save extracted frames")
    parser.add_argument("--label",    required=True, choices=["real","fake"], help="real or fake")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between frames")
    args = parser.parse_args()

    process_dataset(args.input, args.output, args.label, args.interval)