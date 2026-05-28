import os
import shutil
import random
from pathlib import Path

def organize_dataset(source_dir, output_dir, label, 
                     train_ratio=0.70, val_ratio=0.15, seed=42):
    """
    Split frames from source_dir into train/val/test folders.
    
    source_dir   : folder containing all extracted frames
    output_dir   : project data/ folder
    label        : 'real' or 'fake'
    train_ratio  : 70% of frames go to train
    val_ratio    : 15% go to val (remaining 15% go to test)
    seed         : random seed — ensures same split every time you run it
    """

    # Collect all jpg frames from source folder
    source_path = Path(source_dir)
    all_frames = list(source_path.glob("*.jpg"))

    if not all_frames:
        print(f"  No .jpg frames found in {source_dir}")
        return

    # Shuffle frames randomly but consistently (seed=42 means
    # you get the same shuffle every time — important for reproducibility)
    random.seed(seed)
    random.shuffle(all_frames)

    total = len(all_frames)

    # Calculate split sizes
    train_end = int(total * train_ratio)
    val_end   = train_end + int(total * val_ratio)

    splits = {
        "train" : all_frames[:train_end],
        "val"   : all_frames[train_end:val_end],
        "test"  : all_frames[val_end:]
    }

    print(f"\nOrganising {total} {label} frames")
    print(f"  Train : {len(splits['train'])} frames")
    print(f"  Val   : {len(splits['val'])} frames")
    print(f"  Test  : {len(splits['test'])} frames\n")

    # Copy frames into the correct split folders
    for split_name, frame_list in splits.items():
        dest_dir = Path(output_dir) / split_name / label
        os.makedirs(dest_dir, exist_ok=True)

        for i, frame_path in enumerate(frame_list):
            dest_path = dest_dir / frame_path.name
            shutil.copy2(frame_path, dest_path)

            # Show progress every 500 frames
            if (i + 1) % 500 == 0:
                print(f"  {split_name}/{label}: {i+1}/{len(frame_list)} copied...")

        print(f"  ✓ {split_name}/{label} done — {len(frame_list)} frames")

    print(f"\nAll {label} frames organised successfully!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Organise frames into train/val/test splits")
    parser.add_argument("--source", required=True, help="Folder containing all extracted frames")
    parser.add_argument("--output", required=True, help="Project data/ folder")
    parser.add_argument("--label",  required=True, choices=["real","fake"], help="real or fake")
    parser.add_argument("--train",  type=float, default=0.70, help="Train split ratio")
    parser.add_argument("--val",    type=float, default=0.15, help="Val split ratio")
    args = parser.parse_args()

    organize_dataset(
        source_dir  = args.source,
        output_dir  = args.output,
        label       = args.label,
        train_ratio = args.train,
        val_ratio   = args.val
    )