import os
from pathlib import Path

def verify_dataset(data_dir):
    """
    Count frames in every split/label folder and check for issues.
    Gives you a clear picture of your dataset before training.
    
    data_dir : your project data/ folder
    """

    splits = ["train", "val", "test"]
    labels = ["real", "fake"]

    print("\n" + "="*50)
    print("   DATASET VERIFICATION REPORT")
    print("="*50)

    total_all = 0
    has_issue = False

    for split in splits:
        print(f"\n  {split.upper()}")
        split_total = 0

        for label in labels:
            folder = Path(data_dir) / split / label

            # Check folder exists
            if not folder.exists():
                print(f"    ✗ {label:6s} — folder missing! {folder}")
                has_issue = True
                continue

            # Count jpg frames
            frames = list(folder.glob("*.jpg"))
            count  = len(frames)
            split_total += count
            total_all   += count

            # Warn if folder is empty
            status = "✓" if count > 0 else "✗ EMPTY"
            print(f"    {status}  {label:6s} — {count:,} frames")

        print(f"    {'─'*30}")
        print(f"    Subtotal : {split_total:,} frames")

        # Check class balance — warn if real/fake ratio is off
        real_count = len(list((Path(data_dir)/split/"real").glob("*.jpg"))) \
                     if (Path(data_dir)/split/"real").exists() else 0
        fake_count = len(list((Path(data_dir)/split/"fake").glob("*.jpg"))) \
                     if (Path(data_dir)/split/"fake").exists() else 0

        if real_count > 0 and fake_count > 0:
            ratio = real_count / fake_count
            if ratio < 0.8 or ratio > 1.2:
                print(f"    ⚠  Class imbalance detected! real/fake ratio = {ratio:.2f}")
                has_issue = True
            else:
                print(f"    ✓  Class balance OK (real/fake ratio = {ratio:.2f})")

    print(f"\n{'='*50}")
    print(f"  TOTAL FRAMES : {total_all:,}")
    print(f"  STATUS       : {'❌ Issues found — check above' if has_issue else '✅ All good — ready for training'}")
    print("="*50 + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify dataset structure and frame counts")
    parser.add_argument("--data", required=True, help="Path to your data/ folder")
    args = parser.parse_args()

    verify_dataset(args.data)