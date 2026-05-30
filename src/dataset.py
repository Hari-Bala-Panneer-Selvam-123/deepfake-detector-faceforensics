import os
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
try:
    from src.transforms import get_train_transforms, get_val_transforms
except ModuleNotFoundError:
    from transforms import get_train_transforms, get_val_transforms


class DeepfakeDataset(Dataset):
    """
    Custom PyTorch Dataset for loading real/fake face images.
    
    PyTorch's Dataset class requires us to implement three methods:
    - __init__  : set up the dataset
    - __len__   : return total number of images
    - __getitem__: return one image + its label by index
    """

    def __init__(self, data_dir, split, transform=None):
        """
        data_dir  : path to your data/ folder
        split     : 'train', 'val', or 'test'
        transform : the transforms to apply to each image
        """
        self.data_dir  = Path(data_dir)
        self.split     = split
        self.transform = transform
        self.samples   = []  # list of (image_path, label) tuples

        # Label mapping — model outputs a number not a word
        # 0 = real, 1 = fake
        self.label_map = {"real": 0, "fake": 1}

        # Walk through real/ and fake/ folders and collect
        # every image path with its label
        for label_name, label_idx in self.label_map.items():
            folder = self.data_dir / split / label_name
            if not folder.exists():
                print(f"  WARNING: folder not found — {folder}")
                continue

            images = list(folder.glob("*.jpg"))
            for img_path in images:
                self.samples.append((img_path, label_idx))

        print(f"  {split} dataset: {len(self.samples)} images loaded")

    def __len__(self):
        """Returns total number of images in this split."""
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Returns one image and its label by index.
        PyTorch calls this automatically during training.
        
        idx : integer index (0 to len-1)
        """
        img_path, label = self.samples[idx]

        # Open image with PIL (PyTorch transforms expect PIL images)
        image = Image.open(img_path).convert("RGB")

        # Apply transforms (resize, normalise, augment)
        if self.transform:
            image = self.transform(image)

        # Return image tensor and label as a tensor
        return image, torch.tensor(label, dtype=torch.float32)


def get_dataloaders(data_dir, batch_size=32, num_workers=0, subset=1.0):
    """
    Creates DataLoaders for train, val and test splits.
    
    A DataLoader wraps a Dataset and handles:
    - Batching    : groups images into batches of batch_size
    - Shuffling   : randomises order each epoch (train only)
    - Loading     : loads images in parallel (num_workers)
    
    data_dir    : path to your data/ folder
    batch_size  : how many images per batch (32 is safe for your RAM)
    num_workers : parallel workers for loading (0 = main thread only)
    """

    # Create datasets
    train_dataset = DeepfakeDataset(
        data_dir  = data_dir,
        split     = "train",
        transform = get_train_transforms()
    )
    val_dataset = DeepfakeDataset(
        data_dir  = data_dir,
        split     = "val",
        transform = get_val_transforms()
    )
    test_dataset = DeepfakeDataset(
        data_dir  = data_dir,
        split     = "test",
        transform = get_val_transforms()   # no augmentation on test
    )
    # Use a random subset of training data if subset < 1.0
    if subset < 1.0:
        import random
        n = int(len(train_dataset) * subset)
        indices = random.sample(range(len(train_dataset)), n)
        train_dataset = torch.utils.data.Subset(train_dataset, indices)
        print(f"  Using {n:,} training samples ({int(subset*100)}% subset)")
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size  = batch_size,
        shuffle     = True,      # shuffle every epoch
        num_workers = num_workers
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size  = batch_size,
        shuffle     = False,     # no shuffle for val/test
        num_workers = num_workers
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Quick test — load one batch and print its shape
    print("\nTesting DataLoader...\n")

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir   = "data",
        batch_size = 32
    )

    # Grab one batch from train loader
    images, labels = next(iter(train_loader))

    print(f"\nBatch shape  : {images.shape}")
    print(f"Labels shape : {labels.shape}")
    print(f"Label values : {labels[:8]}")
    print(f"Image min    : {images.min():.3f}")
    print(f"Image max    : {images.max():.3f}")
    print(f"\n✅ DataLoader working correctly!")