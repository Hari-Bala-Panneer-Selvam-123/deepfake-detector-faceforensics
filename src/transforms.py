from torchvision import transforms

# ImageNet mean and std — these are the exact values
# EfficientNet was pretrained with. We must use the same
# values so the pretrained weights work correctly.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMAGE_SIZE    = 224

def get_train_transforms():
    """
    Transforms applied to TRAINING images only.
    Augmentation is applied here to make the model
    more robust — it sees slightly different versions
    of each image every epoch.
    """
    return transforms.Compose([
        # Resize to slightly larger than needed, then
        # randomly crop to 224x224 — gives positional variety
        transforms.Resize((256, 256)),
        transforms.RandomCrop(IMAGE_SIZE),

        # Randomly flip horizontally — a fake face flipped
        # is still a fake face, so this is safe
        transforms.RandomHorizontalFlip(p=0.5),

        # Slightly vary brightness, contrast, saturation
        # Forces model to focus on structure not colour
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        ),

        # Randomly rotate up to 10 degrees
        transforms.RandomRotation(degrees=10),

        # Convert PIL image to PyTorch tensor (0-255 → 0.0-1.0)
        transforms.ToTensor(),

        # Normalise using ImageNet stats
        # Formula: (pixel - mean) / std
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])


def get_val_transforms():
    """
    Transforms applied to VALIDATION and TEST images.
    No augmentation here — we want consistent results
    so we can fairly measure model performance.
    """
    return transforms.Compose([
        # Simple resize to exact size — no cropping or flipping
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        # Convert to tensor
        transforms.ToTensor(),

        # Same normalisation as training
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])