import torch
import torch.nn as nn
from torch.optim import Adam
from src.dataset import get_dataloaders
from src.model import DeepfakeDetector

print("\nRunning training sanity check...\n")

# Load just one batch
train_loader, val_loader, _ = get_dataloaders(
    data_dir   = "data",
    batch_size = 32
)

# Build model
device = torch.device("cpu")
model  = DeepfakeDetector(dropout_rate=0.4)
model.freeze_backbone()
model  = model.to(device)

# Loss and optimiser
criterion = nn.BCELoss()
optimizer = Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr = 1e-3
)

# Run exactly 2 batches
model.train()
for batch_idx, (images, labels) in enumerate(train_loader):
    if batch_idx == 2:
        break

    images = images.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    outputs = model(images)
    loss    = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    predicted = (outputs > 0.5).float()
    acc = (predicted == labels).sum().item() / labels.size(0) * 100

    print(f"  Batch {batch_idx+1} — Loss: {loss.item():.4f} | Acc: {acc:.1f}%")

print("\n✅ Sanity check passed — ready for full training!")