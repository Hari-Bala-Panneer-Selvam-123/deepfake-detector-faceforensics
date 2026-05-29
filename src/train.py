import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import roc_auc_score
import time
import os
from src.dataset import get_dataloaders
from src.model import DeepfakeDetector


def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Runs one full pass through the training data.
    Updates model weights after every batch.
    
    Returns average loss and accuracy for this epoch.
    """
    model.train()  # put model in training mode (enables dropout)
    
    total_loss     = 0.0
    correct        = 0
    total          = 0

    for batch_idx, (images, labels) in enumerate(loader):
        # Move data to device (CPU in our case)
        images = images.to(device)
        labels = labels.to(device)

        # Zero out gradients from previous batch
        # If we don't do this, gradients accumulate incorrectly
        optimizer.zero_grad()

        # Forward pass — get model predictions
        outputs = model(images)

        # Calculate loss — how wrong is the model?
        loss = criterion(outputs, labels)

        # Backward pass — calculate gradients
        loss.backward()

        # Update weights using gradients
        optimizer.step()

        # Track metrics
        total_loss += loss.item()
        predicted   = (outputs > 0.5).float()  # threshold at 0.5
        correct    += (predicted == labels).sum().item()
        total      += labels.size(0)

        # Print progress every 100 batches
        if (batch_idx + 1) % 100 == 0:
            print(f"    Batch [{batch_idx+1}/{len(loader)}] "
                  f"Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    accuracy = correct / total * 100
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    """
    Evaluates model on validation or test set.
    No weight updates here — just measuring performance.
    
    Returns loss, accuracy and AUC score.
    """
    model.eval()  # put model in eval mode (disables dropout)

    total_loss  = 0.0
    correct     = 0
    total       = 0
    all_outputs = []
    all_labels  = []

    with torch.no_grad():  # don't calculate gradients — saves memory
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss    = criterion(outputs, labels)

            total_loss += loss.item()
            predicted   = (outputs > 0.5).float()
            correct    += (predicted == labels).sum().item()
            total      += labels.size(0)

            # Collect for AUC calculation
            all_outputs.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total * 100
    auc      = roc_auc_score(all_labels, all_outputs)
    return avg_loss, accuracy, auc


def train(data_dir="data", model_dir="models", 
          epochs=10, batch_size=32, lr=1e-3):
    """
    Full training loop.
    
    data_dir   : path to data/ folder
    model_dir  : where to save model checkpoints
    epochs     : number of times to go through training data
    batch_size : images per batch
    lr         : learning rate — how big each weight update step is
    """

    # Setup
    os.makedirs(model_dir, exist_ok=True)
    device = torch.device("cpu")  # CPU training for your laptop
    print(f"\nTraining on: {device}")

    # Load data
    print("\nLoading data...")
    train_loader, val_loader, _ = get_dataloaders(
        data_dir   = data_dir,
        batch_size = batch_size
    )

    # Build model
    print("\nBuilding model...")
    model = DeepfakeDetector(dropout_rate=0.4)
    model.freeze_backbone()    # freeze backbone initially
    model.count_parameters()
    model = model.to(device)

    # Loss function — Binary Cross Entropy
    # Perfect for binary classification (real vs fake)
    criterion = nn.BCELoss()

    # Optimiser — Adam adjusts learning rate automatically
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr = lr
    )

    # Scheduler — reduces learning rate when val loss stops improving
    # Helps model converge to better solution
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', 
        patience=2, factor=0.5, 
        verbose=True
    )

    # Training tracking
    best_val_auc  = 0.0
    best_model_path = os.path.join(model_dir, "best_model.pth")

    print(f"\nStarting training for {epochs} epochs...\n")
    print("="*60)

    for epoch in range(1, epochs + 1):
        start_time = time.time()

        print(f"\nEpoch [{epoch}/{epochs}]")

        # Train for one epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        # Evaluate on validation set
        val_loss, val_acc, val_auc = evaluate(
            model, val_loader, criterion, device
        )

        # Update learning rate scheduler
        scheduler.step(val_loss)

        elapsed = time.time() - start_time

        # Print epoch summary
        print(f"\n  Epoch {epoch} Summary:")
        print(f"  Train Loss : {train_loss:.4f} | Train Acc : {train_acc:.2f}%")
        print(f"  Val Loss   : {val_loss:.4f}   | Val Acc   : {val_acc:.2f}%")
        print(f"  Val AUC    : {val_auc:.4f}")
        print(f"  Time       : {elapsed:.1f}s")
        print("  " + "-"*40)

        # Save best model based on val AUC
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({
                'epoch'     : epoch,
                'model_state_dict' : model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc'   : val_auc,
                'val_acc'   : val_acc,
            }, best_model_path)
            print(f"  ✅ New best model saved! AUC: {val_auc:.4f}")

    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best Val AUC : {best_val_auc:.4f}")
    print(f"Model saved  : {best_model_path}")


if __name__ == "__main__":
    train(
        data_dir   = "data",
        model_dir  = "models",
        epochs     = 10,
        batch_size = 32,
        lr         = 1e-3
    )