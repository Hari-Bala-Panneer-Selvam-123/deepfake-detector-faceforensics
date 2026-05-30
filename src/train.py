import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import time
import os
from src.dataset import get_dataloaders
from src.model import DeepfakeDetector


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0

    for images, labels in tqdm(loader, desc="  Training"):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        predicted   = (outputs > 0.5).float()
        correct    += (predicted == labels).sum().item()
        total      += labels.size(0)

    avg_loss = total_loss / len(loader)
    accuracy = correct / total * 100
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss  = 0.0
    correct     = 0
    total       = 0
    all_outputs = []
    all_labels  = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss    = criterion(outputs, labels)

            total_loss += loss.item()
            predicted   = (outputs > 0.5).float()
            correct    += (predicted == labels).sum().item()
            total      += labels.size(0)

            all_outputs.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total * 100
    auc      = roc_auc_score(all_labels, all_outputs)
    return avg_loss, accuracy, auc


def train(data_dir="data", model_dir="models",
          epochs=5, batch_size=32, lr=1e-3):

    os.makedirs(model_dir, exist_ok=True)
    device = torch.device("cpu")
    print(f"\nTraining on: {device}")

    print("\nLoading data...")
    train_loader, val_loader, _ = get_dataloaders(
        data_dir   = data_dir,
        batch_size = batch_size,
        subset     = 0.2
    )

    print("\nBuilding model...")
    model = DeepfakeDetector(dropout_rate=0.4)
    model.freeze_backbone()
    model.count_parameters()
    model = model.to(device)

    criterion = nn.BCELoss()
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr = lr
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min',
        patience=2, factor=0.5,
        verbose=True
    )

    best_val_auc    = 0.0
    best_model_path = os.path.join(model_dir, "best_model.pth")
    last_model_path = os.path.join(model_dir, "last_checkpoint.pth")

    print(f"\nStarting training for {epochs} epochs...\n")
    print("="*60)

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        print(f"\nEpoch [{epoch}/{epochs}]")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss, val_acc, val_auc = evaluate(
            model, val_loader, criterion, device
        )

        scheduler.step(val_loss)
        elapsed = time.time() - start_time

        print(f"\n  Epoch {epoch} Summary:")
        print(f"  Train Loss : {train_loss:.4f} | Train Acc : {train_acc:.2f}%")
        print(f"  Val Loss   : {val_loss:.4f}   | Val Acc   : {val_acc:.2f}%")
        print(f"  Val AUC    : {val_auc:.4f}")
        print(f"  Time       : {elapsed:.1f}s")
        print("  " + "-"*40)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({
                'epoch'               : epoch,
                'model_state_dict'    : model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc'             : val_auc,
                'val_acc'             : val_acc,
            }, best_model_path)
            print(f"  ✅ New best model saved! AUC: {val_auc:.4f}")

        # Always save last checkpoint regardless of performance
        torch.save({
            'epoch'               : epoch,
            'model_state_dict'    : model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_auc'             : val_auc,
            'val_acc'             : val_acc,
        }, last_model_path)
        print(f"  💾 Checkpoint saved: epoch {epoch}")

    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best Val AUC : {best_val_auc:.4f}")
    print(f"Model saved  : {best_model_path}")


if __name__ == "__main__":
    train(
        data_dir   = "data",
        model_dir  = "models",
        epochs     = 5,
        batch_size = 32,
        lr         = 1e-3
    )