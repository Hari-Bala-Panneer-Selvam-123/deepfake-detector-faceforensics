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


def finetune(data_dir="data", model_dir="models",
             epochs=3, batch_size=16, lr=1e-5):
    """
    Fine-tune the full model with unfrozen backbone.
    
    Key differences from initial training:
    - backbone is UNFROZEN — all 17M parameters train
    - lr=1e-5 — 100x smaller to avoid destroying pretrained weights
    - batch_size=16 — smaller to save memory with more gradients
    - loads from best_model.pth — continues from where we stopped
    """

    os.makedirs(model_dir, exist_ok=True)
    device = torch.device("cpu")
    print(f"\nFine-tuning on: {device}")

    # Load data
    print("\nLoading data...")
    train_loader, val_loader, _ = get_dataloaders(
        data_dir   = data_dir,
        batch_size = batch_size,
        subset     = 0.2
    )

    # Load existing best model
    print("\nLoading best model checkpoint...")
    model = DeepfakeDetector(dropout_rate=0.4)

    checkpoint_path = os.path.join(model_dir, "best_model.pth")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"  Loaded from epoch {checkpoint['epoch']} (AUC: {checkpoint['val_auc']:.4f})")

    # UNFREEZE backbone — this is the key difference
    model.unfreeze_backbone()
    model.count_parameters()
    model = model.to(device)

    # Much smaller learning rate for fine-tuning
    criterion = nn.BCELoss()
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min',
        patience=1, factor=0.5,
        verbose=True
    )

    best_val_auc    = checkpoint['val_auc']  # start from previous best
    best_model_path = os.path.join(model_dir, "best_model_finetuned.pth")
    last_model_path = os.path.join(model_dir, "last_finetuned_checkpoint.pth")

    print(f"\nStarting fine-tuning for {epochs} epochs...")
    print(f"Previous best AUC: {best_val_auc:.4f}")
    print("="*60)

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        print(f"\nEpoch [{epoch}/{epochs}]")

        # Training
        model.train()
        total_loss = 0.0
        correct    = 0
        total      = 0

        for images, labels in tqdm(train_loader, desc="  Training"):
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

        train_loss = total_loss / len(train_loader)
        train_acc  = correct / total * 100

        # Evaluation
        model.eval()
        val_loss    = 0.0
        val_correct = 0
        val_total   = 0
        all_outputs = []
        all_labels  = []

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="  Evaluating"):
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss    = criterion(outputs, labels)

                val_loss    += loss.item()
                predicted    = (outputs > 0.5).float()
                val_correct += (predicted == labels).sum().item()
                val_total   += labels.size(0)

                all_outputs.extend(outputs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss = val_loss / len(val_loader)
        val_acc  = val_correct / val_total * 100
        val_auc  = roc_auc_score(all_labels, all_outputs)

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
            print(f"  ✅ New best finetuned model! AUC: {val_auc:.4f}")

        torch.save({
            'epoch'               : epoch,
            'model_state_dict'    : model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_auc'             : val_auc,
            'val_acc'             : val_acc,
        }, last_model_path)
        print(f"  💾 Checkpoint saved: epoch {epoch}")

    print(f"\n{'='*60}")
    print(f"Fine-tuning complete!")
    print(f"Best Val AUC : {best_val_auc:.4f}")
    print(f"Model saved  : {best_model_path}")


if __name__ == "__main__":
    finetune(
        data_dir   = "data",
        model_dir  = "models",
        epochs     = 3,
        batch_size = 16,
        lr         = 1e-5
    )