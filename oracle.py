# oracle.py (UPDATED for your latest build_iot23_clean.py output: Kenjiro replaces Torii)
# - Uses class order: ["benign", "mirai", "gafgyt", "hajime", "okiru", "kenjiro"]
# - Loads from: .../IoTScenarios/dataset/IOT23v2_balanced_kenjiro
# - Logs to wandb
# - Keeps your training + early stopping + ReduceLROnPlateau + final report

import os
import torch
import numpy as np
import wandb
import torch.optim as optim

from preprocess import preprocess
from model import DNNNet
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_model(model, dataloader, device, criterion=None):
    """Evaluates the model on a given dataloader. Returns avg_loss, predictions, labels."""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.inference_mode():
        for samples, labels in dataloader:
            samples = samples.to(device).float()
            labels = labels.to(device).long()

            logits = model(samples)

            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / len(dataloader) if (criterion is not None and len(dataloader) > 0) else 0.0
    return avg_loss, all_preds, all_labels


def test_and_report(model, test_loader, device, class_names, model_path="Oracle_DNN.pth"):
    """Final test evaluation + prints report and confusion matrix + wandb logging."""
    print("\n--- Starting Final Test ---")
    model.eval()

    # Upload model file into the run files
    if model_path and os.path.exists(model_path):
        try:
            wandb.save(model_path)
        except Exception as e:
            print(f"[WARN] wandb.save failed: {e}")

    all_preds, all_labels = [], []

    with torch.inference_mode():
        for samples, labels in test_loader:
            samples = samples.to(device).float()
            labels = labels.to(device).long()

            logits = model(samples)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)

    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds)

    print(f"Final Test Accuracy: {acc * 100:.2f}%")
    print("--- Classification Report ---")
    print(report)
    print("--- Confusion Matrix ---")
    print(cm)

    # wandb logging
    try:
        wandb.log({
            "test/accuracy": acc,
            "test/classification_report": wandb.Html(f"<pre>{report}</pre>"),
            "test/confusion_matrix": wandb.plot.confusion_matrix(
                preds=all_preds,
                y_true=all_labels,
                class_names=class_names
            ),
        })
    except Exception as e:
        print(f"[WARN] wandb.log failed: {e}")

    return acc


def train_model(model, train_loader, val_loader, device,
                criterion, optimizer, scheduler, num_epochs,
                model_path="Oracle_DNN.pth"):
    """Standard training loop with early stopping on validation loss."""
    best_loss = float("inf")
    patience = 5
    no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            data = data.to(device).float()
            target = target.to(device).long()

            optimizer.zero_grad()
            logits = model(data)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= max(len(train_loader), 1)

        val_loss, val_preds, val_labels = evaluate_model(model, val_loader, device, criterion)
        val_acc = accuracy_score(val_labels, val_preds)

        # wandb logging
        try:
            wandb.log({
                "epoch": epoch + 1,
                "train/loss": train_loss,
                "val/loss": val_loss,
                "val/accuracy": val_acc,
                "learning_rate": optimizer.param_groups[0]["lr"],
            })
        except Exception as e:
            print(f"[WARN] wandb.log failed: {e}")

        # early stopping by val_loss
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), model_path)
            print(f"Model saved to {model_path}")

            no_improve = 0
            try:
                wandb.run.summary["best_val_loss"] = best_loss
                wandb.run.summary["best_val_accuracy"] = val_acc
            except Exception:
                pass
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}, best_val_loss={best_loss:.6f}")
                break

        # ReduceLROnPlateau expects val_loss
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

    # load best model before returning
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


if __name__ == "__main__":
    # Reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # ===== MUST MATCH build_iot23_clean.py CLASS_ORDER (Kenjiro replaces Torii) =====
    class_names = ["benign", "mirai", "gafgyt", "hajime", "okiru", "kenjiro"]

    config = {
        "dataset": "IoT-23",
        "dataset_version": "IOT23v2_balanced_kenjiro",
        "model_type": "DNNNet",
        "batch_size": 128,
        "learning_rate": 0.001,
        "num_epochs": 10,
        "optimizer": "AdamW",
        "criterion": "CrossEntropyLoss",
        "scheduler": "ReduceLROnPlateau",
        "num_classes": len(class_names),
        "class_names": class_names,
    }

    wandb.init(
        project="iot-23-classification",
        config=config,
        job_type="oracle_training"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # ===== UPDATED PATH: YOUR NEW OUTPUT FOLDER =====
    base_path = r"/home/imanhisham/IoT-Continual-Learning/IOT23v2New"
    wandb.config.update({"data_base_path": base_path})

    train = np.load(os.path.join(base_path, "train.npy"))
    val   = np.load(os.path.join(base_path, "val.npy"))
    test  = np.load(os.path.join(base_path, "test.npy"))
    print("Finished loading IoT-23 balanced data")

    # sanity check: labels should be 0..5
    y_train = train[:, -1].astype(int)
    uniq = np.unique(y_train)
    print("Train label IDs:", uniq)
    if uniq.min() < 0 or uniq.max() >= len(class_names):
        raise ValueError(
            f"Label IDs out of range. Expected 0..{len(class_names)-1}, got {uniq.min()}..{uniq.max()}.\n"
            "This usually means class_names order doesn't match build_iot23_clean.py CLASS_ORDER."
        )

    # DataLoaders (assumes last column is label)
    train_loader, test_loader, val_loader = preprocess(
        train, test, val, batch_size=wandb.config["batch_size"]
    )

    input_dim = train.shape[1] - 1
    wandb.config.update({"input_dim": input_dim})

    model = DNNNet(input_dim=input_dim, num_classes=len(class_names)).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=wandb.config["learning_rate"])
    criterion = torch.nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=3
    )

    model_path = "Oracle_DNN.pth"
    model = train_model(
        model, train_loader, val_loader,
        device, criterion, optimizer, scheduler,
        num_epochs=wandb.config["num_epochs"],
        model_path=model_path
    )

    test_and_report(model, test_loader, device, class_names, model_path=model_path)

    wandb.finish()
