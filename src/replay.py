# replay_iot23v2_kenjiro.py
# Replay-based Continual Learning (CUMULATIVE TASKS) for IoT-23 (latest balanced_kenjiro build)
# Class order (from latest build_iot23_clean.py):
#   0 benign, 1 mirai, 2 gafgyt, 3 hajime, 4 okiru, 5 kenjiro
# Tasks: [0,1,2] -> [0,1,2,3,4] -> [0,1,2,3,4,5]
# Logs to BOTH terminal and replay_iot23.txt

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import sys
import random
from datetime import datetime

from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from model import DNNNet


# ============================================================
# Logger that writes to BOTH terminal and log file
# ============================================================
class DualLogger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


# ============================================================
# DataLoader helpers
# ============================================================
def make_loader(x, y, batch_size=128, shuffle=True):
    y_np = y.astype(np.int64)
    dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y_np))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def make_loader_balanced(x, y, num_classes, batch_size=128, seed=0):
    """
    Balanced mini-batches via WeightedRandomSampler.
    num_classes is FIXED (6) from your build script so bincount is stable.
    """
    y_np = y.astype(np.int64)
    dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y_np))

    class_counts = np.bincount(y_np, minlength=num_classes).astype(np.float64)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = class_weights[y_np]

    g = torch.Generator()
    g.manual_seed(seed)

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
        generator=g
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=False)


# ============================================================
# Train / Eval
# ============================================================
def train_one_task(model, loader, device, criterion, optimizer, epochs=5):
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device).float()
            yb = yb.to(device).long()

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / max(1, len(loader))
        print(f"    Epoch {epoch + 1}/{epochs} - Train Loss: {avg_loss:.4f}")


def evaluate(model, loader, device, class_names=None, title="", label_ids=None, silent=False):
    model.eval()
    all_preds, all_labels = [], []

    if len(loader) == 0:
        return 0.0, np.array([]), np.array([])

    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device).float()
            yb = yb.to(device).long()
            logits = model(xb)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(yb.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)

    acc = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0.0
    
    if not silent:
        print(f"\n--- Evaluation: {title} ---")
        print(f"Accuracy: {acc * 100:.2f}%")

        if class_names is not None and len(all_labels) > 0:
            if label_ids is None:
                print("\nClassification Report:")
                print(
                    classification_report(
                        all_labels, all_preds,
                        target_names=class_names,
                        digits=4,
                        zero_division=0
                    )
                )
            else:
                subset_names = [class_names[i] for i in label_ids]
                print("\nClassification Report (task-specific):")
                print(
                    classification_report(
                        all_labels,
                        all_preds,
                        labels=label_ids,
                        target_names=subset_names,
                        digits=4,
                        zero_division=0
                    )
                )

        print("\nConfusion Matrix:")
        print(confusion_matrix(all_labels, all_preds))
        print("-----------------------------\n")

    return acc, all_labels, all_preds


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":

    # ----------------------------
    # Setup dual logger
    # ----------------------------
    log_filename = "replay_iot23.txt"
    sys.stdout = DualLogger(log_filename)
    print("=== Logging enabled ===")
    print("Output is saved to:", log_filename)
    print("Time:", datetime.now())
    print("========================\n")

    # ----------------------------
    # Reproducibility (FULL)
    # ----------------------------
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # ----------------------------
    # Device
    # ----------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # ----------------------------
    # Load dataset (UPDATED FOR balanced_kenjiro)
    # ----------------------------
    base_path = (r"/home/imanhisham/IoT-Continual-Learning/IOT23v2New")

    train = np.load(base_path + "/train.npy")
    test  = np.load(base_path + "/test.npy")
    val   = np.load(base_path + "/val.npy")  # loaded for completeness

    print("Finished loading IoT-23 data (balanced_kenjiro)")
    print("Train shape:", train.shape)
    print("Test shape :", test.shape)
    print("Val shape  :", val.shape)

    # Split features / labels
    x_train_raw, y_train = train[:, :-1], train[:, -1].astype(np.int64)
    x_test_raw,  y_test  = test[:, :-1],  test[:, -1].astype(np.int64)

    # Confirm label space (should be 0..5)
    uniq = np.unique(np.concatenate([y_train, y_test]))
    print("Unique labels (train+test):", uniq)
    print("Min/Max label:", int(uniq.min()), int(uniq.max()))
    if uniq.min() < 0 or uniq.max() > 5:
        raise ValueError("Labels are out of expected range 0..5. Check build_iot23_clean.py CLASS_ORDER.")

    # Standardization
    scaler = StandardScaler().fit(x_train_raw)
    x_train = scaler.transform(x_train_raw)
    x_test  = scaler.transform(x_test_raw)

    # Class names (MUST match latest build_iot23_clean.py CLASS_ORDER)
    class_names = ["benign", "mirai", "gafgyt", "hajime", "okiru", "kenjiro"]
    num_classes = len(class_names)  # = 6

    # CUMULATIVE TASKS for 6 classes (progressive)
    tasks = [
        [0, 1, 2],          # benign, mirai, gafgyt
        [0, 1, 2, 3, 4],    # + hajime, okiru
        [0, 1, 2, 3, 4, 5], # + kenjiro
    ]

    # DISJOINT EVALUATION TASK GROUPS FOR ACCURACY MATRIX R (To systematically calculate BWT / FWT)
    disjoint_eval_tasks = [
        [0, 1, 2],          # Task 0 introduced classes
        [3, 4],             # Task 1 introduced classes
        [5]                 # Task 2 introduced classes
    ]
    num_tasks = len(tasks)

    # Build indices per task (train/test)
    train_indices_per_task = []
    test_indices_per_task = []
    for classes in tasks:
        train_mask = np.isin(y_train, classes)
        test_mask  = np.isin(y_test, classes)
        train_indices_per_task.append(np.where(train_mask)[0])
        test_indices_per_task.append(np.where(test_mask)[0])

    # Build disjoint loaders for systematic BWT/FWT tracking matrix
    disjoint_test_loaders = []
    for classes in disjoint_eval_tasks:
        mask = np.isin(y_test, classes)
        idx = np.where(mask)[0]
        disjoint_test_loaders.append(make_loader(x_test[idx], y_test[idx], batch_size=128, shuffle=False))

    # Model
    input_dim = x_train.shape[1]
    print("DNN input_dim:", input_dim)
    model = DNNNet(input_dim=input_dim, num_classes=num_classes).to(device)

    # ------------------------------------------------------------------
    # QUANTITATIVE BASELINES FOR FORWARD TRANSFER (FWT)
    # ------------------------------------------------------------------
    R_matrix = np.zeros((num_tasks, num_tasks))
    b_baseline = np.zeros(num_tasks)

    print("\n>>> Computing initial random-weight baselines for Forward Transfer (FWT)...")
    for j in range(num_tasks):
        acc, _, _ = evaluate(model, disjoint_test_loaders[j], device, silent=True)
        b_baseline[j] = acc
        print(f"  Initial baseline accuracy for Task {j} (classes {disjoint_eval_tasks[j]}): {acc * 100:.2f}%")

    # Class-weighted loss (based on FULL train distribution)
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * len(weights)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    print("\nTrain class counts:", counts.astype(int).tolist())
    print("Loss class weights :", weights.tolist())

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer + Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1
    )

    # Replay memory settings
    replay_x = None
    replay_y = None
    buffer_size = 90000
    samples_per_task = buffer_size // len(tasks)

    batch_size = 128
    epochs_per_task = [6, 6, 10]

    cumulative_task_accs = []
    full_test_loader = make_loader(x_test, y_test, batch_size=batch_size, shuffle=False)

    print("\n========== START REPLAY-BASED CL (CUMULATIVE TASKS) ==========\n")

    # Continual training loop
    for task_id, classes in enumerate(tasks):
        print(f"\n===== Training on Task {task_id} with cumulative classes {classes} =====")

        train_idx = train_indices_per_task[task_id]
        x_task = x_train[train_idx]
        y_task = y_train[train_idx]

        USE_REPLAY_THIS_TASK = (replay_x is not None) and (task_id < len(tasks) - 1)

        # Seed for THIS task (keeps sampler + replay consistent)
        task_seed = SEED + 1000 * task_id

        if USE_REPLAY_THIS_TASK:
            combined_x = np.concatenate([x_task, replay_x], axis=0)
            combined_y = np.concatenate([y_task, replay_y], axis=0)
            train_loader = make_loader_balanced(
                combined_x, combined_y, num_classes=num_classes,
                batch_size=batch_size, seed=task_seed
            )
            print(f"Using replay (balanced): current={len(x_task)}, replay={len(replay_x)}, total={len(combined_x)}")
        else:
            train_loader = make_loader_balanced(
                x_task, y_task, num_classes=num_classes,
                batch_size=batch_size, seed=task_seed
            )
            if replay_x is None:
                print(f"No replay yet: training only on {len(x_task)} samples (balanced)")
            else:
                print(f"Final cumulative task: training only on current {len(x_task)} samples (balanced), replay skipped")

        train_one_task(
            model, train_loader, device,
            criterion, optimizer,
            epochs=epochs_per_task[task_id]
        )

        # Populate the metrics matrix R for the trained state at task_id
        for j in range(num_tasks):
            acc, _, _ = evaluate(model, disjoint_test_loaders[j], device, silent=True)
            R_matrix[task_id, j] = acc

        # Evaluate on cumulative task test set (MAIN metric)
        test_idx = test_indices_per_task[task_id]
        x_test_task = x_test[test_idx]
        y_test_task = y_test[test_idx]
        task_test_loader = make_loader(x_test_task, y_test_task, batch_size=batch_size, shuffle=False)

        acc_cum, _, _ = evaluate(
            model,
            task_test_loader,
            device,
            class_names,
            title=f"After Task {task_id} (CUMULATIVE classes {classes})",
            label_ids=classes
        )
        cumulative_task_accs.append(acc_cum)

        scheduler.step(acc_cum)

        # Evaluate on full test set (REFERENCE)
        _acc_full, _, _ = evaluate(
            model,
            full_test_loader,
            device,
            class_names,
            title=f"After Task {task_id} (FULL test 0..5)"
        )

        # Log running metrics if beyond the first task
        if task_id > 0:
            running_bwt = np.mean([R_matrix[task_id, j] - R_matrix[j, j] for j in range(task_id)])
            running_fwt = np.mean([R_matrix[j-1, j] - b_baseline[j] for j in range(1, task_id + 1)])
            print(f"Step {task_id} Intermediate BWT: {running_bwt:.4f} | Intermediate FWT: {running_fwt:.4f}")

        # Update replay buffer (DETERMINISTIC per task)
        n_task = len(x_task)
        n_keep = min(samples_per_task, n_task)

        rng = np.random.RandomState(SEED + task_id)
        perm = rng.permutation(n_task)[:n_keep]

        x_keep = x_task[perm]
        y_keep = y_task[perm]

        if replay_x is None:
            replay_x = x_keep
            replay_y = y_keep
        else:
            replay_x = np.concatenate([replay_x, x_keep], axis=0)
            replay_y = np.concatenate([replay_y, y_keep], axis=0)

        # Cap buffer size (deterministic)
        if len(replay_x) > buffer_size:
            rng2 = np.random.RandomState(SEED + 999 + task_id)
            perm2 = rng2.permutation(len(replay_x))[:buffer_size]
            replay_x = replay_x[perm2]
            replay_y = replay_y[perm2]

        print(f"Updated replay buffer: {len(replay_x)} samples stored (limit {buffer_size})")
        print(f"Current LR: {optimizer.param_groups[0]['lr']:.6f}")

    print("\n========== END OF REPLAY-BASED CL (CUMULATIVE TASKS) ==========\n")

    final_acc, _, _ = evaluate(
        model,
        full_test_loader,
        device,
        class_names,
        title="Final Model (FULL test 0..5)"
    )

    print(f"Final Accuracy (FULL test): {final_acc * 100:.2f}%")

    print("\nCumulative-task accuracies (main metric) after each task:")
    for tid, acc in enumerate(cumulative_task_accs):
        print(f"  Task {tid} classes {tasks[tid]}: {acc * 100:.2f}%")

    # ------------------------------------------------------------------
    # FINAL CONTINUAL LEARNING REVIEWS & JOURNAL METRICS GENERATION
    # ------------------------------------------------------------------
    final_bwt = np.mean([R_matrix[num_tasks-1, j] - R_matrix[j, j] for j in range(num_tasks-1)])
    final_fwt = np.mean([R_matrix[j-1, j] - b_baseline[j] for j in range(1, num_tasks)])
    final_forgetting = -final_bwt

    print("\n" + "="*60)
    print("   QUANTITATIVE CL METRICS SUMMARY FOR JOURNAL SUBMISSION")
    print("="*60)
    print("\nTask Accuracy Matrix R (Rows = State after Task i, Cols = Performance on Task j):")
    print("State\t\tEval T0\t\tEval T1\t\tEval T2")
    for i in range(num_tasks):
        print(f"Post-Task {i}\t{R_matrix[i,0]*100:.2f}%\t\t{R_matrix[i,1]*100:.2f}%\t\t{R_matrix[i,2]*100:.2f}%")
    
    print("\nCalculated Global Indices:")
    print(f"  Backward Transfer (BWT)  : {final_bwt:+.4f}  (Values >= 0 mean no forgetting / positive transfer)")
    print(f"  Forward Transfer (FWT)   : {final_fwt:+.4f}  (Values > 0 imply zero-shot forward boot-strapping)")
    print(f"  Average Forgetting       : {final_forgetting:.4f}  (Standardized measure of memory decay)")
    print("="*60 + "\n")

    print("Replay-based CL experiment finished.\n")