# Modification of EWC
# EWC Continual Learning (Class-IL, 3 experiences) for your latest balanced dataset:
# /home/imanhisham/IoT-Continual-Learning/IOT23v2New
#
# CLASS_ORDER / label IDs:
#   0 benign, 1 mirai, 2 gafgyt, 3 hajime, 4 okiru, 5 kenjiro
#
# Experiences (3, Class-IL):
#   Exp0: [0,1] -> Exp1: [2,3] -> Exp2: [4,5]
#
# Requirements:
#   pip install avalanche-lib torch scikit-learn numpy

import os
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import TensorDataset
from sklearn.preprocessing import StandardScaler

from avalanche.benchmarks import nc_benchmark
from avalanche.training import EWC
from avalanche.training.plugins import EvaluationPlugin
from avalanche.logging import InteractiveLogger, TextLogger
from avalanche.evaluation.metrics import (
    accuracy_metrics,
    loss_metrics,
    forgetting_metrics,
    bwt_metrics,          # Quantitative measure for backward transfer / forgetting
    forward_transfer_metrics,      # ADDED: Quantitative measure for forward transfer
    timing_metrics,
    StreamConfusionMatrix,
    class_accuracy_metrics,
)

# -----------------------------
# USER SETTINGS
# -----------------------------
BASE_PATH = r"/home/imanhisham/IoT-Continual-Learning/IOT23v2New"
CLASS_NAMES = ["benign", "mirai", "gafgyt", "hajime", "okiru", "kenjiro"]
NUM_CLASSES = len(CLASS_NAMES)

# Fixed class order in the benchmark (matches labels)
FIXED_CLASS_ORDER = [0, 1, 2, 3, 4, 5]

# 3 experiences, split by classes:
# exp0 -> [0,1], exp1 -> [2,3], exp2 -> [4,5]
N_EXPERIENCES = 3

# Training hyperparams (good defaults for your balanced dataset)
BATCH_SIZE = 256
EPOCHS_PER_EXP = 5
LR = 1e-4
WEIGHT_DECAY = 1e-4

# EWC strength: start here, then try 30_000, 50_000, 100_000 if forgetting is high
EWC_LAMBDA = 100

# Fisher options (leave as "diag")
EWC_MODE = "separate"  # "separate" is typical in Avalanche EWC
DECAY_FACTOR = None    # you can set e.g. 0.9 to decay old penalties

# -----------------------------
# MODEL (your DNNNet)
# -----------------------------
from model import DNNNet  # must accept (input_dim, num_classes)


def load_split(path):
    arr = np.load(path)
    X = arr[:, :-1].astype(np.float32)
    y = arr[:, -1].astype(np.int64)
    return X, y


def main():
    # Reproducibility
    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # -----------------------------
    # LOAD DATA
    # -----------------------------
    train_path = os.path.join(BASE_PATH, "train.npy")
    val_path   = os.path.join(BASE_PATH, "val.npy")
    test_path  = os.path.join(BASE_PATH, "test.npy")

    X_train_raw, y_train = load_split(train_path)
    X_val_raw,   y_val   = load_split(val_path)
    X_test_raw,  y_test  = load_split(test_path)

    print("Loaded:")
    print("  Train:", X_train_raw.shape, y_train.shape)
    print("  Val  :", X_val_raw.shape, y_val.shape)
    print("  Test :", X_test_raw.shape, y_test.shape)

    # Sanity checks
    all_labels = np.unique(np.concatenate([y_train, y_val, y_test]))
    print("Unique labels:", all_labels)
    if all_labels.min() < 0 or all_labels.max() >= NUM_CLASSES:
        raise ValueError(
            f"Label IDs out of range. Expected 0..{NUM_CLASSES-1}, got {all_labels.min()}..{all_labels.max()}.\n"
            "This means your CLASS_NAMES order doesn't match build_iot23_clean.py CLASS_ORDER."
        )

    # -----------------------------
    # STANDARDIZE (fit on train only)
    # -----------------------------
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val   = scaler.transform(X_val_raw).astype(np.float32)
    X_test  = scaler.transform(X_test_raw).astype(np.float32)

    input_dim = X_train.shape[1]
    print("Input dim:", input_dim)

    # -----------------------------
    # TORCH DATASETS
    # -----------------------------
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_dataset  = TensorDataset(torch.from_numpy(X_test),  torch.from_numpy(y_test))

    # -----------------------------
    # BUILD CLASS-INCREMENTAL BENCHMARK (Class-IL)
    # -----------------------------
    benchmark = nc_benchmark(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        n_experiences=N_EXPERIENCES,
        task_labels=False,                 # Class-IL
        shuffle=False,                     # keep class order stable
        seed=SEED,
        fixed_class_order=FIXED_CLASS_ORDER,
        class_ids_from_zero_in_each_exp=False,
    )

    print("\nBenchmark:")
    print("  n_classes:", benchmark.n_classes)
    for exp in benchmark.train_stream:
        print(f"  Train exp {exp.current_experience} classes:", exp.classes_in_this_experience)

    # -----------------------------
    # LOGGING + METRICS
    # -----------------------------
    LOG_FILE = "ewc_iot23.txt"
    interactive_logger = InteractiveLogger()
    text_logger = TextLogger(open(LOG_FILE, "w", encoding="utf-8"))

    # Updated Evaluation Plugin to systematically record BWT and FWT
    eval_plugin = EvaluationPlugin(
        accuracy_metrics(epoch=True, experience=True, stream=True),
        loss_metrics(epoch=True, experience=True, stream=True),
        forgetting_metrics(experience=True, stream=True),
        bwt_metrics(experience=True, stream=True),  # Added experience-level track for deeper insights
        forward_transfer_metrics(experience=True, stream=True),  # ADDED: Measures zero-shot performance on future tasks
        timing_metrics(epoch=True, experience=True, stream=True),
        class_accuracy_metrics(stream=True),
        StreamConfusionMatrix(num_classes=NUM_CLASSES, save_image=False),
        loggers=[interactive_logger, text_logger],
    )

    # -----------------------------
    # MODEL + STRATEGY
    # -----------------------------
    model = DNNNet(input_dim=input_dim, num_classes=NUM_CLASSES).to(device)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = torch.nn.CrossEntropyLoss()

    strategy = EWC(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        ewc_lambda=EWC_LAMBDA,
        mode=EWC_MODE,                 # "separate" recommended
        decay_factor=DECAY_FACTOR,     # None keeps all penalties fully
        train_mb_size=BATCH_SIZE,
        train_epochs=EPOCHS_PER_EXP,
        eval_mb_size=BATCH_SIZE,
        device=device,
        evaluator=eval_plugin,
        eval_every=EPOCHS_PER_EXP,
    )

    # -----------------------------
    # TRAIN / EVAL LOOP
    # -----------------------------
    print("\n===== START EWC (Class-IL, 3 experiences) =====\n")

    # ADD THIS LINE: Run an initial evaluation pass before training starts
    # This establishes the zero-shot baseline across all tasks, fixing the KeyError!
    print(">>> Running initial evaluation to establish zero-shot baseline for FWT...")
    strategy.eval(benchmark.test_stream)

    for exp in benchmark.train_stream:
        print(f"\n>>> Training on experience {exp.current_experience} | classes {exp.classes_in_this_experience}")
        strategy.train(exp, eval_stream=benchmark.test_stream)

        print(f">>> Evaluating after experience {exp.current_experience}")
        strategy.eval(benchmark.test_stream)

    print("\n===== DONE =====")
    print(f"Log saved to: {LOG_FILE}")


if __name__ == "__main__":
    main()