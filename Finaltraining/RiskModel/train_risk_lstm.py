import os
import json
import argparse
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42


def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()


# ============================================================
# PATHS
# ============================================================

TRAIN_X_PATH = "outputs/umn_risk/temporal/train_X.npy"
TRAIN_Y_PATH = "outputs/umn_risk/temporal/train_y.npy"

VAL_X_PATH = "outputs/umn_risk/temporal/val_X.npy"
VAL_Y_PATH = "outputs/umn_risk/temporal/val_y.npy"

OUTPUT_DIR = "outputs/umn_risk/lstm"

BEST_MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "best_lstm_model.pth"
)

LATEST_CHECKPOINT_PATH = os.path.join(
    OUTPUT_DIR,
    "latest_lstm_checkpoint.pth"
)

HISTORY_PATH = os.path.join(
    OUTPUT_DIR,
    "training_history.csv"
)

CURVES_PATH = os.path.join(
    OUTPUT_DIR,
    "training_curves.png"
)

CONFIG_PATH = os.path.join(
    OUTPUT_DIR,
    "training_config.json"
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

WINDOW_SIZE = 16
NUM_FEATURES = 8

LSTM_UNITS = 32

DROPOUT = 0.20

DENSE_UNITS = 16
DENSE_DROPOUT = 0.10

NUM_CLASSES = 2

LEARNING_RATE = 0.001

BATCH_SIZE = 16

MAX_EPOCHS = 50

EARLY_STOPPING_PATIENCE = 8

LR_SCHEDULER_PATIENCE = 3
LR_FACTOR = 0.5
MIN_LR = 1e-5

WEIGHT_DECAY = 1e-4


# ============================================================
# DEVICE
# ============================================================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


# ============================================================
# LSTM MODEL
# ============================================================

class RiskLSTM(nn.Module):

    def __init__(
        self,
        input_size=NUM_FEATURES,
        hidden_size=LSTM_UNITS,
        dropout=DROPOUT,
        dense_units=DENSE_UNITS,
        dense_dropout=DENSE_DROPOUT,
        num_classes=NUM_CLASSES,
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.fc1 = nn.Linear(
            hidden_size,
            dense_units
        )

        self.relu = nn.ReLU()

        self.fc_dropout = nn.Dropout(
            dense_dropout
        )

        self.fc2 = nn.Linear(
            dense_units,
            num_classes
        )

    def forward(self, x):

        # x shape:
        # (batch, 16, 8)

        lstm_output, (hidden, cell) = self.lstm(x)

        # Use the output from the final time step
        last_output = lstm_output[:, -1, :]

        x = self.dropout(
            last_output
        )

        x = self.fc1(x)

        x = self.relu(x)

        x = self.fc_dropout(x)

        logits = self.fc2(x)

        return logits


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(y_true, y_pred):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ============================================================
# RUN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
):

    model.train()

    running_loss = 0.0

    all_predictions = []
    all_targets = []

    for X_batch, y_batch in loader:

        X_batch = X_batch.to(
            DEVICE
        )

        y_batch = y_batch.to(
            DEVICE
        )

        optimizer.zero_grad()

        logits = model(
            X_batch
        )

        loss = criterion(
            logits,
            y_batch
        )

        loss.backward()

        # Prevent unusually large gradients
        # from destabilizing training.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        running_loss += (
            loss.item()
            * X_batch.size(0)
        )

        predictions = torch.argmax(
            logits,
            dim=1
        )

        all_predictions.extend(
            predictions.detach()
            .cpu()
            .numpy()
        )

        all_targets.extend(
            y_batch.detach()
            .cpu()
            .numpy()
        )

    epoch_loss = (
        running_loss
        / len(loader.dataset)
    )

    metrics = calculate_metrics(
        all_targets,
        all_predictions
    )

    return epoch_loss, metrics


# ============================================================
# VALIDATION
# ============================================================

def evaluate(
    model,
    loader,
    criterion,
):

    model.eval()

    running_loss = 0.0

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(
                DEVICE
            )

            y_batch = y_batch.to(
                DEVICE
            )

            logits = model(
                X_batch
            )

            loss = criterion(
                logits,
                y_batch
            )

            running_loss += (
                loss.item()
                * X_batch.size(0)
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu()
                .numpy()
            )

            all_targets.extend(
                y_batch.cpu()
                .numpy()
            )

    epoch_loss = (
        running_loss
        / len(loader.dataset)
    )

    metrics = calculate_metrics(
        all_targets,
        all_predictions
    )

    return epoch_loss, metrics


# ============================================================
# SAVE CONFIG
# ============================================================

def save_config():

    config = {
        "seed": SEED,
        "model": "LSTM",
        "window_size": WINDOW_SIZE,
        "num_features": NUM_FEATURES,
        "lstm_units": LSTM_UNITS,
        "dropout": DROPOUT,
        "dense_units": DENSE_UNITS,
        "dense_dropout": DENSE_DROPOUT,
        "num_classes": NUM_CLASSES,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "lr_scheduler": "ReduceLROnPlateau",
        "lr_scheduler_patience": LR_SCHEDULER_PATIENCE,
        "lr_factor": LR_FACTOR,
        "min_lr": MIN_LR,
        "weight_decay": WEIGHT_DECAY,
        "checkpoint_metric": "validation_risk_f1",
        "class_weighted_loss": True,
        "device": str(DEVICE),
    }

    with open(
        CONFIG_PATH,
        "w"
    ) as f:

        json.dump(
            config,
            f,
            indent=4
        )


# ============================================================
# SAVE TRAINING CURVES
# ============================================================

def save_training_curves(history):

    history_df = pd.DataFrame(
        history
    )

    # --------------------------------------------------------
    # Loss curve
    # --------------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Train Loss"
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("LSTM Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Save temporarily because we will create
    # both plots in the same image using a figure.
    plt.close()

    # --------------------------------------------------------
    # Combined figure
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 9)
    )

    axes[0].plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Train Loss"
    )

    axes[0].plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation Loss"
    )

    axes[0].set_title(
        "Training vs Validation Loss"
    )

    axes[0].set_xlabel(
        "Epoch"
    )

    axes[0].set_ylabel(
        "Loss"
    )

    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(
        history_df["epoch"],
        history_df["train_f1"],
        label="Train Risk F1"
    )

    axes[1].plot(
        history_df["epoch"],
        history_df["val_f1"],
        label="Validation Risk F1"
    )

    axes[1].set_title(
        "Training vs Validation Risk F1"
    )

    axes[1].set_xlabel(
        "Epoch"
    )

    axes[1].set_ylabel(
        "Risk F1"
    )

    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    plt.savefig(
        CURVES_PATH,
        dpi=150
    )

    plt.close()


# ============================================================
# MAIN TRAINING
# ============================================================

def main(resume=False):

    print("=" * 70)
    print("UMN CROWD RISK — LSTM TRAINING")
    print("=" * 70)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    print("\nDevice:")
    print(DEVICE)

    # --------------------------------------------------------
    # Load training data
    # --------------------------------------------------------

    print("\nLoading TRAIN data:")

    train_X = np.load(
        TRAIN_X_PATH
    )

    train_y = np.load(
        TRAIN_Y_PATH
    )

    print(
        f"TRAIN X shape: {train_X.shape}"
    )

    print(
        f"TRAIN y shape: {train_y.shape}"
    )

    # --------------------------------------------------------
    # Load validation data
    # --------------------------------------------------------

    print("\nLoading VALIDATION data:")

    val_X = np.load(
        VAL_X_PATH
    )

    val_y = np.load(
        VAL_Y_PATH
    )

    print(
        f"VAL X shape: {val_X.shape}"
    )

    print(
        f"VAL y shape: {val_y.shape}"
    )

    # --------------------------------------------------------
    # Validate shapes
    # --------------------------------------------------------

    if train_X.shape[1:] != (
        WINDOW_SIZE,
        NUM_FEATURES
    ):
        raise ValueError(
            f"Unexpected TRAIN shape: "
            f"{train_X.shape}"
        )

    if val_X.shape[1:] != (
        WINDOW_SIZE,
        NUM_FEATURES
    ):
        raise ValueError(
            f"Unexpected VAL shape: "
            f"{val_X.shape}"
        )

    print(
        "\n[PASS] TRAIN and VAL input shapes correct"
    )

    # --------------------------------------------------------
    # Validate labels
    # --------------------------------------------------------

    if not set(
        np.unique(train_y)
    ).issubset({0, 1}):

        raise ValueError(
            "TRAIN labels must be 0 or 1"
        )

    if not set(
        np.unique(val_y)
    ).issubset({0, 1}):

        raise ValueError(
            "VAL labels must be 0 or 1"
        )

    print(
        "[PASS] Labels encoded correctly"
    )

    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    normal_count = np.sum(
        train_y == 0
    )

    risk_count = np.sum(
        train_y == 1
    )

    total_train = len(
        train_y
    )

    # Balanced class weights:
    #
    # weight_class = total / (num_classes * class_count)

    normal_weight = (
        total_train
        / (2 * normal_count)
    )

    risk_weight = (
        total_train
        / (2 * risk_count)
    )

    class_weights = torch.tensor(
        [
            normal_weight,
            risk_weight,
        ],
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nTRAIN CLASS DISTRIBUTION")
    print(
        f"NORMAL: {normal_count}"
    )

    print(
        f"RISK:   {risk_count}"
    )

    print("\nCLASS WEIGHTS")
    print(
        f"NORMAL weight: {normal_weight:.6f}"
    )

    print(
        f"RISK weight:   {risk_weight:.6f}"
    )

    # ========================================================
    # TORCH DATASETS
    # ========================================================

    train_X_tensor = torch.tensor(
        train_X,
        dtype=torch.float32
    )

    train_y_tensor = torch.tensor(
        train_y,
        dtype=torch.long
    )

    val_X_tensor = torch.tensor(
        val_X,
        dtype=torch.float32
    )

    val_y_tensor = torch.tensor(
        val_y,
        dtype=torch.long
    )

    train_dataset = TensorDataset(
        train_X_tensor,
        train_y_tensor
    )

    val_dataset = TensorDataset(
        val_X_tensor,
        val_y_tensor
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # ========================================================
    # MODEL
    # ========================================================

    model = RiskLSTM()

    model = model.to(
        DEVICE
    )

    print("\n" + "=" * 70)
    print("MODEL")
    print("=" * 70)

    print(model)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"\nTrainable parameters: "
        f"{total_parameters:,}"
    )

    # ========================================================
    # LOSS
    # ========================================================

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # ========================================================
    # LR SCHEDULER
    # ========================================================

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=LR_FACTOR,
        patience=LR_SCHEDULER_PATIENCE,
        min_lr=MIN_LR
    )

    # ========================================================
    # TRAINING STATE
    # ========================================================

    start_epoch = 1

    best_val_f1 = -np.inf

    patience_counter = 0

    history = []

    # ========================================================
    # RESUME
    # ========================================================

    if resume:

        if not os.path.exists(
            LATEST_CHECKPOINT_PATH
        ):

            raise FileNotFoundError(
                "No latest checkpoint found. "
                "Run without --resume first."
            )

        print("\n" + "=" * 70)
        print("RESUMING TRAINING")
        print("=" * 70)

        checkpoint = torch.load(
            LATEST_CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        start_epoch = (
            checkpoint["epoch"] + 1
        )

        best_val_f1 = checkpoint[
            "best_val_f1"
        ]

        patience_counter = checkpoint[
            "patience_counter"
        ]

        history = checkpoint.get(
            "history",
            []
        )

        print(
            f"Resuming from epoch "
            f"{start_epoch}"
        )

        print(
            f"Best validation RISK-F1 so far: "
            f"{best_val_f1:.4f}"
        )

    else:

        print("\nStarting fresh training")

    # ========================================================
    # SAVE CONFIG
    # ========================================================

    save_config()

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)

    for epoch in range(
        start_epoch,
        MAX_EPOCHS + 1
    ):

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_loss, val_metrics = evaluate(
            model,
            val_loader,
            criterion
        )

        # ----------------------------------------------------
        # Current LR
        # ----------------------------------------------------

        current_lr = optimizer.param_groups[0][
            "lr"
        ]

        # ----------------------------------------------------
        # History record
        # ----------------------------------------------------

        record = {
            "epoch": epoch,

            "train_loss": train_loss,
            "train_accuracy": train_metrics["accuracy"],
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1"],

            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],

            "learning_rate": current_lr,
        }

        history.append(
            record
        )

        # ----------------------------------------------------
        # Print epoch
        # ----------------------------------------------------

        print(
            f"\nEpoch {epoch:02d}/{MAX_EPOCHS}"
        )

        print(
            f"  Train | "
            f"Loss: {train_loss:.4f} | "
            f"Acc: {train_metrics['accuracy']:.4f} | "
            f"Risk F1: {train_metrics['f1']:.4f}"
        )

        print(
            f"  Val   | "
            f"Loss: {val_loss:.4f} | "
            f"Acc: {val_metrics['accuracy']:.4f} | "
            f"Risk Precision: {val_metrics['precision']:.4f} | "
            f"Risk Recall: {val_metrics['recall']:.4f} | "
            f"Risk F1: {val_metrics['f1']:.4f}"
        )

        print(
            f"  LR: {current_lr:.6f}"
        )

        # ----------------------------------------------------
        # Check BEST validation F1
        # ----------------------------------------------------

        val_f1 = val_metrics["f1"]

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1

            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_val_f1": best_val_f1,
                    "config": {
                        "window_size": WINDOW_SIZE,
                        "num_features": NUM_FEATURES,
                        "lstm_units": LSTM_UNITS,
                        "dropout": DROPOUT,
                        "dense_units": DENSE_UNITS,
                        "dense_dropout": DENSE_DROPOUT,
                    },
                },
                BEST_MODEL_PATH
            )

            print(
                f"  ★ NEW BEST MODEL "
                f"(Validation Risk F1 = "
                f"{best_val_f1:.4f})"
            )

        else:

            patience_counter += 1

            print(
                f"  No improvement. "
                f"Early-stop patience: "
                f"{patience_counter}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        # ----------------------------------------------------
        # Reduce learning rate when validation stalls
        # ----------------------------------------------------

        scheduler.step(
            val_f1
        )

        # ----------------------------------------------------
        # Save latest checkpoint EVERY epoch
        # ----------------------------------------------------

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_f1": best_val_f1,
                "patience_counter": patience_counter,
                "history": history,
            },
            LATEST_CHECKPOINT_PATH
        )

        # ----------------------------------------------------
        # Save history after every epoch
        # ----------------------------------------------------

        history_df = pd.DataFrame(
            history
        )

        history_df.to_csv(
            HISTORY_PATH,
            index=False
        )

        # ----------------------------------------------------
        # Save curves after every epoch
        # ----------------------------------------------------

        save_training_curves(
            history
        )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if patience_counter >= (
            EARLY_STOPPING_PATIENCE
        ):

            print("\n" + "=" * 70)
            print("EARLY STOPPING")
            print("=" * 70)

            print(
                f"No validation RISK-F1 improvement "
                f"for {EARLY_STOPPING_PATIENCE} epochs."
            )

            print(
                f"Best validation RISK-F1: "
                f"{best_val_f1:.4f}"
            )

            break

    # ========================================================
    # FINAL TRAINING SUMMARY
    # ========================================================

    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(
        HISTORY_PATH,
        index=False
    )

    save_training_curves(
        history
    )

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"\nBest validation RISK-F1: "
        f"{best_val_f1:.4f}"
    )

    print(
        f"Best model: "
        f"{BEST_MODEL_PATH}"
    )

    print(
        f"Latest checkpoint: "
        f"{LATEST_CHECKPOINT_PATH}"
    )

    print(
        f"Training history: "
        f"{HISTORY_PATH}"
    )

    print(
        f"Training curves: "
        f"{CURVES_PATH}"
    )

    print(
        f"Configuration: "
        f"{CONFIG_PATH}"
    )

    print("\nIMPORTANT:")
    print(
        "TEST data was NOT loaded or used during training."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train UMN crowd-risk LSTM"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from latest checkpoint"
    )

    args = parser.parse_args()

    main(
        resume=args.resume
    )