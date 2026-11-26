from pathlib import Path
import csv
import time
import sys
import copy
import random

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from models.csrnet import CSRNetB
from scripts.dataset_loader import create_train_val_datasets

IMAGE_DIR = ROOT_DIR / "dataset" / "ShanghaiTech" / "part_A" / "train_data" / "images"
DENSITY_DIR = ROOT_DIR / "density_maps"

EXPERIMENT_NAME = "mae_tuned_v1"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints" / EXPERIMENT_NAME
GRAPH_DIR = ROOT_DIR / "graphs" / EXPERIMENT_NAME
LOG_DIR = ROOT_DIR / "logs" / EXPERIMENT_NAME

MAX_EPOCHS = 300
BATCH_SIZE = 1
TRAIN_SAMPLES_PER_IMAGE = 9

FRONTEND_LR = 1e-6
BACKEND_LR = 1e-5
WEIGHT_DECAY = 1e-4

VALIDATION_RATIO = 0.10
RANDOM_SEED = 42
NUM_WORKERS = 0
GRADIENT_CLIP_VALUE = 5.0
COUNT_LOSS_WEIGHT = 0.1
GRADIENT_ACCUMULATION_STEPS = 4

EMA_DECAY = 0.999
EARLY_STOPPING_PATIENCE = 30
MIN_DELTA = 0.05
USE_PRETRAINED_VGG = True
RESUME = "--resume" in sys.argv
RESUME_CHECKPOINT = CHECKPOINT_DIR / "latest_csrnet_b_checkpoint.pth"
CSV_LOG_PATH = LOG_DIR / "csrnet_b_training_log.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

torch.manual_seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

for d in (CHECKPOINT_DIR, GRAPH_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

density_criterion = nn.MSELoss()
count_criterion = nn.SmoothL1Loss()


class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        ema_params = dict(self.ema.named_parameters())
        model_params = dict(model.named_parameters())
        for name, ema_p in ema_params.items():
            ema_p.mul_(self.decay).add_(model_params[name].detach(), alpha=1.0 - self.decay)
        ema_buffers = dict(self.ema.named_buffers())
        model_buffers = dict(model.named_buffers())
        for name, ema_b in ema_buffers.items():
            ema_b.copy_(model_buffers[name].detach())

    def state_dict(self):
        return self.ema.state_dict()

    def load_state_dict(self, state):
        self.ema.load_state_dict(state)


def create_dataloaders():
    train_ds, val_ds = create_train_val_datasets(
        IMAGE_DIR, DENSITY_DIR, validation_ratio=VALIDATION_RATIO, seed=RANDOM_SEED
    )
    common = dict(
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )
    return (
        train_ds, val_ds,
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, **common),
        DataLoader(val_ds, batch_size=1, shuffle=False, **common),
    )


def count_loss(pred, target):
    pc = pred.float().sum(dim=(1, 2, 3)) / 100.0
    tc = target.float().sum(dim=(1, 2, 3)) / 100.0
    return count_criterion(pc, tc)


def resize_target(target, output):
    resized = F.interpolate(target, size=output.shape[-2:], mode="bilinear", align_corners=False)
    original = target.float().sum(dim=(1, 2, 3), keepdim=True)
    current = resized.float().sum(dim=(1, 2, 3), keepdim=True)
    return resized * original / (current + 1e-8)


def train_one_epoch(model, ema, loader, optimizer, scaler):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    sums = [0.0, 0.0, 0.0]
    n = 0

    for i, (images, targets, _) in enumerate(loader):
        images = images.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)

        with autocast(device_type="cuda", enabled=USE_AMP):
            outputs = model(images)
            target = resize_target(targets, outputs)
            dloss = density_criterion(outputs, target)
            closs = count_loss(outputs, target)
            loss = dloss + COUNT_LOSS_WEIGHT * closs
            # Divide by the actual accumulation window size, including a short final window.
            window_start = (i // GRADIENT_ACCUMULATION_STEPS) * GRADIENT_ACCUMULATION_STEPS
            window_size = min(GRADIENT_ACCUMULATION_STEPS, len(loader) - window_start)
            backward_loss = loss / window_size

        scaler.scale(backward_loss).backward()

        boundary = ((i + 1) % GRADIENT_ACCUMULATION_STEPS == 0) or ((i + 1) == len(loader))
        if boundary:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_VALUE)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)

        sums[0] += loss.item()
        sums[1] += dloss.item()
        sums[2] += closs.item()
        n += 1

    return tuple(x / n for x in sums)


@torch.no_grad()
def validate(model, loader):
    model.eval()
    sums = [0.0] * 6
    n = 0
    for images, targets, _ in loader:
        images = images.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)
        with autocast(device_type="cuda", enabled=USE_AMP):
            outputs = model(images)
            target = resize_target(targets, outputs)
            dloss = density_criterion(outputs, target)
            closs = count_loss(outputs, target)
            loss = dloss + COUNT_LOSS_WEIGHT * closs
        pred = outputs.float().sum(dim=(1,2,3))
        actual = targets.float().sum(dim=(1,2,3))
        err = pred - actual
        sums[0] += loss.item()
        sums[1] += dloss.item()
        sums[2] += closs.item()
        sums[3] += torch.abs(err).mean().item()
        sums[4] += (err ** 2).mean().item()
        n += 1
    mse = sums[4] / n
    return sums[0]/n, sums[1]/n, sums[2]/n, sums[3]/n, mse, mse ** 0.5


def save_checkpoint(path, model, ema, optimizer, scheduler, epoch, best_loss, best_mae_loss,
                    global_best_mae, best_loss_epoch, best_mae_epoch, patience):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_loss": best_loss,
        "best_mae_at_best_loss": best_mae_loss,
        "global_best_mae": global_best_mae,
        "best_loss_epoch": best_loss_epoch,
        "best_mae_epoch": best_mae_epoch,
        "epochs_without_improvement": patience,
        "config": {
            "experiment_name": EXPERIMENT_NAME,
            "frontend_lr": FRONTEND_LR,
            "backend_lr": BACKEND_LR,
            "weight_decay": WEIGHT_DECAY,
            "count_loss_weight": COUNT_LOSS_WEIGHT,
            "density_loss": "MSELoss",
            "scheduler_metric": "validation_MAE",
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "ema_decay": EMA_DECAY,
            "scale_min": 0.75,
            "scale_max": 1.25,
            "validation_ratio": VALIDATION_RATIO,
            "random_seed": RANDOM_SEED,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "min_delta": MIN_DELTA,
        },
    }, path)


def save_graph(history):
    if not history["train_loss"]:
        return
    e = history["epoch"] if history.get("epoch") else range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    ax[0].plot(e, history["train_loss"], label="Train Loss")
    ax[0].plot(e, history["val_loss"], label="Val Loss")
    ax[0].plot(e, history["density_loss"], "--", label="Train Density Loss")
    ax[0].plot(e, history["val_density_loss"], "--", label="Val Density Loss")
    ax[0].set_ylabel("Loss"); ax[0].legend(); ax[0].grid(True)
    ax[0].set_title("Multi-scale + Differential LR + EMA")
    ax[1].plot(e, history["val_mae"], label="Validation MAE")
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("MAE"); ax[1].legend(); ax[1].grid(True)
    ax[1].set_title("Validation MAE")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "training_graph.png", dpi=200)
    plt.close(fig)


def save_csv(history):
    fields = ["epoch","train_loss","density_loss","count_loss","val_loss","val_density_loss",
              "val_count_loss","val_mae","val_mse","val_rmse","frontend_lr","backend_lr","epoch_time"]
    with open(CSV_LOG_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for i in range(len(history["train_loss"])):
            w.writerow({
                "epoch": history["epoch"][i], "train_loss": history["train_loss"][i],
                "density_loss": history["density_loss"][i], "count_loss": history["count_loss"][i],
                "val_loss": history["val_loss"][i], "val_density_loss": history["val_density_loss"][i],
                "val_count_loss": history["val_count_loss"][i], "val_mae": history["val_mae"][i],
                "val_mse": history["val_mse"][i], "val_rmse": history["val_rmse"][i],
                "frontend_lr": history["frontend_lr"][i], "backend_lr": history["backend_lr"][i],
                "epoch_time": history["epoch_time"][i],
            })


def main():
    print("="*72)
    print("CSRNet-B - MAE-TUNED V1 (MSE density + count-aware loss + EMA)")
    print("="*72)
    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Frontend LR: {FRONTEND_LR} | Backend LR: {BACKEND_LR}")
    print(f"MSE density + normalized count loss weight {COUNT_LOSS_WEIGHT}")
    print(f"Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"Scale augmentation: 0.75-1.25 (random crops only)")
    print(f"EMA decay: {EMA_DECAY}")
    print(f"Output: {CHECKPOINT_DIR}")
    print()

    train_ds, val_ds, train_loader, val_loader = create_dataloaders()
    train_images = len(train_ds) // TRAIN_SAMPLES_PER_IMAGE
    print(f"Train images: {train_images} | Train samples: {len(train_ds)} | Val images: {len(val_ds)}")

    model = CSRNetB(pretrained=USE_PRETRAINED_VGG).to(DEVICE)
    ema = ModelEMA(model, EMA_DECAY)
    ema.ema.to(DEVICE)

    frontend_params = list(model.frontend.parameters())
    backend_params = list(model.backend.parameters()) + list(model.output_layer.parameters())
    optimizer = Adam([
        {"params": frontend_params, "lr": FRONTEND_LR},
        {"params": backend_params, "lr": BACKEND_LR},
    ], weight_decay=WEIGHT_DECAY)

    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-7)
    scaler = GradScaler("cuda", enabled=USE_AMP)

    history = {k: [] for k in [
        "epoch","train_loss","density_loss","count_loss","val_loss","val_density_loss",
        "val_count_loss","val_mae","val_mse","val_rmse","frontend_lr","backend_lr","epoch_time"
    ]}

    best_loss = float("inf"); best_mae_loss = float("inf"); global_best_mae = float("inf")
    best_loss_epoch = 0; best_mae_epoch = 0; patience = 0; start_epoch = 1

    if RESUME:
        if not RESUME_CHECKPOINT.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {RESUME_CHECKPOINT}")
        ckpt = torch.load(RESUME_CHECKPOINT, map_location=DEVICE)
        cfg = ckpt.get("config", {})
        expected = {
            "experiment_name": EXPERIMENT_NAME,
            "frontend_lr": FRONTEND_LR,
            "backend_lr": BACKEND_LR,
            "count_loss_weight": COUNT_LOSS_WEIGHT,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "ema_decay": EMA_DECAY,
        }
        for k, v in expected.items():
            if cfg.get(k) != v:
                raise RuntimeError(f"Resume blocked: {k} mismatch ({cfg.get(k)!r} != {v!r})")
        model.load_state_dict(ckpt["model_state_dict"])
        ema.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_loss = ckpt.get("best_val_loss", best_loss)
        best_mae_loss = ckpt.get("best_mae_at_best_loss", best_mae_loss)
        global_best_mae = ckpt.get("global_best_mae", global_best_mae)
        best_loss_epoch = ckpt.get("best_loss_epoch", 0)
        best_mae_epoch = ckpt.get("best_mae_epoch", 0)
        patience = ckpt.get("epochs_without_improvement", 0)
        if CSV_LOG_PATH.exists():
            try:
                with open(CSV_LOG_PATH, newline="", encoding="utf-8") as f:
                    previous_rows = list(csv.DictReader(f))
                numeric_fields = [k for k in history if k != "epoch"]
                for row in previous_rows:
                    ep = int(float(row.get("epoch", 0)))
                    if ep >= start_epoch:
                        continue
                    history["epoch"].append(ep)
                    for key in numeric_fields:
                        if row.get(key, "") != "":
                            history[key].append(float(row[key]))
                # Ensure every history series has the same length. If an older CSV is
                # incomplete, skip restoring it rather than saving misaligned history.
                lengths = {len(v) for v in history.values()}
                if len(lengths) > 1:
                    history = {k: [] for k in history}
                    print("Warning: prior CSV history was incomplete; starting fresh log history.")
            except (OSError, ValueError, csv.Error) as exc:
                print(f"Warning: could not restore previous CSV history: {exc}")
        print(f"Resuming from epoch {ckpt['epoch']}")

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        t0 = time.time()
        train_loss, dloss, closs = train_one_epoch(model, ema, train_loader, optimizer, scaler)
        val_loss, vd, vc, val_mae, val_mse, val_rmse = validate(ema.ema, val_loader)
        scheduler.step(val_mae)

        flr, blr = optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"]
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss); history["density_loss"].append(dloss)
        history["count_loss"].append(closs); history["val_loss"].append(val_loss)
        history["val_density_loss"].append(vd); history["val_count_loss"].append(vc)
        history["val_mae"].append(val_mae); history["val_mse"].append(val_mse)
        history["val_rmse"].append(val_rmse); history["frontend_lr"].append(flr)
        history["backend_lr"].append(blr); history["epoch_time"].append(time.time()-t0)

        loss_improved = val_loss < best_loss - MIN_DELTA
        mae_improved = val_mae < global_best_mae - MIN_DELTA
        if loss_improved:
            best_loss, best_mae_loss, best_loss_epoch = val_loss, val_mae, epoch
            save_checkpoint(CHECKPOINT_DIR/"best_csrnet_b_loss.pth", model, ema, optimizer, scheduler,
                            epoch, best_loss, best_mae_loss, global_best_mae, best_loss_epoch, best_mae_epoch, patience)

        if not mae_improved:
            patience += 1

        if mae_improved:
            global_best_mae, best_mae_epoch, patience = val_mae, epoch, 0
            save_checkpoint(CHECKPOINT_DIR/"best_csrnet_b_mae.pth", model, ema, optimizer, scheduler,
                            epoch, best_loss, best_mae_loss, global_best_mae, best_loss_epoch, best_mae_epoch, patience)

        save_checkpoint(CHECKPOINT_DIR/"latest_csrnet_b_checkpoint.pth", model, ema, optimizer, scheduler,
                        epoch, best_loss, best_mae_loss, global_best_mae, best_loss_epoch, best_mae_epoch, patience)
        save_graph(history); save_csv(history)

        print(f"Epoch {epoch}: train={train_loss:.6f} val={val_loss:.6f} val_MAE={val_mae:.4f} "
              f"frontend_lr={flr:.2e} backend_lr={blr:.2e} patience={patience}/{EARLY_STOPPING_PATIENCE}")

        if patience >= EARLY_STOPPING_PATIENCE:
            print("Early stopping triggered: validation MAE did not improve within the patience window.")
            break

    best_path = CHECKPOINT_DIR/"best_csrnet_b_mae.pth"
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        ema.load_state_dict(ckpt["ema_state_dict"])

    save_checkpoint(CHECKPOINT_DIR/"final_csrnet_b.pth", model, ema, optimizer, scheduler,
                    best_mae_epoch or epoch, best_loss, best_mae_loss, global_best_mae,
                    best_loss_epoch, best_mae_epoch, patience)

    print("="*72)
    print("TRAINING COMPLETED")
    print(f"Best validation MAE: {global_best_mae:.4f} (epoch {best_mae_epoch})")
    print(f"Best validation loss: {best_loss:.6f} (epoch {best_loss_epoch})")
    print(f"Checkpoints: {CHECKPOINT_DIR}")
    print("="*72)


if __name__ == "__main__":
    main()
