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

IMAGE_DIR = ROOT_DIR / "dataset" / "ShanghaiTech" / "part_B" / "train_data" / "images"
DENSITY_DIR = ROOT_DIR / "density_maps" / "part_B"

EXPERIMENT_NAME = "partB_csrnet_v1"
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
CSV_LOG_PATH = LOG_DIR / "csrnet_b_partB_training_log.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

torch.manual_seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

for folder in (CHECKPOINT_DIR, GRAPH_DIR, LOG_DIR):
    folder.mkdir(parents=True, exist_ok=True)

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
            ema_p.mul_(self.decay).add_(model_params[name].detach(), alpha=1.0-self.decay)
        for name, ema_b in dict(self.ema.named_buffers()).items():
            name_buf = dict(model.named_buffers())[name]
            name_buf.copy_(name_buf.detach())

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
    original_sum = target.float().sum(dim=(1, 2, 3), keepdim=True)
    resized_sum = resized.float().sum(dim=(1, 2, 3), keepdim=True)
    return resized * original_sum / (resized_sum + 1e-8)


def train_one_epoch(model, ema, loader, optimizer, scaler):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = [0.0, 0.0, 0.0]
    for i, (images, targets, _) in enumerate(loader):
        images = images.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)
        with autocast(device_type="cuda", enabled=USE_AMP):
            outputs = model(images)
            target = resize_target(targets, outputs)
            dloss = density_criterion(outputs, target)
            closs = count_loss(outputs, target)
            loss = dloss + COUNT_LOSS_WEIGHT * closs
            start = (i // GRADIENT_ACCUMULATION_STEPS) * GRADIENT_ACCUMULATION_STEPS
            window_size = min(GRADIENT_ACCUMULATION_STEPS, len(loader)-start)
            backward_loss = loss / window_size
        scaler.scale(backward_loss).backward()

        boundary = ((i+1) % GRADIENT_ACCUMULATION_STEPS == 0) or (i+1 == len(loader))
        if boundary:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_VALUE)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)

        totals[0] += loss.item()
        totals[1] += dloss.item()
        totals[2] += closs.item()
    n = max(1, len(loader))
    return tuple(v/n for v in totals)


@torch.no_grad()
def validate(model, loader):
    model.eval()
    sums = [0.0] * 5
    for images, targets, _ in loader:
        images = images.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)
        with autocast(device_type="cuda", enabled=USE_AMP):
            outputs = model(images)
            target = resize_target(targets, outputs)
            dloss = density_criterion(outputs, target)
            closs = count_loss(outputs, target)
            loss = dloss + COUNT_LOSS_WEIGHT * closs
        errors = outputs.float().sum(dim=(1,2,3)) - targets.float().sum(dim=(1,2,3))
        sums[0] += loss.item()
        sums[1] += dloss.item()
        sums[2] += closs.item()
        sums[3] += errors.abs().mean().item()
        sums[4] += errors.square().mean().item()
    n = max(1, len(loader))
    mse = sums[4]/n
    return sums[0]/n, sums[1]/n, sums[2]/n, sums[3]/n, mse, mse**0.5


def save_checkpoint(path, model, ema, optimizer, scheduler, epoch, best_loss, best_mae,
                    global_best_mae, best_loss_epoch, best_mae_epoch, patience):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_loss": best_loss,
        "best_mae_at_best_loss": best_mae,
        "global_best_mae": global_best_mae,
        "best_loss_epoch": best_loss_epoch,
        "best_mae_epoch": best_mae_epoch,
        "epochs_without_improvement": patience,
        "config": {
            "experiment_name": EXPERIMENT_NAME,
            "dataset": "ShanghaiTech Part B",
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
            "pretrained_vgg": USE_PRETRAINED_VGG,
        },
    }, path)


def save_graph(history):
    if not history["train_loss"]:
        return
    fig, ax = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    ax[0].plot(history["epoch"], history["train_loss"], label="Train loss")
    ax[0].plot(history["epoch"], history["val_loss"], label="Validation loss")
    ax[0].plot(history["epoch"], history["density_loss"], "--", label="Train density loss")
    ax[0].plot(history["epoch"], history["val_density_loss"], "--", label="Validation density loss")
    ax[0].set_ylabel("Loss"); ax[0].legend(); ax[0].grid(True)
    ax[0].set_title("ShanghaiTech Part B CSRNet-B training")
    ax[1].plot(history["epoch"], history["val_mae"], label="Validation MAE")
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("MAE"); ax[1].legend(); ax[1].grid(True)
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "training_graph.png", dpi=200)
    plt.close(fig)


def save_csv(history):
    fields = ["epoch","train_loss","density_loss","count_loss","val_loss","val_density_loss",
              "val_count_loss","val_mae","val_mse","val_rmse","frontend_lr","backend_lr","epoch_time"]
    with open(CSV_LOG_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i in range(len(history["epoch"])):
            writer.writerow({key: history[key][i] for key in fields})


def main():
    print("="*72)
    print("CSRNet-B TRAINING - SHANGHAITECH PART B")
    print(f"Device: {DEVICE}")
    print(f"Frontend LR={FRONTEND_LR:.1e}, Backend LR={BACKEND_LR:.1e}")
    print(f"Loss=MSE density + {COUNT_LOSS_WEIGHT} * SmoothL1 count")
    print(f"AMP={USE_AMP}; accumulation={GRADIENT_ACCUMULATION_STEPS}; EMA={EMA_DECAY}")
    print(f"Images: {IMAGE_DIR}")
    print(f"Density maps: {DENSITY_DIR}")
    print(f"Output: {CHECKPOINT_DIR}")
    print("="*72)

    train_ds, val_ds, train_loader, val_loader = create_dataloaders()
    train_images = len(train_ds) // TRAIN_SAMPLES_PER_IMAGE
    print(f"Training images: {train_images}; augmented samples: {len(train_ds)}; validation images: {len(val_ds)}")

    model = CSRNetB(pretrained=USE_PRETRAINED_VGG).to(DEVICE)
    ema = ModelEMA(model, EMA_DECAY)
    ema.ema.to(DEVICE)
    optimizer = Adam([
        {"params": list(model.frontend.parameters()), "lr": FRONTEND_LR},
        {"params": list(model.backend.parameters()) + list(model.output_layer.parameters()), "lr": BACKEND_LR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-7)
    scaler = GradScaler("cuda", enabled=USE_AMP)

    keys = ["epoch","train_loss","density_loss","count_loss","val_loss","val_density_loss",
            "val_count_loss","val_mae","val_mse","val_rmse","frontend_lr","backend_lr","epoch_time"]
    history = {k: [] for k in keys}
    best_loss = float("inf")
    global_best_mae = float("inf")
    best_loss_epoch = best_mae_epoch = 0
    best_mae_at_best_loss = float("inf")
    patience = 0
    start_epoch = 1

    if RESUME:
        if not RESUME_CHECKPOINT.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {RESUME_CHECKPOINT}")
        ckpt = torch.load(RESUME_CHECKPOINT, map_location=DEVICE)
        cfg = ckpt.get("config", {})
        for key, expected in {
            "experiment_name": EXPERIMENT_NAME,
            "dataset": "ShanghaiTech Part B",
            "frontend_lr": FRONTEND_LR,
            "backend_lr": BACKEND_LR,
            "count_loss_weight": COUNT_LOSS_WEIGHT,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "ema_decay": EMA_DECAY,
        }.items():
            if cfg.get(key) != expected:
                raise RuntimeError(f"Resume blocked: config mismatch for {key}: {cfg.get(key)!r} != {expected!r}")
        model.load_state_dict(ckpt["model_state_dict"])
        ema.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_loss = ckpt.get("best_val_loss", best_loss)
        best_mae_at_best_loss = ckpt.get("best_mae_at_best_loss", best_mae_at_best_loss)
        global_best_mae = ckpt.get("global_best_mae", global_best_mae)
        best_loss_epoch = ckpt.get("best_loss_epoch", 0)
        best_mae_epoch = ckpt.get("best_mae_epoch", 0)
        patience = ckpt.get("epochs_without_improvement", 0)
        print(f"Resuming from epoch {ckpt['epoch']}")

    for epoch in range(start_epoch, MAX_EPOCHS+1):
        start = time.time()
        train_loss, dloss, closs = train_one_epoch(model, ema, train_loader, optimizer, scaler)
        val_loss, vd, vc, val_mae, val_mse, val_rmse = validate(ema.ema, val_loader)
        scheduler.step(val_mae)
        flr, blr = optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"]
        row = {
            "epoch": epoch, "train_loss": train_loss, "density_loss": dloss, "count_loss": closs,
            "val_loss": val_loss, "val_density_loss": vd, "val_count_loss": vc,
            "val_mae": val_mae, "val_mse": val_mse, "val_rmse": val_rmse,
            "frontend_lr": flr, "backend_lr": blr, "epoch_time": time.time()-start,
        }
        for k in keys:
            history[k].append(row[k])

        if val_loss < best_loss - MIN_DELTA:
            best_loss = val_loss
            best_mae_at_best_loss = val_mae
            best_loss_epoch = epoch
            save_checkpoint(CHECKPOINT_DIR/"best_csrnet_b_loss.pth", model, ema, optimizer, scheduler,
                            epoch, best_loss, best_mae_at_best_loss, global_best_mae,
                            best_loss_epoch, best_mae_epoch, patience)

        if val_mae < global_best_mae - MIN_DELTA:
            global_best_mae = val_mae
            best_mae_epoch = epoch
            patience = 0
            save_checkpoint(CHECKPOINT_DIR/"best_csrnet_b_mae.pth", model, ema, optimizer, scheduler,
                            epoch, best_loss, best_mae_at_best_loss, global_best_mae,
                            best_loss_epoch, best_mae_epoch, patience)
        else:
            patience += 1

        save_checkpoint(CHECKPOINT_DIR/"latest_csrnet_b_checkpoint.pth", model, ema, optimizer, scheduler,
                        epoch, best_loss, best_mae_at_best_loss, global_best_mae,
                        best_loss_epoch, best_mae_epoch, patience)
        save_graph(history)
        save_csv(history)
        print(f"Epoch {epoch:03d}/{MAX_EPOCHS}: train={train_loss:.6f} val={val_loss:.6f} "
              f"val_MAE={val_mae:.4f} val_RMSE={val_rmse:.4f} "
              f"LR(front/back)={flr:.2e}/{blr:.2e} patience={patience}/{EARLY_STOPPING_PATIENCE}")

        if patience >= EARLY_STOPPING_PATIENCE:
            print("Early stopping: validation MAE has not improved.")
            break

    best_path = CHECKPOINT_DIR/"best_csrnet_b_mae.pth"
    if best_path.exists():
        best = torch.load(best_path, map_location=DEVICE)
        model.load_state_dict(best["model_state_dict"])
        ema.load_state_dict(best["ema_state_dict"])
    final_epoch = history["epoch"][-1] if history["epoch"] else 0
    save_checkpoint(CHECKPOINT_DIR/"final_csrnet_b.pth", model, ema, optimizer, scheduler,
                    final_epoch, best_loss, best_mae_at_best_loss, global_best_mae,
                    best_loss_epoch, best_mae_epoch, patience)
    print("="*72)
    print(f"Training finished. Best validation MAE={global_best_mae:.4f} at epoch {best_mae_epoch}")
    print(f"Checkpoints: {CHECKPOINT_DIR}")
    print(f"Logs: {LOG_DIR}")
    print(f"Graphs: {GRAPH_DIR}")
    print("="*72)


if __name__ == "__main__":
    main()
