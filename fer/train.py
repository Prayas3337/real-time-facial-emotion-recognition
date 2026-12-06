"""Train one model; validation selects checkpoints, test data is never loaded here."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from config import CHECKPOINTS_DIR, REPORTS_DIR, SEED, TrainConfig
from .data import load_fer_csv, dataset_splits, class_weights, FERDataset
from .losses import FocalLoss
from .models import build_model, MobileNetFER

def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(x); loss = criterion(logits, y)
            if training: loss.backward(); optimizer.step()
        total += len(y); correct += (logits.argmax(1) == y).sum().item()
        loss_sum += loss.item() * len(y)
    return {"loss": loss_sum / total, "accuracy": correct / total}

def train(args):
    seed_everything(args.seed)
    if str(args.device).startswith("cpu"):
        # Avoid severe thread oversubscription on high-core desktop CPUs.
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(1)
    cfg = TrainConfig(batch_size=args.batch_size, epochs=args.epochs)
    frame = load_fer_csv(args.csv)
    labels = frame.emotion.to_numpy()
    train_idx, val_idx, test_idx = dataset_splits(frame, cfg.val_fraction, cfg.test_fraction, args.seed)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True); REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    # Persist split membership for exact reproducibility. Training only constructs train/val loaders.
    split_file = REPORTS_DIR / f"{args.model}_split.json"
    split_file.write_text(json.dumps({"train": train_idx.tolist(), "validation": val_idx.tolist(),
                                      "test": test_idx.tolist(), "seed": args.seed}, indent=2))
    weights = class_weights(labels, train_idx).to(args.device)
    train_loader = DataLoader(FERDataset(frame, train_idx, True), batch_size=cfg.batch_size,
                              shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(FERDataset(frame, val_idx, False), batch_size=cfg.batch_size,
                            shuffle=False, num_workers=cfg.num_workers)
    model = build_model(args.model, pretrained=not args.no_pretrained).to(args.device)
    criterion = FocalLoss(weights, cfg.focal_gamma) if args.focal else nn.CrossEntropyLoss(weight=weights)
    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best, best_state = float("inf"), None
    for epoch in range(args.epochs):
        if isinstance(model, MobileNetFER) and epoch == args.unfreeze_epoch:
            model.unfreeze_last_blocks(args.unfreeze_blocks)
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                          lr=args.learning_rate * .1, weight_decay=1e-4)
        elif epoch == 0:
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                          lr=args.learning_rate, weight_decay=1e-4)
        tr = run_epoch(model, train_loader, criterion, optimizer, args.device)
        va = run_epoch(model, val_loader, criterion, None, args.device)
        for key, val in (("train_loss", tr["loss"]), ("val_loss", va["loss"]),
                         ("train_accuracy", tr["accuracy"]), ("val_accuracy", va["accuracy"])):
            history[key].append(val)
        print(f"epoch {epoch+1}/{args.epochs} train_loss={tr['loss']:.4f} val_loss={va['loss']:.4f}")
        if va["loss"] < best:
            best = va["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    out = CHECKPOINTS_DIR / f"{args.model}.pt"
    torch.save({"model": args.model, "state_dict": best_state, "class_names": list(__import__('config').CLASS_NAMES),
                "image_size": 48, "seed": args.seed, "best_val_loss": best}, out)
    (REPORTS_DIR / f"{args.model}_history.json").write_text(json.dumps(history, indent=2))
    print(f"Saved validation-selected checkpoint: {out}")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, type=Path); p.add_argument("--model", choices=["cnn", "mobilenet"], required=True)
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-3); p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-pretrained", action="store_true"); p.add_argument("--focal", action="store_true")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--unfreeze-epoch", type=int, default=5); p.add_argument("--unfreeze-blocks", type=int, default=3)
    train(p.parse_args())
if __name__ == "__main__": main()

