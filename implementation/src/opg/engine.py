"""Training, validation, model selection and serializable checkpoints."""

from __future__ import annotations

import torch
from torch import nn
import json
import os
from pathlib import Path
import time
import math

from .model import binary_logits, binary_probabilities
from .reproducibility import capture_rng_state, restore_rng_state


def make_optimizer(model, config: dict):
    settings = config["training"]
    adam = settings["optimizer"]
    return torch.optim.Adam(model.parameters(), lr=settings["baseline"]["learning_rate"],
                            weight_decay=settings["baseline"]["weight_decay"],
                            betas=tuple(adam["betas"]), eps=adam["epsilon"])


def train_step(model, batch, optimizer, device) -> dict:
    model.train()
    images, labels = batch["image"].to(device), batch["label"].to(device)
    optimizer.zero_grad(set_to_none=True)
    logits = binary_logits(model, images)
    if labels.shape != logits.shape or labels.dtype != torch.float32:
        raise ValueError("BCE labels must be float32 and match the logit shape")
    loss = nn.BCEWithLogitsLoss(reduction="mean")(logits, labels)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite BCE")
    loss.backward()
    gradient_norms = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            raise ValueError(f"Missing gradient: {name}")
        if not torch.isfinite(parameter.grad).all():
            raise ValueError(f"Nonfinite gradient: {name}")
        if name in {"features.0.0.weight", "classifier.1.weight"}:
            norm = parameter.grad.detach().norm().item()
            if norm <= 0:
                raise ValueError(f"Zero gradient on required layer: {name}")
            gradient_norms[name] = norm
    optimizer.step()
    return {"batch_size": len(labels), "loss": loss.detach().item(),
            "logit_shape": list(logits.shape), "gradient_norms": gradient_norms}


def save_checkpoint(path, model, optimizer, generator, *, config: dict, metadata: dict):
    """Only create new checkpoints; preflight files cannot replace final weights."""
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "rng": capture_rng_state(generator), "config": config, "metadata": metadata}
    with open(path, "xb") as stream:
        torch.save(payload, stream)


def load_checkpoint(path, model, optimizer=None, generator=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if generator is not None:
        restore_rng_state(checkpoint["rng"], generator)
    return checkpoint["metadata"]


class SelectionState:
    """Checkpoint ties use BCE; patience resets only on a strict BA increase."""

    def __init__(self, patience, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best_key = None
        self.best_ba = float("-inf")
        self.stale_epochs = 0

    def update(self, ba, bce, epoch):
        if ba is None or not all(math.isfinite(v) for v in [ba, bce]):
            raise ValueError("Validation BA and BCE must be defined and finite")
        key = (-ba, bce, epoch)
        save = self.best_key is None or key < self.best_key
        if save:
            self.best_key = key
        if ba > self.best_ba + self.min_delta:
            self.best_ba = ba
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        return save, self.stale_epochs >= self.patience


def train_epoch(model, loader, optimizer, device, scaler):
    model.train()
    total_loss, total = 0.0, 0
    for batch in loader:
        images, labels = batch["image"].to(device), batch["label"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, enabled=scaler.is_enabled()):
            logits = binary_logits(model, images)
            if logits.shape != labels.shape or labels.dtype != torch.float32:
                raise ValueError("BCE labels must be float32 and match the logits")
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training BCE")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all()):
                raise ValueError(f"Missing/nonfinite training gradient: {name}")
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.detach().item() * len(labels)
        total += len(labels)
    if not total:
        raise ValueError("Empty training loader")
    return total_loss / total


def evaluate_loader(model, loader, device, threshold=0.5, mixed_precision=False):
    from .metrics import binary_metrics

    model.eval()
    total_loss, labels_all, probabilities, predictions = 0.0, [], [], []
    with torch.no_grad():
        for batch in loader:
            images, labels = batch["image"].to(device), batch["label"].to(device)
            with torch.autocast(device_type=device, enabled=mixed_precision):
                logits = binary_logits(model, images)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise ValueError("Nonfinite evaluation output")
            scores = binary_probabilities(logits).cpu().tolist()
            targets = labels.to(dtype=torch.int64).cpu().tolist()
            total_loss += loss.item()
            labels_all.extend(targets)
            probabilities.extend(scores)
            for sample_id, label, logit, probability in zip(batch["sample_id"], targets,
                                                          logits.float().cpu().tolist(), scores):
                predictions.append({"sample_id": sample_id, "label": label, "logit": logit,
                                    "probability": probability, "prediction": int(probability >= threshold)})
    if len({row["sample_id"] for row in predictions}) != len(predictions):
        raise ValueError("An image was evaluated more than once")
    metrics = binary_metrics(labels_all, probabilities, threshold=threshold)
    return {"bce": total_loss / len(labels_all), "metrics": metrics, "predictions": predictions}


def fit_model(model, train_loader, val_loader, optimizer, generator, config, directory, metadata):
    """One source-only run; callers launch separate processes for each seed."""
    directory = Path(directory)
    device = config["runtime"]["device"]
    amp = config["runtime"]["mixed_precision"]
    if amp and device != "cuda":
        raise ValueError("Mixed precision is supported only on CUDA")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    early = config["training"]["early_stopping"]
    selection = SelectionState(early["patience"], early["min_delta"])
    best = None
    checkpoint = directory / "best.pt"
    with (directory / "history.jsonl").open("x") as history:
        for epoch in range(1, config["training"]["max_epochs"] + 1):
            start = time.monotonic()
            train_bce = train_epoch(model, train_loader, optimizer, device, scaler)
            val = evaluate_loader(model, val_loader, device, config["evaluation"]["threshold"], amp)
            save, stop = selection.update(val["metrics"]["balanced_accuracy"], val["bce"], epoch)
            row = {"epoch": epoch, "train_bce": train_bce, "val_bce": val["bce"],
                   "val_metrics": val["metrics"], "checkpoint_selected": save,
                   "stale_epochs": selection.stale_epochs, "seconds": time.monotonic() - start}
            if save:
                best = row
                # This replaces only this attempt's generated best checkpoint.
                temporary = directory / "best.pending.pt"
                payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "rng": capture_rng_state(generator), "scaler": scaler.state_dict(),
                           "config": {k: v for k, v in config.items() if not k.startswith("_")},
                           "metadata": dict(metadata, epoch=epoch, val_bce=val["bce"],
                                            val_metrics=val["metrics"])}
                with temporary.open("xb") as stream:
                    torch.save(payload, stream)
                os.replace(temporary, checkpoint)
            history.write(json.dumps(row, allow_nan=False) + "\n")
            history.flush()
            if stop:
                break
    return {"best_epoch": best["epoch"], "val_bce": best["val_bce"],
            "val_metrics": best["val_metrics"], "epochs_completed": epoch,
            "early_stopped": stop, "checkpoint": str(checkpoint)}
