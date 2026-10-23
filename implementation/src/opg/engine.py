"""Initial training primitive. Full experiment orchestration follows GPU preflight."""

from __future__ import annotations

import torch
from torch import nn

from .model import binary_logits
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
