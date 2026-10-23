"""Torchvision EfficientNet-B4 with a one-logit head and verified normalization."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import EfficientNet_B4_Weights, efficientnet_b4


def resolve_weights(weights_id: str):
    if weights_id != "EfficientNet_B4_Weights.IMAGENET1K_V1":
        raise ValueError("An explicit supported ImageNet weight identity is required")
    return EfficientNet_B4_Weights.IMAGENET1K_V1


def build_model(config: dict, *, pretrained: bool = True):
    weights = resolve_weights(config["model"]["weights_id"])
    reference = weights.transforms()
    norm = config["preprocessing"]["normalization"]
    if list(norm["mean"]) != list(reference.mean) or list(norm["std"]) != list(reference.std):
        raise ValueError("Normalization differs from the explicitly selected pretrained weights")
    model = efficientnet_b4(weights=weights if pretrained else None,
                            dropout=config["model"]["dropout_probability"], progress=False)
    features = model.classifier[1].in_features
    if features != 1792:
        raise ValueError("Unexpected B4 feature dimension")
    model.classifier[1] = nn.Linear(features, 1)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model


def binary_logits(model, images):
    logits = model(images)
    if logits.shape != (images.shape[0], 1):
        raise ValueError(f"Expected [batch, 1] logits; received {tuple(logits.shape)}")
    return logits.squeeze(1)


def binary_probabilities(logits):
    """Use float32 sigmoid consistently, including under CUDA autocast."""
    return torch.sigmoid(logits.float())


def model_summary(model) -> dict:
    return {"architecture": "efficientnet_b4", "output_logits": 1,
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "head_in_features": model.classifier[1].in_features}
