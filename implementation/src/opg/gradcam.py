"""Binary-logit Grad-CAM and dependency-light, in-memory RGB rendering.

These helpers do not load datasets, make evaluation selections, or write files.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from numbers import Real

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _floating_tensor(value: Tensor, name: str, dimensions: int) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not value.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype")
    if value.ndim != dimensions or any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must be a nonempty {dimensions}D tensor")
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} must contain only finite values")


def gradcam_maps(model: nn.Module, images: Tensor, labels: Tensor,
                 target_layer: str, normalization: str = "per_image_max") -> Tensor:
    """Return detached, per-image normalized Grad-CAM maps [B, H, W].

    The binary classifier must return one logit per image, as [B, 1] or [B].
    Labels must be real integer/floating tensors [B] containing exactly 0/1
    (floating labels match the training data loader). Class scores are z for 1
    and -z for 0. ``target_layer`` is a nonempty ``get_submodule`` path, e.g.
    ``features.8``, whose output is a single spatial activation [B, C, h, w].

    ``per_image_max`` (default) resizes the ReLU map, then divides by its
    positive maximum without subtracting its minimum. Constant positive maps
    become ones; all-zero maps stay zero. ``per_image_minmax`` instead removes
    the minimum and divides by the range; all constant maps become zeros.

    Runs in eval mode with autograd enabled, even inside no_grad/inference_mode.
    Only a forward hook is used, so in-place SiLU needs no backward hook.
    Parameter values, existing .grad buffers, input tensors, and every module's
    original training flag are preserved. Frozen models are supported. The
    returned tensor stays on the activation device and has image resolution.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(normalization, str):
        raise TypeError("normalization must be a string")
    if normalization not in ("per_image_max", "per_image_minmax"):
        raise ValueError("normalization must be 'per_image_max' or 'per_image_minmax'")
    _floating_tensor(images, "images [B, C, H, W]", 4)
    if not isinstance(labels, Tensor):
        raise TypeError("labels must be a torch.Tensor")
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if not labels.is_floating_point() and labels.dtype not in integer_dtypes:
        raise TypeError("labels must have a real integer or floating-point dtype")
    if labels.shape != (images.shape[0],):
        raise ValueError("labels must have shape [B] matching images")
    if not ((labels == 0) | (labels == 1)).all().item():
        raise ValueError("labels must contain only binary values 0 or 1")
    if not isinstance(target_layer, str):
        raise TypeError("target_layer must be a module-path string")
    if not target_layer:
        raise ValueError("target_layer must be a nonempty module path")
    try:
        target = model.get_submodule(target_layer)
    except (AttributeError, ValueError) as exc:
        raise ValueError(f"Invalid target_layer module: {target_layer!r}") from exc

    activations: list[Tensor] = []

    def capture(_module: nn.Module, _inputs: tuple, output: Tensor) -> None:
        if not isinstance(output, Tensor):
            raise ValueError("target_layer must output a single activation tensor")
        activations.append(output)

    training_states = [(module, module.training) for module in model.modules()]
    handle = target.register_forward_hook(capture)
    try:
        model.eval()
        with torch.inference_mode(False), torch.enable_grad():
            # A private leaf also supports a frozen backbone without touching the
            # caller's requires_grad flag or accumulating input gradients.
            inputs = images.detach().clone().requires_grad_(True)
            logits = model(inputs)
            if not isinstance(logits, Tensor) or logits.shape not in (
                (images.shape[0],), (images.shape[0], 1)
            ):
                raise ValueError("model must output one binary logit per image: [B] or [B, 1]")
            _floating_tensor(logits, "model logits", logits.ndim)
            if len(activations) != 1:
                raise ValueError("target_layer must execute exactly once per forward pass")
            activation = activations[0]
            _floating_tensor(activation, "target_layer activation [B, C, h, w]", 4)
            if activation.shape[0] != images.shape[0]:
                raise ValueError("target_layer activation batch must match images")
            if not activation.requires_grad or not logits.requires_grad:
                raise ValueError("target_layer activation must be differentiably connected to logits")
            signs = labels.to(device=logits.device, dtype=logits.dtype) * 2 - 1
            scores = logits.reshape(-1) * signs
            gradients, = torch.autograd.grad(
                scores.sum(), activation, allow_unused=True, create_graph=False
            )
            if gradients is None:
                raise ValueError("target_layer activation is not connected to logits")
            if not torch.isfinite(gradients).all().item():
                raise ValueError("target_layer gradients must contain only finite values")
            # Accumulate half-precision features in float32 for stable reduction.
            dtype = torch.float64 if activation.dtype == torch.float64 else torch.float32
            weights = gradients.to(dtype).mean(dim=(2, 3), keepdim=True)
            cams = (weights * activation.detach().to(dtype)).sum(dim=1, keepdim=True).relu()
            if not torch.isfinite(cams).all().item():
                raise ValueError("Grad-CAM maps must contain only finite values")
            if normalization == "per_image_minmax":
                # Prevent resizing roundoff on constant maps from being amplified
                # into a spurious heatmap. Max normalization never subtracts.
                cams = cams - cams.amin(dim=(2, 3), keepdim=True)
            cams = F.interpolate(cams, size=images.shape[-2:], mode="bilinear",
                                 align_corners=False).squeeze(1)
            if not torch.isfinite(cams).all().item():
                raise ValueError("Grad-CAM maps must contain only finite values")
            if normalization == "per_image_minmax":
                cams = cams - cams.amin(dim=(1, 2), keepdim=True)
            scale = cams.amax(dim=(1, 2), keepdim=True)
            # Avoid division by zero without suppressing tiny positive maps.
            return (cams / torch.where(scale > 0, scale, torch.ones_like(scale))).detach()
    finally:
        handle.remove()
        # Direct flags preserve mixed train/eval submodules as well as the root.
        for module, training in training_states:
            module.training = training


def render_maps(image_tensor: Tensor, map: Tensor, mean: Sequence[float],
                std: Sequence[float], alpha: float = 0.4,
                colormap: str = "jet") -> tuple[Image.Image, Image.Image, Image.Image]:
    """Return (heatmap, overlay, restored_input) as RGB PIL images, without I/O.

    ``image_tensor`` is normalized CHW (one or three channels); ``map`` is a
    finite floating HW map in [0, 1] of the same resolution. Mean/std must have
    one finite value per channel, with std > 0. Restored pixels are clipped to
    [0, 1]. Alpha is the heatmap contribution (0 = input, 1 = heatmap).
    Colormaps are the analytic ``jet`` ramp or black-to-``red`` intensity.
    """
    _floating_tensor(image_tensor, "image_tensor [C, H, W]", 3)
    _floating_tensor(map, "map [H, W]", 2)
    channels = image_tensor.shape[0]
    if channels not in (1, 3):
        raise ValueError("image_tensor must have one or three channels")
    if map.shape != image_tensor.shape[-2:]:
        raise ValueError("map spatial shape must match image_tensor")
    if ((map < 0) | (map > 1)).any().item():
        raise ValueError("map must be normalized to [0, 1]")
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError("alpha must be a real number in [0, 1]")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if colormap not in ("jet", "red"):
        raise ValueError("colormap must be 'jet' or 'red'")

    def normalization_values(values: Sequence[float], name: str) -> Tensor:
        try:
            tensor = torch.as_tensor(values, dtype=torch.float32, device="cpu")
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"{name} must contain one real value per channel") from exc
        if tensor.shape != (channels,) or not torch.isfinite(tensor).all().item():
            raise ValueError(f"{name} must contain one finite value per channel")
        return tensor[:, None, None]

    means = normalization_values(mean, "mean")
    stds = normalization_values(std, "std")
    if (stds <= 0).any().item():
        raise ValueError("std values must be positive")
    restored = image_tensor.detach().to(device="cpu", dtype=torch.float32) * stds + means
    pixels = restored.clamp(0, 1).permute(1, 2, 0).numpy()
    if channels == 1:
        pixels = np.repeat(pixels, 3, axis=2)
    intensity = map.detach().to(device="cpu", dtype=torch.float32).numpy()
    if colormap == "jet":
        heat = np.stack([np.clip(1.5 - np.abs(4 * intensity - center), 0, 1)
                         for center in (3, 2, 1)], axis=-1)
    else:
        heat = np.stack((intensity, np.zeros_like(intensity), np.zeros_like(intensity)), axis=-1)

    def rgb(values: np.ndarray) -> Image.Image:
        return Image.fromarray(np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8))

    return rgb(heat), rgb((1 - alpha) * pixels + alpha * heat), rgb(pixels)
