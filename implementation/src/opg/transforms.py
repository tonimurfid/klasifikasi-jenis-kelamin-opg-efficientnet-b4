"""PIL preprocessing preserving panoramic coverage, with seeded train-only RNG."""

from __future__ import annotations

from PIL import Image, ImageOps
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F


class OPGTransform:
    def __init__(self, config: dict, training: bool = False):
        self.config = config["preprocessing"]
        self.training = training
        self.interpolation = InterpolationMode(self.config["resize_interpolation"])

    @staticmethod
    def _uniform(low: float, high: float) -> float:
        return low + (high - low) * torch.rand(()).item()

    def __call__(self, image: Image.Image) -> torch.Tensor:
        # EXIF orientation is respected; anatomical orientation is never inferred.
        image = ImageOps.exif_transpose(image).convert("L")
        width, height = image.size
        edge = max(width, height)
        horizontal, vertical = edge - width, edge - height
        image = F.pad(image, [horizontal // 2, vertical // 2,
                              horizontal - horizontal // 2, vertical - vertical // 2],
                      fill=self.config["padding"]["fill_value"])
        image = F.resize(image, self.config["output_size"],
                         interpolation=self.interpolation, antialias=True)
        if self.training:
            aug = self.config["augmentation"]
            for operation in aug["operation_order"]:
                if torch.rand(()).item() >= aug["probabilities"][operation]:
                    continue
                if operation == "affine":
                    angle = self._uniform(-aug["rotation_degrees"], aug["rotation_degrees"])
                    tx, ty = aug["translation_fraction"]
                    translate = [round(self._uniform(-tx, tx) * image.width),
                                 round(self._uniform(-ty, ty) * image.height)]
                    image = F.affine(image, angle, translate, 1.0, [0.0, 0.0],
                                     interpolation=self.interpolation,
                                     fill=self.config["padding"]["fill_value"])
                elif operation == "brightness":
                    image = F.adjust_brightness(image, self._uniform(*aug["brightness_range"]))
                elif operation == "contrast":
                    image = F.adjust_contrast(image, self._uniform(*aug["contrast_range"]))
                else:
                    raise ValueError(f"Unsupported augmentation operation: {operation}")
        tensor = F.to_tensor(image.convert("RGB"))
        norm = self.config["normalization"]
        return F.normalize(tensor, norm["mean"], norm["std"])
