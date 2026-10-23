"""Torch adapters over the audited frozen manifest; no split regeneration."""

from __future__ import annotations

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from .manifests import load_records
from .reproducibility import seed_worker
from .transforms import OPGTransform


class OPGDataset(Dataset):
    def __init__(self, records, transform):
        self.records = tuple(records)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record.path) as image:
            tensor = self.transform(image)
        if tensor.shape != (3, 380, 380) or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid input tensor for {record.sample_id}")
        return {"image": tensor, "label": torch.tensor(float(record.label), dtype=torch.float32),
                "sample_id": record.sample_id, "source": record.source}


def build_loader(config: dict, source: str, split: str, generator, *,
                 allow_test: bool = False, limit: int | None = None):
    if split == "test" and not allow_test:
        raise ValueError("Test loading requires an explicit evaluation phase")
    records = sorted(load_records(config, source=source, split=split), key=lambda r: r.sample_id)
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        records = records[:limit]
    dataset = OPGDataset(records, OPGTransform(config, training=split == "train"))
    return DataLoader(dataset, batch_size=config["training"]["batch_size"],
                      shuffle=split == "train", drop_last=False,
                      num_workers=config["runtime"]["num_workers"],
                      worker_init_fn=seed_worker, generator=generator,
                      pin_memory=config["runtime"]["device"] == "cuda",
                      persistent_workers=False)
