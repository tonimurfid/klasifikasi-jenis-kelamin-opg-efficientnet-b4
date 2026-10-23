"""The canonical seed implementation for scripts and research runs."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path


def locked_seeds() -> dict:
    root = Path(__file__).resolve().parents[3]
    summary = json.loads((root / "docs/project/assets/adult_split_20260929/split_summary.json").read_text())
    if summary["status"] != "FROZEN_SPLIT_NOT_TRAINED":
        raise ValueError("Unexpected split protocol status")
    return {"split": summary["split_seed"], "search": summary["search_seed"],
            "final": tuple(summary["final_training_seeds"])}


def configure_run(seed: int):
    """Seed all RNGs before constructing transforms, loaders, or models."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if os.environ.get("PYTHONHASHSEED") != str(seed):
        raise RuntimeError("Launch with PYTHONHASHSEED=<run_seed> before Python startup")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing torch")
    import numpy as np
    import torch

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        raise RuntimeError("configure_run must precede CUDA initialization")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return torch.Generator().manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    import numpy as np
    import torch

    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def capture_rng_state(generator) -> dict:
    """Use tensor/plain Python payloads compatible with weights_only loading."""
    import numpy as np
    import torch

    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (state[0], state[1].tolist(), state[2], state[3], state[4]),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "dataloader_generator": generator.get_state(),
    }


def restore_rng_state(state: dict, generator) -> None:
    import numpy as np
    import torch

    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32),
                         numpy_state[2], numpy_state[3], numpy_state[4]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])
    generator.set_state(state["dataloader_generator"].cpu())
