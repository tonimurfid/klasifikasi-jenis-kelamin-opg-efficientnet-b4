"""Reproducibility settings for future OPG training runs.

Launch the Python process with PYTHONHASHSEED=<run_seed> and
CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing torch. Call configure_run
before constructing the model, optimizer, transforms, or DataLoaders.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLIT_SUMMARY = ROOT / "docs/project/assets/adult_split_20260929/split_summary.json"


def locked_seeds() -> dict:
    summary = json.loads(SPLIT_SUMMARY.read_text())
    if summary["status"] != "FROZEN_SPLIT_NOT_TRAINED":
        raise ValueError("Unexpected split protocol status")
    return {
        "split": summary["split_seed"],
        "search": summary["search_seed"],
        "final": tuple(summary["final_training_seeds"]),
    }


def configure_run(seed: int):
    """Seed Python, NumPy, PyTorch CPU/CUDA, and a DataLoader generator.

    This intentionally raises when launch-time settings are absent; silently
    setting PYTHONHASHSEED after startup would not seed the current process.
    """
    if not isinstance(seed, int) or seed < 0 or seed >= 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if os.environ.get("PYTHONHASHSEED") != str(seed):
        raise RuntimeError("Start a new process with PYTHONHASHSEED=<run_seed>")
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
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """Pass as DataLoader(worker_init_fn=seed_worker, generator=generator)."""
    import numpy as np
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def capture_rng_state(generator) -> dict:
    """Save alongside a checkpoint when exact resumed-run order is required."""
    import numpy as np
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "dataloader_generator": generator.get_state(),
    }


def restore_rng_state(state: dict, generator) -> None:
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    generator.set_state(state["dataloader_generator"])
