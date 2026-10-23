"""Compatibility import for the canonical implementation/opg seed utilities."""

from __future__ import annotations

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "implementation/src"))

from opg.reproducibility import (  # noqa: E402,F401
    capture_rng_state,
    configure_run,
    locked_seeds,
    restore_rng_state,
    seed_worker,
)
