from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from .io_utils import ensure_dir


def setup_logger(name: str = "secure_water_cps") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def create_run_directory(root: str | Path, experiment_name: str) -> Path:
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(root) / experiment_name / timestamp
    ensure_dir(run_dir)
    ensure_dir(run_dir / "plots")
    ensure_dir(run_dir / "checkpoints")
    ensure_dir(run_dir / "blockchain")
    return run_dir

