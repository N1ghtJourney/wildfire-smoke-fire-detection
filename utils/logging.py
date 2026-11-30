"""utils/logging.py - seeding and run logging shared by all members."""
import json
import os
import random
import time
from pathlib import Path

import numpy as np


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def log_run(out_dir, name, params, metrics=None):
    """Save hyperparameters, seed and metrics as JSON (reproducibility)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"name": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
              "params": params, "metrics": metrics or {}}
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=2))
    return record
