"""Imported inside each RuscaRL Ray worker before PEFT initializes LoRA matrices."""

from __future__ import annotations

import os
import random

SEED = int(os.environ.get("DYNAMIC_RUBRICS_SEED", "42"))
random.seed(SEED)

try:
    import numpy as np

    np.random.seed(SEED)
except ImportError:
    pass

try:
    import torch

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
except ImportError:
    pass
