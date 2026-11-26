"""Reusable preprocessing transforms."""
import numpy as np

def safe_log_transform(values):
    """Apply log1p safely to non-negative numeric features."""
    return np.log1p(np.clip(values, 0, None))
