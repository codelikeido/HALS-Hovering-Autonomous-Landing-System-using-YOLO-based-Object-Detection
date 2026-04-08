"""
utils/config_loader.py
Loads and validates config/config.yaml, provides typed access.
"""
import yaml
import numpy as np
from pathlib import Path


def load_config(path: str = None) -> dict:
    if path is None:
        path = Path(__file__).parent.parent / "config" / "config.yaml"
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_camera_matrix(cfg: dict) -> np.ndarray:
    c = cfg["camera"]
    return np.array([
        [c["fx"],    0,   c["cx"]],
        [   0,    c["fy"], c["cy"]],
        [   0,       0,      1   ]
    ], dtype=np.float64)


def get_dist_coeffs(cfg: dict) -> np.ndarray:
    return np.array(cfg["camera"]["dist_coeffs"], dtype=np.float64)
