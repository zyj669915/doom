"""Declared engineering readout from graded optic-lobe activity."""
from __future__ import annotations

import numpy as np


def field_scores(deviation: np.ndarray, column: np.ndarray, column_az: np.ndarray, side: np.ndarray):
    left_cols = (column_az > 0) & (side == 1)
    right_cols = (column_az < 0) & (side == 2)
    left = int(np.isin(column, np.flatnonzero(left_cols)).sum())
    right = int(np.isin(column, np.flatnonzero(right_cols)).sum())
    return left, right


def turn_from_score(score: float, gain: float = 0.02, limit: float = 6.0) -> float:
    return float(np.clip(score * gain, -limit, limit))
