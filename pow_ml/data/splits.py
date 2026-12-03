"""Time-based splits. Never random: a later period is never used to train on an earlier one."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def time_split(frame: pd.DataFrame, time_col: str, val_fraction: float = 0.15, test_fraction: float = 0.15) -> Split:
    """Split by time quantiles: earliest rows train, then validation, then test."""
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1 or val_fraction + test_fraction >= 1:
        raise ValueError("fractions must be in (0, 1) and sum below 1")
    ordered = frame.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    stamps = pd.to_datetime(ordered[time_col], utc=True).astype("int64")
    values = stamps.to_numpy()
    val_cut = float(np.quantile(values, 1 - val_fraction - test_fraction))
    test_cut = float(np.quantile(values, 1 - test_fraction))
    train = ordered[stamps < val_cut]
    validation = ordered[(stamps >= val_cut) & (stamps < test_cut)]
    test = ordered[stamps >= test_cut]
    return Split(train=train, validation=validation, test=test)


def session_time_split(
    frame: pd.DataFrame, session_col: str, time_col: str, val_fraction: float = 0.15, test_fraction: float = 0.15
) -> Split:
    """Split ranking data by whole sessions ordered by their first timestamp, so no session straddles sets."""
    starts = frame.groupby(session_col)[time_col].min().sort_values(kind="mergesort")
    n = len(starts)
    n_test = max(1, round(n * test_fraction))
    n_val = max(1, round(n * val_fraction))
    test_ids = set(starts.index[n - n_test :])
    val_ids = set(starts.index[n - n_test - n_val : n - n_test])
    train_ids = set(starts.index[: n - n_test - n_val])
    return Split(
        train=frame[frame[session_col].isin(train_ids)].reset_index(drop=True),
        validation=frame[frame[session_col].isin(val_ids)].reset_index(drop=True),
        test=frame[frame[session_col].isin(test_ids)].reset_index(drop=True),
    )
