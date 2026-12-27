"""Chronological folds and label-free residual model inputs for the one-hour forecast."""
import numpy as np
import pandas as pd

from src.data.features import CALENDAR, CHANGES, ROLL


def expanding_blocks(hours, folds=3):
    if folds != 3 or len(hours) < 60 or not (hours[1:] - hours[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError("Three folds on a consecutive hourly training interval required")
    for block in np.array_split(np.arange(len(hours)//2, len(hours)), folds):
        history = hours[:block[0]]
        split_at = len(history)*4//5
        yield history[:split_at], history[split_at:], hours[block]


def residual_features(tree, base, channels):
    if not tree.index.equals(base.index) or not base.index.is_unique:
        raise ValueError("Independent base predictions must align exactly with the feature timestamps")
    cols = ["PM2_5_lag1"]
    for field in channels:
        for width in ROLL:
            cols.extend([f"{field}_mean{width}", f"{field}_std{width}"])
        for width in (6, 24):
            cols.extend([f"{field}_min{width}", f"{field}_max{width}"])
        if field == "PM2_5":
            cols.extend(f"{field}_change{h}" for h in CHANGES)
        cols.extend(f"{field}_missing_lag{h}" for h in (1, 2, 3, 6, 12, 24))
        cols.append(f"{field}_missing_count24")
    result = tree[cols + list(CALENDAR)].copy()
    result.insert(0, "predicted_change", base - result.PM2_5_lag1)
    result.insert(0, "y_pred_base_raw", base)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Nonfinite residual features")
    return result


def regressor_params(seed, threads):
    return dict(objective="regression_l1", n_estimators=300, learning_rate=.03,
                num_leaves=15, max_depth=4, min_child_samples=20, reg_alpha=.1,
                reg_lambda=1., random_state=seed, n_jobs=threads)
