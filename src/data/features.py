"""Features indexed by the target hour on the confirmed stage-one clock."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


LOOKBACK = 24
WEEK = 168
LAGS = (1, 2, 3, 6, 12, 24)
ROLL = (3, 6, 12, 24)
EXTREMA = (6, 12, 24)
CHANGES = (1, 3, 6)
CALENDAR = ("hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "month", "weekend")


def samples(frame):
    """Keep valid labels and identify the exact hours used by each reference forecast."""
    index = frame.index
    if index.empty or index.hasnans or not (index.to_series().diff().iloc[1:] == pd.Timedelta(hours=1)).all():
        raise ValueError("Expected unique consecutive printed hour labels")
    if not frame.target_observed.equals(frame.y_true.notna().rename("target_observed")):
        raise ValueError("Target mask mismatch")
    if not frame.split.isin(["train", "validation", "test"]).all():
        raise ValueError("Unknown split")
    pos = np.arange(len(frame))
    observed = frame.target_observed
    short = pos < LOOKBACK
    weekly = frame.split.ne("train") & (pos < WEEK)
    eligible = observed & ~short & ~weekly
    counts = {}
    for name, group in frame.groupby("split", sort=False):
        i = group.index
        counts[name] = {"hours": len(i), "invalid_target": int((~observed.loc[i]).sum()),
                        "short_window": int((observed & short).loc[i].sum()),
                        "short_week_extra": int((observed & ~short & weekly).loc[i].sum()),
                        "samples": int(eligible.loc[i].sum())}
    result = frame.loc[eligible, ["split", "y_true"]].copy()
    result["target_position"] = pos[eligible]
    result["window_start"] = result.index - pd.Timedelta(hours=LOOKBACK)
    result["forecast_origin"] = result.index - pd.Timedelta(hours=1)
    return result, counts


def calendar(index):
    hour = 2*np.pi*index.hour/24
    weekday = 2*np.pi*index.day_of_week/7
    return pd.DataFrame(dict(zip(CALENDAR, (np.sin(hour), np.cos(hour), np.sin(weekday),
                                            np.cos(weekday), index.month, (index.day_of_week >= 5).astype(int)))),
                        index=index)


def windows(values, positions):
    """[sample, oldest-to-newest history, channel]; never includes the target row."""
    positions = np.asarray(positions, dtype=np.intp)
    if np.any(positions < LOOKBACK) or np.any(positions >= len(values)):
        raise ValueError("Target outside the supported history")
    return np.asarray(values)[positions[:, None] + np.arange(-LOOKBACK, 0)]


def tree_features(filled, observed, manifest):
    positions = manifest.target_position
    x = windows(filled, positions)
    missing = ~windows(observed, positions)
    columns = {}

    def add(suffix, matrix):
        for j, field in enumerate(filled.columns):
            columns[f"{field}_{suffix}"] = matrix[:, j]

    for lag in LAGS:
        add(f"lag{lag}", x[:, -lag])
        add(f"missing_lag{lag}", missing[:, -lag].astype(np.uint8))
    add("missing_count24", missing.sum(axis=1).astype(np.uint8))
    for width in ROLL:
        block = x[:, -width:]
        add(f"mean{width}", block.mean(axis=1))
        add(f"std{width}", block.std(axis=1, ddof=0))
    for width in EXTREMA:
        add(f"min{width}", x[:, -width:].min(axis=1))
        add(f"max{width}", x[:, -width:].max(axis=1))
    for hours in CHANGES:
        add(f"change{hours}", x[:, -1] - x[:, -1-hours])
    return pd.DataFrame(columns, index=manifest.index).join(calendar(manifest.index))


def fit_scalers(fit_values, fit_targets):
    """Both arguments must contain only the fit-eligible history for this fold."""
    if not fit_values.index.equals(fit_targets.index):
        raise ValueError("Different fit intervals for inputs and targets")
    labels = fit_targets.dropna().to_frame("y_true")
    if labels.empty or not np.isfinite(labels).all().all() or not np.isfinite(fit_values).all().all():
        raise ValueError("Invalid scaler fit data")
    return MinMaxScaler().fit(fit_values), MinMaxScaler().fit(labels)
