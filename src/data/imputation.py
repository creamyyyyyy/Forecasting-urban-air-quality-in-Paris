"""Fold-local fitting and causal, timestamp-stable multiple imputation."""
import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge


class MeasurementMICE(IterativeImputer):
    """Lag and calendar columns are complete predictors, never response variables."""

    def _get_ordered_idx(self, mask_missing_values):
        order = super()._get_ordered_idx(mask_missing_values)
        return order[order < self.measurement_count]


class FoldImputer:
    def __init__(self, seed, lags, max_iter):
        self.seed = seed  # None selects P0
        self.lags = tuple(lags)
        self.max_iter = max_iter

    def design(self, frame):
        current = frame[self.active]
        history = current.fillna(self.means)
        parts = [current.to_numpy()]
        for lag in self.lags:
            parts.append(history.shift(lag).fillna(self.means).to_numpy())
        for angle in (2*np.pi*frame.index.hour/24, 2*np.pi*frame.index.day_of_week/7):
            parts.append(np.column_stack([np.sin(angle), np.cos(angle)]))
        return np.column_stack(parts)

    def fit(self, history):
        """Pass only fit-eligible hours, excluding internal early-stop and OOF blocks."""
        self.check_grid(history)
        self.fit_start, self.fit_end = history.index[[0, -1]]
        self.columns = list(history.columns)
        self.means = history.mean()
        counts = history.nunique()
        self.empty = counts.index[counts == 0].tolist()
        self.constant = counts.index[counts == 1].tolist()
        self.active = counts.index[counts > 1].tolist()
        self.model = None
        if self.seed is not None and self.active:
            self.model = MeasurementMICE(estimator=BayesianRidge(), max_iter=self.max_iter,
                                         sample_posterior=True, initial_strategy="mean",
                                         random_state=self.seed)
            self.model.measurement_count = len(self.active)
            self.model.fit(self.design(history))
        return self

    @staticmethod
    def check_grid(frame):
        if frame.empty or not (frame.index.to_series().diff().iloc[1:] == pd.Timedelta(hours=1)).all():
            raise ValueError("Expected a nonempty ordered hourly frame")

    def transform(self, frame):
        """Supply a continuous timeline with preceding raw context for the lag columns."""
        self.check_grid(frame)
        if list(frame.columns) != self.columns:
            raise ValueError("Measurement schema changed since fit")
        result = frame.fillna(self.means)
        if self.model is None:
            return result
        design = self.design(frame)
        missing = np.isnan(design[:, :len(self.active)])
        filled = self.model.initial_imputer_.transform(design)
        # Replay the fitted BayesianRidge sequence. Uniform draws use one slot per
        # absolute hour per update, so future masking cannot advance an earlier draw.
        first_hour = frame.index[0].value // 3_600_000_000_000
        for step, (col, neighbors, estimator) in enumerate(self.model.imputation_sequence_):
            rows = missing[:, col]
            if not rows.any():
                continue
            mean, std = estimator.predict(filled[rows][:, neighbors], return_std=True)
            stream = np.random.PCG64([self.seed, step, 1])
            stream.advance(int(first_hour))
            u = np.random.Generator(stream).random(len(frame))[rows]
            filled[rows, col] = mean + std * ndtri(np.maximum(u, np.finfo(float).tiny))
        for col, name in enumerate(self.active):
            values = filled[:, col]
            if name != "temperature":
                values = np.maximum(values, 0)
            if name == "wind_direction":
                values = np.minimum(values, 360)
            result.loc[missing[:, col], name] = values[missing[:, col]]
        return result
