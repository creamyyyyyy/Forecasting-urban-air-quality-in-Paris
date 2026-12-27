"""Observation-only recorders for future training loops; no estimator fitting or tuning."""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd


def scores(truth, prediction):
    y, p = np.asarray(truth, dtype=float), np.asarray(prediction, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Unaligned or nonfinite evaluation arrays")
    if not len(y):
        return dict(n=0, mae=np.nan, rmse=np.nan, r2=np.nan, mean_error=np.nan)
    e = y-p
    sst = ((y-y.mean())**2).sum()
    return dict(n=len(y), mae=abs(e).mean(), rmse=np.sqrt(np.mean(e**2)),
                r2=1-(e**2).sum()/sst if sst else np.nan, mean_error=e.mean())


def forecast_frame(frame):
    f = frame.copy()
    if not f.index.is_unique or not isinstance(f.index, pd.DatetimeIndex) or f.index.hasnans:
        raise ValueError("Unique, non-null target timestamps required within a run partition")
    if not f.is_observed.eq(True).all() or not np.isfinite(f.y_true).all():
        raise ValueError("Evaluation labels must be observed")
    f.index.name = "timestamp"
    origin = f.index-pd.Timedelta(hours=1)
    if "forecast_origin" in f and not (pd.to_datetime(f.forecast_origin) == origin).all():
        raise ValueError("Forecast origin mismatch")
    f["forecast_origin"] = origin
    return f


def residual_frame(frame):
    f = forecast_frame(frame)
    for c in ["y_pred_base_raw", "residual_pred"]:
        if not np.isfinite(f[c]).all():
            raise ValueError(c)
    base = f.y_pred_base_raw
    computed = dict(residual_true=f.y_true-base, y_pred_hybrid_raw=base+f.residual_pred)
    computed["y_pred_hybrid"] = computed["y_pred_hybrid_raw"].clip(lower=0)
    for col, values in computed.items():
        if col in f:
            np.testing.assert_allclose(f[col], values)
        f[col] = values
    f["base_error"] = f.y_true-base.clip(lower=0)
    f["hybrid_error"] = f.y_true-f.y_pred_hybrid
    f["base_abs_error"] = abs(f.base_error)
    f["hybrid_abs_error"] = abs(f.hybrid_error)
    f["abs_error_reduction"] = f.base_abs_error-f.hybrid_abs_error
    return f


class RunRecorder:
    """One writer per experiment/split/fold. Same partition and key replace on retry."""
    def __init__(self, output_root, **keys):
        required = {"run_id","experiment_id","model_name","imputation_method","imputation_id",
                    "seed","imputation_seed","split","fold_id","config_id","mode"}
        if required - keys.keys():
            raise ValueError(f"Missing identity fields: {required - keys.keys()}")
        self.keys = keys
        partition = hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()
        self.root = Path(output_root) / "runs" / partition

    def table(self, name, frame, primary_key):
        if not name.replace("_","").isalnum() or frame.empty or frame.duplicated(primary_key).any():
            raise ValueError("Invalid table name or duplicate/empty records")
        for field, value in self.keys.items():
            if field in frame and not (frame[field].isna() if value is None else frame[field].eq(value)).all():
                raise ValueError(f"Partition mismatch: {field}")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / (name+".parquet")
        temp = path.with_suffix("."+uuid4().hex+".tmp")
        try:
            frame.assign(**self.keys).to_parquet(temp, index=False)
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)
        return path

    def epochs(self, history):
        """Pass cumulative logged epochs at checkpoint/stop, no extra forward pass."""
        f = pd.DataFrame(history).sort_values("epoch").copy()
        required = {"train_loss","val_loss","learning_rate","epoch_time_sec","loss_name","loss_scale","n_train","n_val"}
        if required-set(f) or self.keys["split"] == "test":
            raise ValueError("Invalid epoch history or test monitoring")
        best, best_epoch = np.inf, None
        for i, row in f.iterrows():
            improved = pd.notna(row.val_loss) and row.val_loss < best
            if improved:
                best, best_epoch = row.val_loss, row.epoch
            f.loc[i,"is_best"] = improved
            f.loc[i,"best_epoch_so_far"] = best_epoch
            f.loc[i,"early_stop_counter"] = row.epoch-best_epoch if best_epoch is not None else None
        return self.table("epoch_history", f, ["epoch"])

    def oof(self, frame, fit_end, preprocessor_fit_cutoff):
        f = forecast_frame(frame)
        if self.keys["fold_id"] is None or self.keys["split"] not in ("train","oof") or max(
                pd.Timestamp(fit_end),pd.Timestamp(preprocessor_fit_cutoff)) >= f.index.min():
            raise ValueError("OOF cutoff overlaps predictions")
        if not np.isfinite(f.y_pred_base_raw).all():
            raise ValueError("Nonfinite OOF predictions")
        f["residual_true"] = f.y_true-f.y_pred_base_raw
        return self.table("oof_predictions", f.assign(fit_end=fit_end,preprocessor_fit_cutoff=preprocessor_fit_cutoff).reset_index(), ["timestamp"])

    def residual_training(self, oof, features, train_predictions=None):
        if self.keys["split"] not in ("train","oof") or not features.index.equals(oof.index):
            raise ValueError("Expected aligned training OOF targets")
        f = forecast_frame(oof)
        if (pd.to_datetime(f.fit_end) >= f.index).any():
            raise ValueError("Overlapping training histories")
        table = features.copy()
        table["residual_true"] = f.y_true-f.y_pred_base_raw
        table["residual_pred_train"] = train_predictions
        table["forecast_origin"] = f.forecast_origin
        table["prediction_scope"] = "in_sample"
        if "fold_id" in f and self.keys["fold_id"] is None:
            table["source_fold_id"] = f.fold_id
        return self.table("residual_training_features", table.rename_axis("timestamp").reset_index(), ["timestamp"])

    def evaluation(self, frame):
        f = forecast_frame(frame)
        clipped = f.y_pred_raw.clip(lower=0)
        if "y_pred" in f:
            np.testing.assert_allclose(f.y_pred, clipped)
        f["y_pred"] = clipped
        f["error"] = f.y_true-f.y_pred
        f["abs_error"], f["squared_error"] = abs(f.error), f.error**2
        self.table("model_metrics", pd.DataFrame([scores(f.y_true, f.y_pred)]).assign(unit="µg/m³"), ["unit"])
        return self.table("evaluation_predictions", f.reset_index(), ["timestamp"])

    def residual_evaluation(self, frame, variant):
        if variant not in ("A2","A3") or self.keys["split"] not in ("validation","test"):
            raise ValueError("Expected A2/A3 validation or test")
        f = residual_frame(frame).assign(model_variant=variant)
        stats = dict(model_variant=variant, std_error=f.hybrid_error.std(),
                     improved_count=int((f.abs_error_reduction>0).sum()),
                     worsened_count=int((f.abs_error_reduction<0).sum()),
                     unchanged_count=int((f.abs_error_reduction==0).sum()))
        stats.update(scores(f.y_true, f.y_pred_hybrid))
        stats.update({"residual_"+k:v for k,v in scores(f.residual_true,f.residual_pred).items()})
        self.table("residual_summary", pd.DataFrame([stats]), ["model_variant"])
        return self.table("residual_evaluation", f.reset_index(), ["timestamp"])
