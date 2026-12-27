"""Stage-two CLI context, versioned checkpoints and verification."""
import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
local_arrow = ROOT / ".stage2-deps" / f"cp{sys.version_info.major}{sys.version_info.minor}"
if local_arrow.exists():
    sys.path.insert(0, str(local_arrow))

import joblib
import numpy as np
import pandas as pd
import pyarrow
import yaml
from threadpoolctl import threadpool_limits
from src.data.imputation import FoldImputer


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(path, writer):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        writer(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, value):
    publish(path, lambda p: p.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"))


class Run:
    def __init__(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", default="configs/core.yaml")
        parser.add_argument("--smoke", action="store_true")
        parser.add_argument("--resume", action="store_true")
        args = parser.parse_args()
        self.resume = args.resume
        config_path = ROOT / args.config
        self.config = yaml.safe_load(config_path.read_bytes())
        self.options = self.config["imputation"]
        processed = ROOT / self.config["data"]["processed_dir"]
        audit = ROOT / self.config["data"]["audit_dir"]
        source = processed / "hourly_cleaned.csv"
        mask_file = processed / "observed_mask.csv"
        splits = audit / "split_indices.json"
        frame = pd.read_csv(source, index_col="timestamp", parse_dates=True)
        mask = pd.read_csv(mask_file, index_col="timestamp", parse_dates=True)
        self.data = frame[mask.columns]
        if not mask.equals(self.data.notna()) or not frame.y_true.equals(frame.PM2_5):
            raise ValueError("Stage-one mask or target mismatch")
        bounds = json.loads(splits.read_bytes())["splits"]
        train_end = bounds["train"]["stop_index_exclusive"]
        val_end = bounds["validation"]["stop_index_exclusive"]
        seeds = self.config["experiment"]["imputation_seeds"]
        self.out = ROOT / "outputs/imputation"
        if args.smoke:
            self.out /= "smoke"
            self.data = self.data.iloc[max(0, train_end-480):min(val_end, train_end+240)]
            val_end = len(self.data)
            train_end = min(480, train_end)
            seeds = seeds[:1]
        self.train = self.data.iloc[:train_end]
        self.validation = self.data.iloc[train_end:val_end]
        self.versions = {"mean": None, **{f"mice_{i:02}": seed for i, seed in enumerate(seeds, 1)}}
        self.out.mkdir(exist_ok=True, parents=True)
        self.meta = {
            "mode": "smoke" if args.smoke else "full", "config": self.config,
            "sha256": {p.name: digest(p) for p in (source, mask_file, splits, config_path,
                          Path(__file__), ROOT/"src/data/imputation.py", ROOT/"scripts/03_evaluate_imputation.py")},
            "fold": "final_train", "fit_first": str(self.train.index[0]),
            "fit_last": str(self.train.index[-1]), "fit_rows": train_end,
            "validation_first": str(self.validation.index[0]), "validation_last": str(self.validation.index[-1]),
            "versions": {n: version(n) for n in ("pandas", "numpy", "scipy", "scikit-learn", "joblib", "pyarrow")},
            "seeds": self.versions, "columns": list(self.data.columns),
        }
        self.key = hashlib.sha256(json.dumps(self.meta, sort_keys=True).encode()).hexdigest()
        self.cache = self.out / "checkpoints" / self.key
        self.cache.mkdir(parents=True, exist_ok=True)

    def files(self, name):
        suffix = "mean_imputed" if name == "mean" else name.replace("mice_", "mice_imputed_")
        return self.cache / (name + ".joblib"), self.out / (suffix + ".parquet")

    def valid(self, stamp, files):
        if not stamp.exists() or not all(p.is_file() for p in files):
            return False
        record = json.loads(stamp.read_bytes())
        return record["key"] == self.key and all(record["files"].get(p.name) == digest(p) for p in files)

    def commit(self, stamp, files, **info):
        save_json(stamp, {"key": self.key, "files": {p.name: digest(p) for p in files}, **info})

    def preprocess(self):
        save_json(self.out / "run_config.json", self.meta)
        publish(self.out / "observed_mask.parquet", self.data.notna().to_parquet)
        for name, seed in self.versions.items():
            start = perf_counter()
            model_file, data_file = self.files(name)
            stamp = self.cache / (name + ".json")
            if self.resume and self.valid(stamp, [model_file, data_file]):
                print(name, "verified cache")
                continue
            model = FoldImputer(seed, self.options["lags"], self.options["max_iter"]).fit(self.train)
            result = model.transform(self.data)
            observed = self.data.notna()
            if not result.where(observed).equals(self.data):
                raise ValueError("Observed values changed")
            if not np.isfinite(result.drop(columns=model.empty).to_numpy()).all():
                raise ValueError("Unexpected non-finite imputation")
            publish(model_file, lambda p: joblib.dump(model, p, compress=1))
            publish(data_file, result.to_parquet)
            if not pd.read_parquet(data_file).equals(result):
                raise ValueError("Parquet round-trip failed")
            self.commit(stamp, [model_file, data_file], fit_first=str(model.fit_start),
                        fit_last=str(model.fit_end), empty=model.empty, constant=model.constant,
                        elapsed_seconds=perf_counter()-start)
            print(name, round(perf_counter()-start, 2), "s", flush=True)


def execute(action):
    run = Run()
    with threadpool_limits(limits=run.config["experiment"]["max_threads"]):
        action(run)
