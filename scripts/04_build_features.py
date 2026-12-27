"""Build final-training feature bundles from verified main-experiment imputations."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

from stage2 import ROOT, digest, execute, joblib, np, pd, publish, save_json
from src.data import features as f


def save_arrays(path, **arrays):
    def write(temp):
        with temp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
    publish(path, write)


def build(run):
    start = perf_counter()
    exp = run.config["experiment"]
    if (exp["lookback_hours"], exp["horizon_hours"]) != (f.LOOKBACK, 1):
        raise ValueError("Stage three requires a 24-hour history and one-hour horizon")
    if not (run.out / "run_config.json").exists() or json.loads((run.out / "run_config.json").read_bytes()) != run.meta:
        raise ValueError("Stage-two configuration mismatch; use matching imputation outputs")
    out = ROOT / "outputs/features"
    if run.meta["mode"] == "smoke":
        out /= "smoke"
    out.mkdir(exist_ok=True, parents=True)
    src = ROOT / run.config["data"]["processed_dir"] / "hourly_cleaned.csv"
    frame = pd.read_csv(src, index_col="timestamp", parse_dates=True).loc[run.data.index]
    observed = pd.read_parquet(run.out / "observed_mask.parquet")
    if not observed.equals(run.data.notna()):
        raise ValueError("Unverified observation mask")
    manifest, counts = f.samples(frame)
    positions = manifest.target_position.to_numpy()
    publish(out / "samples.parquet", manifest.to_parquet)
    marks = f.calendar(frame.index).to_numpy(np.float32)
    save_arrays(out / "sequence_context.npz", history_calendar=f.windows(marks, positions),
                target_calendar=marks[positions], history_missing=~f.windows(observed, positions))
    source_hashes = {p.name: digest(p) for p in [Path(__file__), Path(f.__file__), out/"samples.parquet",
                                                  run.out/"observed_mask.parquet"]}
    key = hashlib.sha256(json.dumps([run.key, source_hashes], sort_keys=True).encode()).hexdigest()
    summary = {"feature_key": key, "stage2_key": run.key, "inputs": source_hashes, "scope": run.meta["fold"],
               "mode": run.meta["mode"], "counts": counts, "lookback": f.LOOKBACK, "horizon": 1,
               "seasonal_lag": f.WEEK, "calendar": f.CALENDAR, "measurement_channels": list(observed),
               "target_channel": list(observed).index("PM2_5"), "window_order": "oldest to newest",
               "fit_first": run.meta["fit_first"], "fit_last": run.meta["fit_last"], "versions": {}}
    for name, seed in run.versions.items():
        timer = perf_counter()
        model_path, imputed = run.files(name)
        if not run.valid(run.cache / (name + ".json"), [model_path, imputed]):
            raise ValueError(f"Stage-two checkpoint mismatch for {name}")
        dest = out / name
        dest.mkdir(exist_ok=True)
        stamp = dest / "manifest.json"
        paths = [dest / s for s in ("tree.parquet", "sequence.npz", "input_scaler.joblib", "target_scaler.joblib")]
        provenance = {"key": key, "imputed_sha256": digest(imputed), "seed": seed}
        if run.resume and stamp.exists():
            old = json.loads(stamp.read_bytes())
            if old["provenance"] == provenance and all(p.exists() and digest(p) == old["outputs"][p.name] for p in paths):
                summary["versions"][name] = old
                print(name, "verified cache", flush=True)
                continue
        values = pd.read_parquet(imputed)
        if not values.index.equals(frame.index) or not values.columns.equals(observed.columns):
            raise ValueError("Misaligned imputed table")
        train = run.train.index
        x_scaler, y_scaler = f.fit_scalers(values.loc[train], frame.y_true.loc[train])
        x = f.windows(x_scaler.transform(values).astype(np.float32), positions)
        y = y_scaler.transform(manifest[["y_true"]]).astype(np.float32)
        tree = f.tree_features(values, observed, manifest)
        if not all(np.isfinite(a).all() for a in (x, y, tree.to_numpy())):
            raise ValueError("Nonfinite features or targets")
        publish(paths[0], tree.to_parquet)
        save_arrays(paths[1], x=x, y_scaled=y)
        for path, scaler in zip(paths[2:], (x_scaler, y_scaler)):
            publish(path, lambda p: joblib.dump(scaler, p))
        entry = {"provenance": provenance, "outputs": {p.name: digest(p) for p in paths},
                 "tree_columns": list(tree), "x_shape": x.shape, "y_shape": y.shape,
                 "input_fit_hours": len(train), "target_fit_observations": int(y_scaler.n_samples_seen_),
                 "elapsed_seconds": round(perf_counter()-timer, 3)}
        save_json(stamp, entry)
        summary["versions"][name] = entry
        print(name, tree.shape, x.shape, entry["elapsed_seconds"], "s", flush=True)
    # The per-version manifest carries the ordered feature names and file hashes.
    summary["versions"] = {name: f"{name}/manifest.json" for name in summary["versions"]}
    summary["elapsed_seconds"] = round(perf_counter()-start, 3)
    save_json(out/"summary.json", summary)
    print(counts, summary["elapsed_seconds"], "s")


if __name__ == "__main__":
    execute(build)
