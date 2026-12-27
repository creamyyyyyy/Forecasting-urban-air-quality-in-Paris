"""Validate the seven baseline pipelines on common observed validation targets."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

from stage2 import ROOT, FoldImputer, digest, execute, joblib, np, pd, publish, save_json
from src.data import features

from stage4_runtime import lightgbm, torch
from src.models import baselines as models


def save_csv(path, frame):
    publish(path, lambda p: frame.to_csv(p, index=False))


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def valid_files(stamp, key):
    if not stamp.exists():
        return False
    record = json.loads(stamp.read_bytes())
    return record["key"] == key and all((stamp.parent / name).is_file() and
                                        digest(stamp.parent / name) == sha for name, sha in record["files"].items())


def commit(stamp, key, paths, **fields):
    save_json(stamp, {"key": key, "files": {p.name: digest(p) for p in paths}, **fields})


def dump(path, obj):
    publish(path, lambda p: joblib.dump(obj, p, compress=1))


def block_bounds(run):
    blocks = np.array_split(np.arange(len(run.train)//2, len(run.train)), run.config["experiment"]["oof_folds"])
    return [(int(b[0]), int(b[-1])+1) for b in blocks]


def folds(run, manifest, version, dest, key):
    policy = run.config["experiment"]
    blocks = block_bounds(run)
    parts = []
    for number, (start, stop) in enumerate(blocks, 1):
        folder = dest / f"fold_{number}"
        folder.mkdir(exist_ok=True)
        stamp = folder / "manifest.json"
        oof = folder / "oof.csv"
        fold_key = signature([key, number, start, stop])
        if not (run.resume and valid_files(stamp, fold_key)):
            history = run.train.iloc[:start]
            imputer = FoldImputer(run.versions[version], run.options["lags"], run.options["max_iter"]).fit(history)
            raw = run.train.iloc[:stop]
            current = manifest.loc[manifest.target_position < stop]
            training = current.target_position < start
            filled = imputer.transform(raw).drop(columns=imputer.empty)
            tree = features.tree_features(filled, raw[filled.columns].notna(), current)
            pred = current.loc[~training, ["y_true"]].copy()
            pred["fold"] = number
            pred["fit_last"] = history.index[-1]
            files = [folder / "imputer.joblib"]
            dump(files[0], imputer)
            for name in ("RF", "GBM"):
                model = models.tree_model(name, policy["model_seed"], policy["max_threads"])
                model.fit(tree.loc[training], current.y_true.loc[training])
                pred[name] = model.predict(tree.loc[~training])
                files.append(folder / (name+".joblib"))
                dump(files[-1], model)
            save_csv(oof, pred.reset_index())
            commit(stamp, fold_key, files+[oof], fit_hours=start, fit_samples=int(training.sum()),
                   fit_first=str(history.index[0]), fit_last=str(history.index[-1]),
                   block_first=str(raw.index[start]), block_last=str(raw.index[-1]), predictions=len(pred))
        parts.append(pd.read_csv(oof, parse_dates=["timestamp", "fit_last"]).set_index("timestamp"))
    combined = pd.concat(parts)
    expected = manifest.loc[(manifest.split == "train") & (manifest.target_position >= blocks[0][0])]
    if not combined.index.equals(expected.index) or not (combined.fit_last < combined.index).all():
        raise ValueError("OOF targets or temporal boundaries mismatch")
    np.testing.assert_allclose(combined.y_true, expected.y_true)
    return combined


def train_version(run, name, bundle, dest, samples, context, key):
    policy = run.config["experiment"]
    seed, threads = policy["model_seed"], policy["max_threads"]
    train = (samples.split == "train").to_numpy()
    val = (samples.split == "validation").to_numpy()
    eval_rows = samples.loc[val]
    tree = pd.read_parquet(bundle / "tree.parquet")
    if not tree.index.equals(samples.index):
        raise ValueError("Misaligned tree features")
    features_val = tree.loc[val]
    truth = eval_rows.y_true.to_numpy()
    predictions, metrics, outputs = [], [], []
    base_predictions = pd.DataFrame(index=eval_rows.index)
    method = "Mean" if name == "mean" else "MICE"

    def record(model, raw, train_time, inference_time, lookback=24):
        raw = np.asarray(raw).reshape(-1)
        if len(raw) != len(truth) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid predictions from {model}")
        predicted = np.maximum(raw, 0)
        error = truth-predicted
        model_id = f"{run.meta['mode']}_{name}_{model.replace(' ', '_')}"
        tags = dict(model_name=model, imputation_method=method, imputation_id=name, seed=seed, split="validation")
        pred = pd.DataFrame(dict(timestamp=eval_rows.index, forecast_origin=eval_rows.forecast_origin,
                                 y_true=truth, y_pred_raw=raw, y_pred=predicted, y_pred_base=np.nan,
                                 residual_true=np.nan, residual_pred=np.nan, error=error, abs_error=abs(error),
                                 is_observed=True, experiment_id=model_id, **tags))
        predictions.append(pred)
        sst = np.sum((truth-truth.mean())**2)
        metrics.append(dict(experiment_id=model_id, **tags, lookback=lookback, horizon=1,
                            n_samples=len(truth), mae=np.mean(abs(error)), rmse=np.sqrt(np.mean(error**2)),
                            r2=1-np.sum(error**2)/sst if sst else np.nan, train_time_sec=train_time,
                            inference_time_sec=inference_time, config_id=key))

    values = pd.read_parquet(run.files(name)[1], columns=["PM2_5"]).PM2_5
    for model, lag in (("Persistence", 1), ("Seasonal Persistence", 168)):
        start = perf_counter()
        raw = values.loc[eval_rows.index-pd.Timedelta(hours=lag)].to_numpy()
        record(model, raw, 0., perf_counter()-start, max(features.LOOKBACK, lag))
    start = perf_counter()
    oof = folds(run, samples, name, dest, key)
    oof_time = perf_counter()-start
    base_fit_time = base_predict_time = 0.
    for label in ("RF", "GBM", "LightGBM"):
        model = models.tree_model(label, seed, threads)
        start = perf_counter()
        model.fit(tree.loc[train], samples.y_true.loc[train])
        elapsed = perf_counter()-start
        t = perf_counter()
        raw = model.predict(features_val)
        infer_time = perf_counter()-t
        record(label, raw, elapsed, infer_time)
        if label in ("RF", "GBM"):
            base_predictions[label] = raw
            base_fit_time += elapsed
            base_predict_time += infer_time
        outputs.append(dest / (label+".joblib"))
        dump(outputs[-1], model)

    start = perf_counter()
    meta = models.tree_model("Stacking", seed, threads).fit(oof[["RF", "GBM"]], oof.y_true)
    elapsed = perf_counter()-start + oof_time + base_fit_time
    t = perf_counter()
    raw = meta.predict(base_predictions)
    record("Stacking", raw, elapsed, perf_counter()-t + base_predict_time)
    outputs.extend([dest / "stack_meta.joblib", dest / "stack_oof.csv"])
    dump(outputs[-2], meta)
    save_csv(outputs[-1], oof.reset_index())

    with np.load(bundle / "sequence.npz") as seq:
        x = models.sequence_input(seq["x"], context["history_calendar"], context["history_missing"])
        y = seq["y_scaled"]
    scaler = joblib.load(bundle / "target_scaler.joblib")
    start = perf_counter()
    lstm, best_epoch, log = models.train_lstm(x, y, train, val, policy)
    elapsed = perf_counter()-start
    t = perf_counter()
    raw = scaler.inverse_transform(models.predict_lstm(lstm, x[val]))
    record("LSTM", raw, elapsed, perf_counter()-t)
    outputs.extend([dest / "lstm.pt", dest / "lstm_epochs.csv"])
    publish(outputs[-2], lambda p: torch.save({"state_dict": lstm.state_dict(), "channels": x.shape[2],
                                               "best_epoch": best_epoch}, p))
    save_csv(outputs[-1], pd.DataFrame(log))
    outputs.extend([dest / "predictions.csv", dest / "metrics.csv"])
    save_csv(outputs[-2], pd.concat(predictions, ignore_index=True))
    save_csv(outputs[-1], pd.DataFrame(metrics))
    commit(dest / "manifest.json", key, outputs, best_epoch=best_epoch, epochs=len(log),
           fit_samples=int(train.sum()), val_samples=int(val.sum()), oof_samples=len(oof))


def run_baselines(run):
    timer = perf_counter()
    policy = run.config["experiment"]
    torch.set_num_threads(policy["max_threads"])
    torch.set_num_interop_threads(1)
    features_dir = ROOT / "outputs/features"
    out = ROOT / "outputs/baselines" / run.meta["mode"]
    if run.meta["mode"] == "smoke":
        features_dir /= "smoke"
    out.mkdir(exist_ok=True, parents=True)
    info = json.loads((features_dir / "summary.json").read_bytes())
    sample_path = features_dir / "samples.parquet"
    if info["stage2_key"] != run.key or digest(sample_path) != info["inputs"]["samples.parquet"]:
        raise ValueError("Rebuild matching stage-three inputs first")
    samples = pd.read_parquet(sample_path)
    if not samples.y_true.equals(run.data.PM2_5.loc[samples.index].rename("y_true")):
        raise ValueError("Label mismatch")
    runtime = {"torch": str(torch.__version__), "lightgbm": lightgbm.__version__, "device": "cpu",
               "threads": policy["max_threads"], "model_seed": policy["model_seed"],
               "lstm": {"hidden_size": 64, "layers": 1, "output_dropout": .2, "loss": "MSE",
                        "optimizer": "Adam", "lr": .001, "batch_size": 32,
                        "max_epochs": policy["max_epochs"], "patience": policy["patience"],
                        "workers": policy["dataloader_workers"], "selection": "minimum validation MSE"},
               "trees": {n: models.tree_model(n, policy["model_seed"], policy["max_threads"]).get_params()
                         for n in ("RF", "GBM", "LightGBM", "Stacking")}}
    context_path = features_dir / "sequence_context.npz"
    signature_parts = [info["feature_key"], runtime, digest(context_path),
                       digest(Path(__file__)), digest(Path(models.__file__)), digest(Path(features.__file__))]
    combined = []
    rebuilt = []
    with np.load(context_path) as context:
        for name in run.versions:
            dest = out / name
            dest.mkdir(exist_ok=True)
            bundle = features_dir / name
            bundle_meta = json.loads((bundle / "manifest.json").read_bytes())
            if (bundle_meta["provenance"]["key"] != info["feature_key"] or
                digest(run.files(name)[1]) != bundle_meta["provenance"]["imputed_sha256"] or
                any(digest(bundle / p) != sha for p, sha in bundle_meta["outputs"].items())):
                raise ValueError(f"Unverified input for {name}")
            key = signature(signature_parts+[name, bundle_meta["provenance"], bundle_meta["outputs"]])
            if run.resume and valid_files(dest / "manifest.json", key) and all(
                valid_files(dest / f"fold_{i}" / "manifest.json", signature([key, i, left, right]))
                for i, (left, right) in enumerate(block_bounds(run), 1)
            ):
                print(name, "verified cache", flush=True)
            else:
                train_version(run, name, bundle, dest, samples, context, key)
                rebuilt.append(name)
                print(name, "completed", flush=True)
            combined.append(pd.read_csv(dest / "metrics.csv"))
    save_csv(out / "model_metrics.csv", pd.concat(combined, ignore_index=True))
    if rebuilt or not (out / "run_config.json").exists():
        save_json(out / "run_config.json", {"runtime": runtime, "feature_key": info["feature_key"],
                  "config": run.config, "mode": run.meta["mode"], "elapsed_seconds": perf_counter()-timer,
                  "torch_site": str(Path(torch.__file__).parent), "versions": run.versions, "rebuilt": rebuilt})
    print("elapsed_seconds", round(perf_counter()-timer, 3))


if __name__ == "__main__":
    execute(run_baselines)
