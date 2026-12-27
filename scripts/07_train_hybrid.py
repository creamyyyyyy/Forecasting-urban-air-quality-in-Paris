"""Fit fold-local Informers and one OOF residual model for a frozen data version."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
from time import perf_counter

from stage2 import ROOT, FoldImputer, digest, joblib, np, pd, publish, save_json, threadpool_limits, yaml
from stage4_runtime import lightgbm, torch
from src.data.features import calendar, fit_scalers, tree_features, windows
from src.evaluation.retention import RunRecorder, scores
from src.models.informer import Informer, InformerConfig
from src.training.hybrid import expanding_blocks, regressor_params, residual_features

base_pipeline = importlib.import_module("06_train_informer")
read = base_pipeline.read_json


def relative(path):
    return path.relative_to(ROOT).as_posix()


def verify(files):
    for path, expected in files.items():
        if digest(ROOT/path) != expected:
            raise ValueError(f"Checksum mismatch: {path}")


def hashes(paths):
    return {relative(path): digest(path) for path in paths}


def recorder(tags, split, fold=None):
    return RunRecorder(ROOT/"outputs/visualization_data", **tags, split=split, fold_id=fold)


def original_scale(model, arrays, ids, ys, seed):
    scaled = base_pipeline.predict(model, arrays, ids, seed).numpy().reshape(-1, 1)
    return ys.inverse_transform(scaled).ravel()


def fit_informer(arrays, train, val, settings, rec):
    torch.manual_seed(settings["model_seed"])
    model = Informer(InformerConfig(**settings["model"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    best, best_epoch, best_weights, history = float("inf"), 0, None, []
    for epoch in range(1, settings["epoch_cap"]+1):
        start = perf_counter()
        total = 0.
        model.train()
        for batch in train[torch.randperm(len(train))].split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            out = model(*(a[batch] for a in arrays[:3]))
            loss = (out-arrays[3][batch]).square().mean()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())*len(batch)
        pred = base_pipeline.predict(model, arrays, val, settings["model_seed"])
        val_loss = float((pred-arrays[3][val]).square().mean())
        if not np.isfinite([total, val_loss]).all():
            raise ValueError("Nonfinite fold training loss")
        if val_loss < best:
            best, best_epoch, best_weights = val_loss, epoch, deepcopy(model.state_dict())
        history.append(dict(epoch=epoch, train_loss=total/len(train), val_loss=val_loss,
                            loss_name="MSE", loss_scale="fold_fit_target_MinMax",
                            learning_rate=optimizer.param_groups[0]["lr"], epoch_time_sec=perf_counter()-start,
                            n_train=len(train), n_val=len(val)))
        rec.epochs(history)
        if epoch-best_epoch >= settings["experiment"]["patience"]:
            break
    model.load_state_dict(best_weights)
    return model, best_epoch, history


def fold_run(folder, tags, fid, intervals, raw, samples, settings, options, resume):
    stamp = folder/"manifest.json"
    if resume and stamp.is_file():
        cached = read(stamp)
        verify(cached["files"])
        return cached
    folder.mkdir(parents=True, exist_ok=True)
    fit, val, block = intervals
    assert fit[-1] < val[0] <= val[-1] < block[0]
    t = perf_counter()
    channels = settings["channels"]
    source = raw.loc[:block[-1], channels]
    imp = FoldImputer(settings["imputation_seed"], options["lags"], options["max_iter"]).fit(source.loc[fit])
    filled = imp.transform(source)
    xs, ys = fit_scalers(filled.loc[fit], raw.loc[fit, "y_true"])
    assert imp.fit_end == fit[-1] and xs.n_samples_seen_ == len(fit)
    assert ys.n_samples_seen_ == raw.loc[fit, "y_true"].notna().sum()
    subset = samples.loc[fit[0]:block[-1]]
    assert subset.split.eq("train").all()
    pos = source.index.get_indexer(subset.index)
    assert (source.index[pos-1] == subset.forecast_origin).all()
    assert (source.index[pos-24] == subset.window_start).all()
    np.testing.assert_array_equal(subset.y_true, source.loc[subset.index, "PM2_5"])
    marks = calendar(source.index).to_numpy(np.float32)
    marks[:, 4] /= settings["calendar_month_divisor"]
    arrays = tuple(torch.from_numpy(a) for a in (
        windows(xs.transform(filled).astype(np.float32), pos), windows(marks, pos), marks[pos],
        ys.transform(subset[["y_true"]]).astype(np.float32)[:, :, None]))
    if not all(torch.isfinite(a).all() for a in arrays):
        raise ValueError("Nonfinite fold input")
    train, internal, oof = [torch.from_numpy(np.flatnonzero(subset.index.isin(hours))) for hours in intervals]
    if min(len(train), len(internal), len(oof)) == 0:
        raise ValueError("Fold has an empty labelled partition")
    preproc = folder/"preprocessors.joblib"
    publish(preproc, lambda p: joblib.dump((imp, xs, ys), p))
    preprocessing_sec = perf_counter()-t
    rec = recorder(tags, "oof", fid)
    started = datetime.now(timezone.utc).isoformat()
    model, best_epoch, history = fit_informer(arrays, train, internal, settings, rec)
    ended = datetime.now(timezone.utc).isoformat()
    weights = folder/"best.pt"
    publish(weights, lambda p: torch.save(dict(model=model.state_dict(), model_config=settings["model"],
                                               epoch=best_epoch, config_id=tags["config_id"]), p))
    tick = perf_counter()
    raw_pred = original_scale(model, arrays, oof, ys, settings["model_seed"])
    infer_sec = perf_counter()-tick
    targets = subset.iloc[oof.numpy()]
    rows = targets[["y_true", "forecast_origin"]].assign(is_observed=True, y_pred_base_raw=raw_pred)
    pred_file = rec.oof(rows, fit[-1], imp.fit_end)
    tree = tree_features(filled, source.notna(), targets.assign(target_position=pos[oof.numpy()]))
    features = residual_features(tree, rows.y_pred_base_raw, channels)
    feature_file = folder/"residual_inputs.parquet"
    publish(feature_file, features.to_parquet)
    stopped = len(history)-best_epoch >= settings["experiment"]["patience"]
    summary = dict(stage="OOF", fold_id=fid, imputation_id=tags["imputation_id"],
                   fit_start=str(fit[0]), fit_end=str(fit[-1]), preprocessor_fit_cutoff=str(imp.fit_end),
                   internal_val_start=str(val[0]), internal_val_end=str(val[-1]),
                   prediction_start=str(block[0]), prediction_end=str(block[-1]), n_train=len(train),
                   n_val=len(internal), n_oof_valid=len(oof), best_epoch=best_epoch, actual_epochs=len(history),
                   early_stop_epoch=len(history) if stopped else None, stop_reason="patience" if stopped else "epoch_cap",
                   training_started_utc=started, training_finished_utc=ended, preprocessing_sec=preprocessing_sec,
                   train_time_sec=sum(h["epoch_time_sec"] for h in history), inference_time_sec=infer_sec,
                   model_file=relative(weights), config_file=relative(folder.parent/"settings.json"),
                   threads=torch.get_num_threads(), device="cpu", parameters=sum(p.numel() for p in model.parameters()),
                   **scores(rows.y_true, rows.y_pred_base_raw.clip(lower=0)))
    cache = dict(summary=summary, features=relative(feature_file), predictions=relative(pred_file),
                 files=hashes([feature_file, pred_file, preproc, weights, rec.root/"epoch_history.parquet"]))
    save_json(stamp, cache)
    print("fold", fid, "valid targets", len(oof), "best epoch", best_epoch, flush=True)
    return cache


def evaluate(split, bundle, model, reg, base_records, rec, settings, out):
    samples, arrays, ys, tree = bundle
    ids = torch.from_numpy(np.flatnonzero(samples.split == split))
    labels = samples.iloc[ids.numpy()]
    tick = perf_counter()
    base = pd.Series(original_scale(model, arrays, ids, ys, settings["model_seed"]), index=labels.index)
    if split in base_records:
        reference = base_records[split]
        pd.testing.assert_index_equal(reference.index, labels.index)
        np.testing.assert_array_equal(reference.y_true, labels.y_true)
        np.testing.assert_array_equal(reference.y_pred_raw, base)
        base = reference.y_pred_raw
    elif split == "validation":
        raise ValueError("Missing stage-five validation predictions")
    else:
        # Single shared inference from the independent checkpoint for the held-out split.
        rec.table("independent_base_predictions", base.rename("y_pred_raw").reset_index(), ["timestamp"])
    features = residual_features(tree.loc[base.index], base, settings["channels"])
    correction = reg.predict(features, validate_features=True)
    elapsed = perf_counter()-tick
    rows = labels[["y_true", "forecast_origin"]].assign(is_observed=True, y_pred_base_raw=base, residual_pred=correction)
    detail = pd.read_parquet(rec.residual_evaluation(rows, "A3")).set_index("timestamp")
    np.testing.assert_array_equal(detail.residual_true, rows.y_true-base)
    np.testing.assert_array_equal(detail.y_pred_hybrid_raw, base+correction)
    np.testing.assert_array_equal(detail.y_pred_hybrid, np.maximum(0, base+correction))
    detail = detail.assign(y_pred_raw=detail.y_pred_hybrid_raw, y_pred_base=base)
    rec.evaluation(detail.drop(columns=list(rec.keys)))
    return dict(split=split, shared_prediction_source="stage5_table" if split in base_records else "stage5_checkpoint",
                inference_and_alignment_sec=elapsed, **scores(rows.y_true, detail.y_pred_hybrid))


def run(args):
    tick = perf_counter()
    mode, version = ("smoke" if args.smoke else "full"), args.imputation_id
    config_file = ROOT/args.config
    core = yaml.safe_load(config_file.read_bytes())
    samples, arrays, ys, info, prior, inputs = base_pipeline.audited_inputs(core, config_file, mode, version)
    exp = core["experiment"]
    torch.set_num_threads(exp["max_threads"])
    torch.set_num_interop_threads(1)
    base_dir = ROOT/"outputs/informer"/mode/version
    matches = list(base_dir.glob("*/manifest.json")) if args.base_run is None else [base_dir/args.base_run/"manifest.json"]
    if len(matches) != 1:
        raise ValueError("Exactly one completed independent Informer required; specify --base-run if ambiguous")
    base_path = matches[0]
    base_dir = base_path.parent
    frozen = read(base_path)
    verify(frozen["files"])
    settings = read(base_dir/"hyperparameters.json")
    if (settings["inputs"] != inputs or settings["experiment"] != exp or settings["mode"] != mode
            or settings["imputation_id"] != version or settings["feature_key"] != info["feature_key"]
            or settings["imputation_seed"] != prior["seeds"][version]):
        raise ValueError("Independent Informer and current data/configuration disagree")
    verify(settings["source_sha256"])
    feature_dir = ROOT/"outputs/features"/("smoke" if args.smoke else "")/version
    tree_file = feature_dir/"tree.parquet"
    mask_file = ROOT/core["data"]["processed_dir"]/"observed_mask.csv"
    verify({relative(tree_file):read(feature_dir/"manifest.json")["outputs"][tree_file.name],
            relative(mask_file):prior["sha256"][mask_file.name]})
    raw = pd.read_csv(mask_file.with_name("hourly_cleaned.csv"), index_col="timestamp", parse_dates=True)
    raw = raw.loc[prior["fit_first"]:prior["fit_last"]]
    assert raw.split.eq("train").all() and len(raw) == prior["fit_rows"]
    mask = pd.read_csv(mask_file, index_col="timestamp", parse_dates=True)
    assert mask.loc[raw.index].equals(raw[settings["channels"]].notna())
    params = regressor_params(exp["model_seed"], exp["max_threads"])
    spec = dict(base_manifest=relative(base_path), base_sha256=digest(base_path), base_config=frozen["config_id"],
                fold_policy="first half warmup; last fifth of each history for early stopping; keep best without refit",
                informer=settings, regressor=params, imputation=core["imputation"], lightgbm=lightgbm.__version__,
                dependency_versions=prior["versions"], source=hashes([Path(__file__), ROOT/"src/training/hybrid.py",
                ROOT/"src/data/features.py", ROOT/"src/data/imputation.py", tree_file, mask_file]))
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    out = ROOT/"outputs/hybrid"/mode/version/key[:16]
    manifest = out/"manifest.json"
    if manifest.exists() and args.resume:
        record = read(manifest)
        if record["config_id"] != key:
            raise ValueError("Hybrid configuration mismatch")
        verify(record["files"])
        print("verified", relative(manifest), flush=True)
        return
    if out.exists() and not args.resume:
        raise FileExistsError("Use --resume to verify and reuse completed folds")
    out.mkdir(parents=True, exist_ok=True)
    save_json(out/"settings.json", spec)
    tags = dict(run_id="stage6_"+key[:16], experiment_id=mode+"_"+version+"_hybrid",
                model_name="Informer-LightGBM", imputation_id=version, imputation_method="Mean" if version=="mean" else "MICE",
                imputation_seed=prior["seeds"][version], seed=exp["model_seed"], config_id=key, mode=mode)
    caches = [fold_run(out/f"fold_{fid}", tags, fid, interval, raw, samples, settings, core["imputation"], args.resume)
              for fid, interval in enumerate(expanding_blocks(raw.index, exp["oof_folds"]), 1)]
    oof = pd.concat([pd.read_parquet(ROOT/c["predictions"]).set_index("timestamp") for c in caches])
    X = pd.concat([pd.read_parquet(ROOT/c["features"]) for c in caches])
    expected = raw.iloc[len(raw)//2:].y_true.dropna()
    pd.testing.assert_index_equal(oof.index, expected.index)
    pd.testing.assert_index_equal(X.index, expected.index)
    np.testing.assert_array_equal(expected, oof.y_true)
    np.testing.assert_array_equal(X.y_pred_base_raw, oof.y_pred_base_raw)
    np.testing.assert_array_equal(oof.residual_true, expected-X.y_pred_base_raw)
    tick_fit = perf_counter()
    reg = lightgbm.LGBMRegressor(**params, verbosity=-1)
    curves = {}
    reg.fit(X, oof.residual_true, eval_set=[(X, oof.residual_true)], eval_names=["oof_training"],
            eval_metric="l1", callbacks=[lightgbm.record_evaluation(curves)])
    fit_sec = perf_counter()-tick_fit
    publish(out/"residual.joblib", lambda p: joblib.dump(reg, p))
    rec = recorder(tags, "train")
    rec.residual_training(oof, X, reg.predict(X, validate_features=True))
    booster = reg.booster_
    rec.table("feature_importance", pd.DataFrame(dict(feature=booster.feature_name(),
              gain=booster.feature_importance("gain"), splits=booster.feature_importance("split"))), ["feature"])
    losses = curves["oof_training"]["l1"]
    rec.table("residual_boosting_history", pd.DataFrame(dict(iteration=np.arange(1,len(losses)+1),
              train_l1=losses, prediction_scope="in_sample")), ["iteration"])
    boundaries = pd.DataFrame([c["summary"] for c in caches])
    publish(out/"fold_boundaries.csv", lambda p: boundaries.to_csv(p, index=False))
    checkpoint = torch.load(base_dir/"best.pt", map_location="cpu", weights_only=True)
    assert checkpoint["config_id"] == frozen["config_id"] and checkpoint["model_config"] == settings["model"]
    model = Informer(InformerConfig(**settings["model"]))
    model.load_state_dict(checkpoint["model"])
    records = {}
    for path in frozen["files"]:
        if Path(path).name == "evaluation_predictions.parquet":
            for split, group in pd.read_parquet(ROOT/path).groupby("split"):
                records[split] = group.set_index("timestamp")
    tree = pd.read_parquet(tree_file)
    pd.testing.assert_index_equal(tree.index, samples.index)
    files = list(rec.root.glob("*.parquet"))
    metrics = []
    for split in (["validation"] if args.smoke else ["validation", "test"]):
        eval_rec = recorder(tags, split)
        metrics.append(evaluate(split, (samples, arrays, ys, tree), model, reg, records, eval_rec, settings, out))
        files.extend(eval_rec.root.glob("*.parquet"))
    summary = dict(mode=mode, oof_samples=len(X), feature_count=X.shape[1], residual_fit_sec=fit_sec,
                   elapsed_sec=perf_counter()-tick, evaluation=metrics, oof_base=scores(expected, oof.y_pred_base_raw.clip(lower=0)))
    save_json(out/"summary.json", summary)
    files.extend([out/"settings.json", out/"fold_boundaries.csv", out/"residual.joblib", out/"summary.json"])
    files.extend(out.glob("fold_*/manifest.json"))
    signed = hashes(files)
    for c in caches:
        signed.update(c["files"])
    save_json(manifest, dict(config_id=key, files=signed))
    print(relative(manifest), summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/core.yaml")
    parser.add_argument("--imputation-id", required=True)
    parser.add_argument("--base-run")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    with threadpool_limits(limits=4):
        run(parser.parse_args())
