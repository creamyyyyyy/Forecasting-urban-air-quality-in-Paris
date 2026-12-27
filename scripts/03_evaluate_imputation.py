"""E1: validation-only masking and per-variable scoring."""
from time import perf_counter

from stage2 import execute, joblib, np, pd, publish


def masks(valid, options):
    rng = np.random.default_rng(options["mask_seed"])
    eligible = valid.notna()
    for fraction in options["random_fractions"]:
        mask = eligible.copy() & False
        for j in range(len(valid.columns)):
            rows = np.flatnonzero(eligible.iloc[:, j])
            mask.iloc[rng.choice(rows, round(len(rows)*fraction), replace=False), j] = True
        yield f"random_{fraction:.0%}".replace("%", "pct"), mask
    hours = options["block_hours"]
    available = eligible.all(axis=1).to_numpy().copy()
    mask = eligible.copy() & False
    # Use disjoint, non-touching, fully observed intervals shared across variables.
    for _ in range(options["block_count"]):
        counts = np.convolve(available.astype(int), np.ones(hours, dtype=int), mode="valid")
        starts = np.flatnonzero(counts == hours)
        if not len(starts):
            raise ValueError("Insufficient fully observed validation blocks")
        left = rng.choice(starts)
        mask.iloc[left:left+hours] = True
        available[max(0, left-1):left+hours+1] = False
    yield "block_12h", mask


def evaluate(run):
    start = perf_counter()
    files = [run.out / name for name in ("imputation_predictions.csv", "imputation_metrics.csv")]
    scenarios = list(masks(run.validation, run.options))
    mask_files = [run.out / ("mask_" + name + ".parquet") for name, _ in scenarios]
    stamp = run.cache / "e1.json"
    for name in run.versions:
        if not run.valid(run.cache / (name + ".json"), run.files(name)):
            raise ValueError("Run 02_preprocess_data.py for this configuration first")
    if run.resume and run.valid(stamp, files + mask_files):
        print("E1 verified cache")
        return
    predictions = []
    context = run.data.loc[:run.validation.index[-1]].iloc[-len(run.validation)-max(run.options["lags"]):]
    for (scenario, mask), mask_file in zip(scenarios, mask_files):
        publish(mask_file, mask.to_parquet)
        visible = context.copy()
        visible.loc[mask.index] = run.validation.mask(mask)
        rows, cols = np.where(mask)
        truth = run.validation.to_numpy()[rows, cols]
        draws = []

        def record(method, imputation_id, estimates):
            predictions.append(pd.DataFrame({
                "scenario": scenario, "timestamp": mask.index[rows], "variable": mask.columns[cols],
                "method": method, "imputation_id": imputation_id, "y_true": truth, "y_imputed": estimates,
            }))

        for name, seed in run.versions.items():
            model = joblib.load(run.files(name)[0])
            estimates = model.transform(visible).loc[mask.index].to_numpy()[rows, cols]
            if not np.isfinite(estimates).all():
                raise ValueError("Unscorable masked observation")
            if seed is not None:
                draws.append(estimates)
            record("Mean" if seed is None else "MICE", name, estimates)
        record("MICE", "ensemble", np.mean(draws, axis=0))
    predictions = pd.concat(predictions, ignore_index=True)
    errors = predictions.y_imputed - predictions.y_true
    scored = predictions.assign(ae=errors.abs(), se=errors**2)
    metrics = scored.groupby(["scenario", "variable", "method", "imputation_id"], as_index=False).agg(
        n_samples=("ae", "size"), mae=("ae", "mean"), mse=("se", "mean"))
    metrics["rmse"] = np.sqrt(metrics.pop("mse"))
    publish(files[0], lambda p: predictions.to_csv(p, index=False))
    publish(files[1], lambda p: metrics.to_csv(p, index=False))
    run.commit(stamp, files + mask_files, elapsed_seconds=perf_counter()-start)
    print(metrics.query("variable == 'PM2_5' and imputation_id in ['mean','ensemble']").to_string(index=False))
    print("E1", round(perf_counter()-start, 2), "s")


if __name__ == "__main__":
    execute(evaluate)
