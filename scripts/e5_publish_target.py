"""Publish the six validated E5 runs for one pollutant and its MICE ensemble."""
import argparse
from importlib import import_module
from pathlib import Path

runner = import_module("16_e5_lstm_lightgbm")
from e5_preflight import (FINAL, OUT, TARGETS, UNITS, VERSIONS, aligned, csv, digest, np,
                          official, pd, read, rel, require, save_json)
from e4_models import pq
from e4_final_io import MODELS
from e4_final_results import rank
from src.evaluation.retention import scores

MODEL = "LSTM-LightGBM"
FIELDS = ["base_pred_raw", "base_pred", "residual_pred", "y_pred_raw", "y_pred"]


def ensemble_prediction(t, single):
    members = [single[v] for v in VERSIONS if v != "mean"]
    require(len(members) == 5, "Expected five frozen MICE members")
    result = members[0].copy()
    for member in members:
        aligned(result, member)
        require(member.observed_flag.all(), "Unobserved evaluation target")
    result[FIELDS] = np.stack([member[FIELDS].to_numpy() for member in members]).mean(axis=0)
    result["imputation_id"] = "ensemble"
    result["experiment_id"] = f"E5_{t}_ensemble"
    result["residual_true"] = result.y_true - result.base_pred_raw
    result["error"] = result.y_true - result.y_pred
    np.testing.assert_allclose(result.y_pred_raw, result.base_pred_raw + result.residual_pred)
    baseline = official(t, "ensemble", "LSTM")
    aligned(result, baseline)
    np.testing.assert_allclose(result.base_pred, baseline.y_pred, rtol=0, atol=1e-10)
    return result


def make_tables(t, identity):
    dirname = "PM25" if t == "PM2.5" else t
    versions = {}
    timings = []
    sources = {}
    for v in VERSIONS:
        root = OUT / "tasks" / dirname / v
        runner.inspect_result(root, t, v, identity)
        versions[v] = pd.read_parquet(root / "residual/predictions.parquet")
        for name in ["fold1", "fold2", "fold3", "residual"]:
            stamp = root / name / "done.json"
            meta = read(stamp)
            sources[rel(stamp)] = digest(stamp)
            timings.append(dict(target_pollutant=t, imputation_id=v, task=name,
                                train_sec=meta["train_sec"], n_fit=meta.get("n_fit", meta.get("n_train")),
                                n_oof=meta.get("n_oof"), best_epoch=meta.get("best_epoch")))
    versions["ensemble"] = ensemble_prediction(t, versions)
    metrics = []
    for v, f in versions.items():
        persistence = official(t, v, "Persistence")
        aligned(f, persistence)
        for split, g in f.groupby("split"):
            result = scores(g.y_true, g.y_pred)
            persistence_rmse = scores(g.y_true, persistence.loc[g.index, "y_pred"])["rmse"]
            metrics.append(dict(target_pollutant=t, imputation_id=v, split=split, model_name=MODEL,
                              experiment_id=g.experiment_id.iloc[0], model_variant="full_residual",
                              imputation_method="Mean" if v=="mean" else "MICE", unit=UNITS[t],
                              source_side="local", **result, mse=np.mean((g.y_true-g.y_pred)**2),
                              rmse_skill=1-result["rmse"]/persistence_rmse))
    metrics = pd.DataFrame(metrics)
    main = metrics[metrics.imputation_id.isin(["mean", "ensemble"])]
    prior_path = FINAL.parent / "all_pollutants_summary.csv"
    prior = pd.read_csv(prior_path, float_precision="round_trip")
    prior = prior[prior.target_pollutant == t]
    require(len(prior) == 36 and set(prior.model_name) == set(MODELS), "Historical nine-model matrix")
    for (model,v), rows in prior.groupby(["model_name","imputation_id"]):
        ref = official(t,v,model)
        aligned(versions[v],ref)
        for row in rows.itertuples():
            observed = ref[ref.split == row.split]
            s = scores(observed.y_true,observed.y_pred)
            np.testing.assert_allclose([s["n"],s["mae"],s["rmse"],s["r2"]], [row.n,row.mae,row.rmse,row.r2])
    sources[rel(prior_path)] = digest(prior_path)
    rankings = rank(pd.concat([prior,main[prior.columns]],ignore_index=True))
    comparison = prior.merge(main, on=["target_pollutant","imputation_id","split"], suffixes=("_reference","_candidate"),
                             validate="many_to_one")
    comparison = comparison.assign(mae_reduction=comparison.mae_reference-comparison.mae_candidate,
                                   rmse_reduction=comparison.rmse_reference-comparison.rmse_candidate)
    comparison["rmse_improvement_pct"] = 100*comparison.rmse_reduction/comparison.rmse_reference
    tables = {"e5_single.csv":metrics[metrics.imputation_id != "ensemble"],"e5_summary.csv":main,
              "e5_model_comparison.csv":comparison, "e5_model_rankings.csv":rankings,
              "e5_model_timing.csv":pd.DataFrame(timings),
              "e5_predictions.parquet":pd.concat(versions.values()).reset_index()}
    return tables, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=TARGETS)
    parser.add_argument("--validate", action="store_true", help="Read-only verification of published tables")
    args = parser.parse_args()
    t = args.target
    identity = runner.check_freeze()
    tables, sources = make_tables(t, identity)
    dest = OUT / "results" / ("PM25" if t=="PM2.5" else t)
    if args.validate:
        audit = read(dest/"audit.json")
        require(audit["freeze_sha256"] == identity and audit["sources"] == sources, "Publication sources changed")
        for name, expected in tables.items():
            path = dest/name
            require(digest(path) == audit["files"][name], f"Publication digest: {name}")
            if path.suffix == ".parquet":
                actual = pd.read_parquet(path)
            else:
                actual = pd.read_csv(path, float_precision="round_trip")
            pd.testing.assert_frame_equal(expected.reset_index(drop=True),actual,check_dtype=False)
        # Pivot by timestamp to recompute the ensemble independently of the publication routine.
        saved = pd.read_parquet(dest/"e5_predictions.parquet")
        for col in FIELDS:
            wide = saved.pivot(index="timestamp",columns="imputation_id",values=col)
            require(not wide.isna().any().any(), "Incomplete member timestamps")
            np.testing.assert_allclose(wide[VERSIONS[1:]].mean(axis=1),wide.ensemble,atol=1e-12,rtol=0)
    else:
        with runner.writer(dest):
            for name, rows in tables.items():
                if Path(name).suffix == ".parquet":
                    pq(dest/name,rows)
                else:
                    csv(dest/name,rows)
            save_json(dest/"audit.json",dict(target_pollutant=t, freeze_sha256=identity,sources=sources,
                aggregation="Arithmetic mean after per-member clipping; y_pred_raw is the mean before clipping",
                files={name:digest(dest/name) for name in tables}))
    print(("Validated" if args.validate else "Published"), rel(dest))


if __name__ == "__main__":
    main()
