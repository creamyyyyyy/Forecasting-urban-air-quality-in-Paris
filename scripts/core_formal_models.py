"""Stage-seven task workers. One process owns one final model, OOF fold or residual fit."""
from argparse import Namespace
from pathlib import Path
from time import perf_counter

from core_formal_inputs import (CFG, FEAT, MODELS, OUT, ROOT, base, csv, hybrid, key, np, pd, raw_frame,
                                read, rel, require, torch)
from stage2 import joblib, publish, save_json, yaml
from stage4_runtime import lightgbm
from src.evaluation.retention import RunRecorder, residual_frame, scores
from src.models.informer import Informer, InformerConfig
from src.training.hybrid import expanding_blocks, residual_features


def directory(v, task):
    return OUT/"tasks"/v/task


def tags(v, variant, cfg):
    exp = "core_full_"+v+"_"+variant
    return dict(run_id=exp+"_"+cfg[:12], experiment_id=exp, model_name=MODELS[variant],
                imputation_method="Mean" if v=="mean" else "MICE", imputation_id=v,
                imputation_seed=None if v=="mean" else 41+int(v[-2:]), seed=42, fold_id=None,
                mode="full", config_id=cfg, model_variant=variant)


def dependencies(task):
    return ["base","fold1","fold2","fold3"] if task in ("a2","a3") else []


def completed(v, task, cfg):
    record = read(directory(v,task)/"done.json")
    require((record["config_id"],record["version"],record["task"])==(cfg,v,task), "Task identity mismatch")
    hybrid.verify(record["files"])
    require(record["dependencies"]==dep_hashes(v,task), "Task dependencies changed")
    return record


def dep_hashes(v, task):
    return hybrid.hashes([directory(v,d)/"done.json" for d in dependencies(task)])


def prediction(labels, raw, identity, split, correction=None):
    # Serialize a float64 representation of the original float32 network output without
    # losing any binary digits when the shared prediction CSV is loaded for A2/A3.
    raw=np.asarray(raw,dtype=np.float64)
    f = labels[["forecast_origin","y_true"]].copy().assign(is_observed=True)
    if correction is None:
        f = f.assign(y_pred_raw=raw, y_pred_base=np.nan, residual_true=np.nan, residual_pred=np.nan)
    else:
        f = residual_frame(f.assign(y_pred_base_raw=raw, residual_pred=correction))
        f = f.assign(y_pred_raw=f.y_pred_hybrid_raw, y_pred_base=f.y_pred_base_raw)
    f["y_pred"] = f.y_pred_raw.clip(lower=0)
    f["error"] = f.y_true-f.y_pred
    return f.assign(abs_error=abs(f.error), squared_error=f.error**2, split=split, **identity)


def save_predictions(dest, tables):
    rows=pd.concat(tables,verify_integrity=True).sort_index()
    csv(dest/"predictions.csv", rows.rename_axis("timestamp").reset_index())


def single_metrics(dest, result, v, task, cfg):
    f=read_predictions(dest)
    sec=result["train_sec"]
    infer=result["infer_sec"].copy()
    if task!="base":
        sec+=sum(read(directory(v,d)/"done.json")["train_sec"] for d in dependencies(task))
        for s in infer:
            infer[s]+=read(directory(v,"base")/"done.json")["infer_sec"][s]
    rows=[dict(**tags(v,"A1" if task=="base" else task.upper(),cfg),split=s,lookback=24,horizon=1,
                n_samples=len(g),unit="µg/m³",train_time_sec=sec,inference_time_sec=infer[s],
                **scores(g.y_true,g.y_pred)) for s,g in f.groupby("split")]
    csv(dest/"model_metrics.csv",pd.DataFrame(rows))
    result["files"].append(dest/"model_metrics.csv")


def read_predictions(dest):
    return pd.read_csv(dest/"predictions.csv", index_col="timestamp", parse_dates=["timestamp","forecast_origin"],
                       float_precision="round_trip")


def final_model(v, cfg, frozen, dest):
    # Stage five owns the epoch-level RNG/optimizer checkpoints and validation predictions.
    base.train(Namespace(config=rel(CFG), smoke=False, imputation_id=v, resume=True))
    samples, arrays, ys, info, _, checked = base.audited_inputs(yaml.safe_load(CFG.read_bytes()), CFG,"full",v)
    candidates = []
    for stamp in (ROOT/"outputs/informer/full"/v).glob("*/manifest.json"):
        s = read(stamp.parent/"hyperparameters.json")
        if (all(s.get(k)==value for k,value in frozen["settings"][v].items()) and s["inputs"]==checked
                and s["torch"]==frozen["torch"] and s["feature_key"]==info["feature_key"]
                and all(frozen["source"].get(p)==h for p,h in s["source_sha256"].items())):
            candidates.append(stamp)
    require(len(candidates)==1, "Expected one matching full Informer checkpoint")
    stamp = candidates[0]
    ref = read(stamp)
    hybrid.verify(ref["files"])
    state = torch.load(stamp.parent/"best.pt", map_location="cpu", weights_only=True)
    summary = read(stamp.parent/"run_summary.json")
    require(state["config_id"]==ref["config_id"] and state["epoch"]==summary["best_epoch"], "Invalid checkpoint")
    model = Informer(InformerConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    saved_val = next(ROOT/p for p in ref["files"] if Path(p).name=="evaluation_predictions.parquet")
    val = pd.read_parquet(saved_val).set_index("timestamp")
    test_ids = torch.from_numpy(np.flatnonzero(samples.split.eq("test")))
    start = perf_counter()
    test_base = hybrid.original_scale(model, arrays, test_ids, ys, 42)
    test_time = perf_counter()-start
    val_rows = samples[samples.split=="validation"]
    pd.testing.assert_index_equal(val.index,val_rows.index)
    np.testing.assert_array_equal(val.y_true,val_rows.y_true)
    ident = tags(v,"A1",cfg)
    save_predictions(dest,[prediction(val_rows,val.y_pred_raw,ident,"validation"),
                           prediction(samples.iloc[test_ids.numpy()],test_base,ident,"test")])
    return dict(files=[stamp,*[ROOT/p for p in ref["files"]],dest/"predictions.csv"],
                train_sec=summary["train_time_sec"], infer_sec=dict(validation=summary["inference_time_sec"],test=test_time))


def fold(v, task, cfg, frozen, dest):
    fid = int(task[-1])
    settings = frozen["settings"][v]
    samples = pd.read_parquet(FEAT/"samples.parquet")
    frame = raw_frame().query("split=='train'")
    interval = list(expanding_blocks(frame.index))[fid-1]
    identity = tags(v,"A3",cfg)
    del identity["fold_id"]
    save_json(dest/"settings.json",settings)
    folder = dest/f"fold_{fid}"
    cache = hybrid.fold_run(folder, identity, fid, interval, frame, samples, settings,
                            yaml.safe_load(CFG.read_bytes())["imputation"], True)
    require(cache["summary"]["n_oof_valid"]==samples.index.isin(interval[2]).sum(), "Fold coverage mismatch")
    imp,_,_=joblib.load(folder/"preprocessors.joblib")
    source=frame.loc[:interval[2][-1],settings["channels"]]
    filled=imp.transform(source)
    positions,fields=np.where(source.isna())
    cells=pd.DataFrame(dict(timestamp=source.index[positions], variable=source.columns[fields],
        original_value=np.nan,imputed_value=filled.to_numpy()[positions,fields],
        missing_reason=np.where(frame.csv_row.loc[source.index].isna().to_numpy()[positions],"absent_hour","source_sentinel")))
    cells=cells.assign(**identity,fold_id=fid,split="train",is_artificial_mask=False,scenario_id="natural",mask_id=None)
    publish(dest/"imputed_cells.parquet",lambda p:cells.to_parquet(p,index=False))
    fitlog=pd.DataFrame(dict(variable=settings["channels"])).assign(**identity,fold_id=fid,split="train",
        fit_start=str(imp.fit_start),fit_end=str(imp.fit_end),max_iter=imp.max_iter if imp.seed is not None else None,
        actual_iterations=getattr(imp.model,"n_iter_",None),preprocessing_sec=cache["summary"]["preprocessing_sec"],
        timing_scope="whole fold preprocessing including scalers and persistence",status="completed")
    csv(dest/"imputation_fit_log.csv",fitlog)
    return dict(files=[dest/"settings.json",dest/"imputed_cells.parquet",dest/"imputation_fit_log.csv",
                      folder/"manifest.json",*[ROOT/p for p in cache["files"]]],
                train_sec=cache["summary"]["train_time_sec"], infer_sec={"oof":cache["summary"]["inference_time_sec"]})


def residual(v, task, cfg, frozen, dest):
    variant = task.upper()
    identity = tags(v, variant, cfg)
    caches = [read(directory(v,f"fold{i}")/f"fold_{i}"/"manifest.json") for i in (1,2,3)]
    oof = pd.concat([pd.read_parquet(ROOT/c["predictions"]).set_index("timestamp") for c in caches])
    features = pd.concat([pd.read_parquet(ROOT/c["features"]) for c in caches])
    raw = raw_frame().query("split=='train'")
    expected = raw.iloc[len(raw)//2:].y_true.dropna()
    pd.testing.assert_index_equal(oof.index,expected.index)
    pd.testing.assert_index_equal(features.index,expected.index)
    np.testing.assert_array_equal(oof.y_true,expected)
    np.testing.assert_array_equal(oof.y_pred_base_raw,features.y_pred_base_raw)
    np.testing.assert_array_equal(oof.residual_true,expected-oof.y_pred_base_raw)
    if variant=="A2":
        features = features[["y_pred_base_raw"]]
    curves = {}
    start = perf_counter()
    model = lightgbm.LGBMRegressor(**frozen["residual_params"],verbosity=-1)
    model.fit(features,oof.residual_true,eval_set=[(features,oof.residual_true)],eval_names=["oof_train"],
              eval_metric="l1",callbacks=[lightgbm.record_evaluation(curves)])
    train_sec = perf_counter()-start
    publish(dest/"residual.joblib", lambda p:joblib.dump(model,p))
    rec = RunRecorder(dest, **identity,split="train")
    rec.residual_training(oof,features,model.predict(features,validate_features=True))
    fi = []
    for kind in ("gain","split"):
        vals = pd.Series(model.booster_.feature_importance(kind),index=features.columns)
        fi.extend(dict(feature_name=k,importance_type=kind,importance_value=x,rank=i)
                  for i,(k,x) in enumerate(vals.sort_values(ascending=False,kind="stable").items(),1))
    csv(dest/"tree_importance.csv",pd.DataFrame(fi).assign(**identity))
    loss = curves["oof_train"]["l1"]
    csv(dest/"tree_history.csv",pd.DataFrame(dict(iteration=np.arange(1,len(loss)+1),train_metric=loss,
        val_metric=np.nan,metric_name="L1",scale="original residual µg/m³",prediction_scope="in_sample")).assign(**identity))
    save_json(dest/"settings.json",dict(parameters=frozen["residual_params"],features=list(features),
              fit_target="observed y_true - unclipped OOF Informer", **identity))
    base_rows = read_predictions(directory(v,"base"))
    tree = pd.read_parquet(FEAT/v/"tree.parquet") if variant=="A3" else None
    tables, elapsed, summaries = [], {}, []
    for split,g in base_rows.groupby("split",sort=False):
        start = perf_counter()
        base_raw = g.y_pred_raw.rename("y_pred_base_raw")
        x = (residual_features(tree.loc[g.index],base_raw,frozen["settings"][v]["channels"])
             if variant=="A3" else base_raw.to_frame())
        correction = model.predict(x,validate_features=True)
        elapsed[split] = perf_counter()-start
        f = prediction(g,base_raw,identity,split,correction)
        tables.append(f)
        summaries.append(dict(**identity,split=split,**scores(f.y_true,f.y_pred),
            **{"residual_"+k:n for k,n in scores(f.residual_true,f.residual_pred).items()},
            std_error=f.error.std(),improved_count=(f.abs_error_reduction>0).sum(),
            worsened_count=(f.abs_error_reduction<0).sum(),unchanged_count=(f.abs_error_reduction==0).sum()))
    save_predictions(dest,tables)
    csv(dest/"residual_summary.csv",pd.DataFrame(summaries))
    files = [dest/n for n in ("residual.joblib","tree_importance.csv","tree_history.csv","settings.json",
                                "predictions.csv","residual_summary.csv")] + [rec.root/"residual_training_features.parquet"]
    return dict(files=files,train_sec=train_sec,infer_sec=elapsed)
