"""Publish core-only E2/E3 results and post-hoc diagnostics from completed predictions."""
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
from core_formal_inputs import (FEAT, MODELS, OUT, ROOT, VERSIONS, csv, hybrid, key, np, pd, raw_frame,
                                read, rel, require, tasks, torch)
from core_formal_models import completed, directory, read_predictions, tags
from src.evaluation.retention import scores
from stage2 import joblib, publish, save_json


def ensemble(parts, identity):
    require(list(parts)==VERSIONS[1:], "Five ordered MICE versions required")
    first = parts[VERSIONS[1]]
    for v,f in parts.items():
        pd.testing.assert_frame_equal(f[["forecast_origin","split","y_true","is_observed"]],
                                      first[["forecast_origin","split","y_true","is_observed"]])
        require(f.index.is_unique and f.imputation_id.eq(v).all(), "Misaligned member")
    out = first.copy().assign(**identity)
    for c in ("y_pred","y_pred_raw","y_pred_base","y_pred_base_raw","residual_pred","y_pred_hybrid_raw"):
        if c in out and first[c].notna().any():
            out[c]=np.stack([f[c].to_numpy(dtype=float) for f in parts.values()]).mean(axis=0)
    if "y_pred_hybrid" in out:
        out["y_pred_hybrid"]=out.y_pred
        out["residual_true"]=out.y_true-out.y_pred_base_raw
        base_final=np.stack([f.y_pred_base_raw.clip(lower=0).to_numpy() for f in parts.values()]).mean(axis=0)
        out["base_error"]=out.y_true-base_final
        out["base_abs_error"]=abs(out.base_error)
        out["hybrid_error"]=out.y_true-out.y_pred
        out["hybrid_abs_error"]=abs(out.hybrid_error)
        out["abs_error_reduction"]=out.base_abs_error-out.hybrid_abs_error
    out["error"]=out.y_true-out.y_pred
    return out.assign(abs_error=abs(out.error),squared_error=out.error**2)


def check_prediction(f, samples, standalone=None):
    eligible=samples[samples.split.ne("train")]
    pd.testing.assert_index_equal(f.index,eligible.index)
    np.testing.assert_array_equal(f.split,eligible.split)
    np.testing.assert_array_equal(f.forecast_origin,eligible.forecast_origin)
    np.testing.assert_array_equal(f.y_true,eligible.y_true)
    require(f.is_observed.all() and f.index.is_unique,"Invalid target")
    np.testing.assert_allclose(f.y_pred,f.y_pred_raw.clip(lower=0))
    np.testing.assert_allclose(f.error,f.y_true-f.y_pred)
    if standalone is not None:
        np.testing.assert_array_equal(f.y_pred_base_raw,standalone.y_pred_raw)
        np.testing.assert_allclose(f.residual_true,f.y_true-f.y_pred_base_raw)
        np.testing.assert_allclose(f.y_pred_raw,f.y_pred_base_raw+f.residual_pred)


def verify_neural(record, expected):
    files=[ROOT/p for p in record["files"]]
    hist=pd.read_parquet(next(p for p in files if p.name=="epoch_history.parquet"))
    weights=torch.load(next(p for p in files if p.name=="best.pt"),map_location="cpu",weights_only=True)
    require(hist.epoch.tolist()==list(range(1,len(hist)+1)) and 1<=len(hist)<=30 and
            weights["epoch"]==hist.loc[hist.val_loss.idxmin(),"epoch"],"Checkpoint/epoch mismatch")
    require(hist.n_train.eq(expected["n_fit"]).all() and hist.n_val.eq(expected["n_internal_val"]).all(),
            "Neural fit/validation count mismatch")
    require(len(hist)==30 or len(hist)-weights["epoch"]==5,"Invalid stopping point")
    if record["task"].startswith("fold"):
        p=next(p for p in files if p.name=="oof_predictions.parquet")
        f=pd.read_parquet(p).set_index("timestamp")
        require(f.index.is_unique and len(f)==expected["n_oof"] and
                (pd.to_datetime(f.preprocessor_fit_cutoff)==pd.Timestamp(expected["fit_end"])).all()
                and pd.Timestamp(expected["internal_val_end"])<f.index.min(), "OOF boundary mismatch")
        np.testing.assert_allclose(f.residual_true,f.y_true-f.y_pred_base_raw)
        imp,xs,ys=joblib.load(next(p for p in files if p.name=="preprocessors.joblib"))
        require(str(imp.fit_end)==expected["fit_end"] and xs.n_samples_seen_>=ys.n_samples_seen_,
                "Fold preprocessor mismatch")


def diagnostics(g, frame, thresholds, missing, ident):
    part=g[g.split=="test"]
    groups,peaks,examples=[],[],[]
    for split,f in g.groupby("split"):
        change=np.sign(f.y_true-frame.y_true.shift().reindex(f.index)).map({-1:"down",0:"flat",1:"up"}).fillna("unknown")
        bins=pd.cut(f.y_true,[-np.inf,*np.unique(thresholds.loc[[.25,.5,.75]]),np.inf]).astype(str)
        for kind,labels in [("hour",f.index.hour),("weekday",f.index.dayofweek),("month",f.index.month),
                ("train_quartile",bins),("change_direction",change),("missing_history24",missing.loc[f.index])]:
            for value,block in f.groupby(labels):
                groups.append(dict(**ident,split=split,group_type=kind,group_value=str(value),small_group=len(block)<30,
                                   **scores(block.y_true,block.y_pred)))
        for q in (.9,.95):
            block=f[f.y_true>=thresholds[q]]
            peaks.append(dict(**ident,split=split,quantile=q,threshold=thresholds[q],underestimate_fraction=(block.error>0).mean(),
                              **scores(block.y_true,block.y_pred)))
    for n in (24,168):
        end=part.index[part.index.to_series().diff(n-1).eq(pd.Timedelta(hours=n-1))]
        if len(end):
            examples.append(part.loc[end[0]-pd.Timedelta(hours=n-1):end[0]].assign(window=f"first_complete_{n}h"))
    peak=part.y_true.idxmax()
    examples.append(part.loc[peak-pd.Timedelta(hours=12):peak+pd.Timedelta(hours=11)].assign(window="posthoc_peak_24h"))
    return groups,peaks,pd.concat(examples).reset_index()


def deltas(before, after):
    out={}
    for m in ("mae","rmse","r2"):
        a,b=before[m],after[m]
        out[m+"_difference"]=b-a
        out[m+"_change_pct"]=100*(b-a)/a if a else np.nan
        if m!="r2":
            out[m+"_decline_pct"]=-out[m+"_change_pct"]
    return out


def catalog(files, cfg, pending=False):
    rows=[]; charts=[]
    lookup={
        "epoch_history.parquet":("训练及早停","epoch","train_loss,val_loss","scaled MSE"),
        "run_summary.csv":("训练耗时","model_name","train_time_sec","s"),
        "fold_boundaries.csv":("实际折边界","fit_start,prediction_end","fold_id","源小时"),
        "oof_predictions.parquet":("折外预报","timestamp","y_true,y_pred_base_raw","µg/m³"),
        "predictions.csv":("浓度与预测","timestamp","y_true,y_pred","µg/m³"),
        "residual_summary.csv":("残差修正效果","split","improved_count,worsened_count","样本"),
        "tree_history.csv":("残差学习曲线","iteration","train_metric","µg/m³"),
        "tree_importance.csv":("残差特征重要性","rank","importance_value","gain 或 split"),
        "oof_plan.csv":("折边界","fit_start,oof_end","fold_id","源小时"),
        "model_metrics.csv":("模型误差","model_name","rmse","µg/m³"),
        "ablation_metrics.csv":("消融比较","model_variant","rmse","µg/m³"),
        "error_groups.csv":("分组误差","group_value","rmse","µg/m³"),
        "peak_diagnostics.csv":("高浓度误差","quantile","mae","µg/m³"),
        "example_windows.csv":("固定示例窗口","timestamp","y_true,y_pred","µg/m³"),
        "comparison_deltas.csv":("模型差异","comparison","rmse_decline_pct","%"),
        "residual_training_features.parquet":("折外残差拟合","residual_true","residual_pred_train","µg/m³")}
    for path in sorted(set(files)):
        title,x,y,unit=lookup.get(path.name,(path.stem,"","",""))
        n=None
        if path.suffix==".parquet":
            n=pq.ParquetFile(path).metadata.num_rows
        elif path.suffix==".csv":
            n=len(pd.read_csv(path))
        rows.append(dict(file_path=rel(path),purpose=title,field_description_path="docs/stage7_core.md",
                    row_count=n,generator="08_core_formal.py / referenced task producer",experiment=rel(path.parent),
                    mode="full",data_version=cfg,file_sha256=hybrid.digest(path),status="completed"))
        if x or (path.parent.name=="predictions" and path.suffix==".csv"):
            if not x: title,x,y,unit="浓度与预测","timestamp","y_true,y_pred","µg/m³"
            charts.append(dict(chart_id=key(rel(path))[:16],title=title,data_file=rel(path),
                    filters="单实验、split、折及重要性类型分别筛选",x=x,y=y,unit=unit,
                    aggregation="按原表口径；MICE ensemble 为五套逐时最终预测的均值",ppt_use=title,priority="核心",
                    limitation="测试阶段仅作事后评价；训练内残差曲线仅描述拟合"))
    if pending:
        for name,d in [("model_metrics.csv","results"),("ablation_metrics.csv","results"),("error_groups.csv","results"),
                       ("peak_diagnostics.csv","results"),("example_windows.csv","results"),("tree_importance.csv","tasks/mice_01/a3"),
                       ("predictions.csv","tasks/mice_01/base"),("fold_boundaries.csv","results"),("run_summary.csv","results")]:
            path=OUT/d/name
            title,x,y,unit=lookup[name]
            rows.append(dict(file_path=rel(path),purpose=title,field_description_path="docs/stage7_core.md",
                generator="08_core_formal.py",experiment="E2/E3 core",mode="full",data_version=cfg,status="pending",
                reason="等待本地终端运行；各版本及模型完整清单见 task_list.csv"))
            charts.append(dict(chart_id=key(rel(path))[:16],title=title,data_file=rel(path),filters="按模型/折/split",
                x=x,y=y,unit=unit,aggregation="按正式明细",ppt_use=title,priority="核心",limitation="等待正式结果"))
    csv(OUT/"manifest.csv",pd.DataFrame(rows))
    csv(OUT/"chart_catalog.csv",pd.DataFrame(charts))


def collect(frozen, validate=False):
    cfg=key(frozen)
    records={(v,t):completed(v,t,cfg) for v,t in tasks()}
    samples=pd.read_parquet(FEAT/"samples.parquet")
    plan=pd.read_csv(OUT/"preparation/oof_plan.csv").set_index("fold_id")
    frame=raw_frame()
    thresholds=frame.loc[frame.split.eq("train"),"y_true"].quantile([.25,.5,.75,.9,.95])
    missing=frame[frozen["settings"]["mean"]["channels"]].isna().any(axis=1).rolling(24).max().shift()
    tables={}; times={}; files=set((OUT/"preparation").glob("*")); summaries=[]; boundaries=[]
    for (v,t),r in records.items():
        files.update(ROOT/p for p in r["files"])
        files.add(directory(v,t)/"done.json")
        if t.startswith("fold") or t=="base":
            verify_neural(r,plan.loc[int(t[-1])] if t!="base" else
                          dict(n_fit=(samples.split=="train").sum(),n_internal_val=(samples.split=="validation").sum()))
        if t.startswith("fold"):
            cache=read(directory(v,t)/f"fold_{t[-1]}"/"manifest.json")
            row=cache["summary"]
            expected=plan.loc[int(t[-1])]
            part=pd.read_parquet(ROOT/cache["predictions"]).set_index("timestamp")
            observed=frame.loc[expected.oof_start:expected.oof_end,"y_true"].dropna()
            pd.testing.assert_index_equal(part.index,observed.index)
            np.testing.assert_array_equal(part.y_true,observed)
            boundaries.append({**row,"model_name":"Informer","config_id":cfg,"mode":"full"})
            summaries.append(boundaries[-1])
            continue
        variant="A1" if t=="base" else t.upper()
        table=read_predictions(directory(v,t))
        check_prediction(table,samples,tables.get((v,"A1")) if variant!="A1" else None)
        require(table.model_variant.eq(variant).all() and table.config_id.eq(cfg).all(),"Prediction identity mismatch")
        tables[v,variant]=table
        sec=r["train_sec"]; infer=r["infer_sec"].copy()
        if variant!="A1":
            model=joblib.load(directory(v,t)/"residual.joblib")
            require(model.booster_.feature_name()==read(directory(v,t)/"settings.json")["features"],"Residual model schema mismatch")
            sec+=sum(records[v,d]["train_sec"] for d in ["base","fold1","fold2","fold3"])
            infer={s:n+records[v,"base"]["infer_sec"][s] for s,n in infer.items()}
            summaries.append(dict(**tags(v,variant,cfg),stage="residual",train_time_sec=r["train_sec"],
                                  inference_time_sec=sum(r["infer_sec"].values()),threads=4,device="cpu"))
        else:
            summaries.append(read(next(ROOT/p for p in r["files"] if Path(p).name=="run_summary.json")))
        times[v,variant]=sec,infer
    for variant in MODELS:
        ident=tags(VERSIONS[1],variant,cfg)
        exp="core_full_ensemble_"+variant
        ident.update(run_id=exp+"_"+cfg[:12],experiment_id=exp,imputation_id="ensemble",imputation_seed=None)
        parts={v:tables[v,variant] for v in VERSIONS[1:]}
        merged=ensemble(parts,ident)
        tables["ensemble",variant]=merged
        times["ensemble",variant]=(sum(times[v,variant][0] for v in parts),
            {s:sum(times[v,variant][1][s] for v in parts) for s in ("validation","test")})
        path=OUT/"predictions"/(exp+".csv")
        if validate:
            saved=pd.read_csv(path,parse_dates=["timestamp","forecast_origin"],index_col="timestamp",float_precision="round_trip")
            for c in ("y_pred","y_pred_raw","y_true","error"):
                np.testing.assert_allclose(saved[c],merged[c])
            pd.testing.assert_index_equal(saved.index,merged.index)
        else:
            csv(path,merged.reset_index())
        files.add(path)
    metrics=[];groups=[];peaks=[];examples=[]
    for (v,variant),f in tables.items():
        ident={k:f[k].iloc[0] for k in ("run_id","experiment_id","model_variant","model_name","imputation_method",
                                        "imputation_id","imputation_seed","seed","mode","config_id")}
        for s,g in f.groupby("split"):
            metrics.append(dict(**ident,split=s,lookback=24,horizon=1,unit="µg/m³",n_samples=len(g),
                                train_time_sec=times[v,variant][0],inference_time_sec=times[v,variant][1][s],
                                **scores(g.y_true,g.y_pred)))
        if not validate:
            a,b,c=diagnostics(f,frame,thresholds,missing,ident)
            groups.extend(a);peaks.extend(b);examples.append(c)
    m=pd.DataFrame(metrics)
    e2=m[m.model_variant.isin(["A1","A3"])]
    e3=m[m.imputation_method.eq("MICE")].copy()
    result=OUT/"results"
    if validate:
        seal=read(OUT/"delivery.json")
        require(seal["config_id"]==cfg,"Delivery configuration mismatch")
        hybrid.verify(seal["files"])
        for path,expected in [(result/"model_metrics.csv",e2),(result/"ablation_metrics.csv",e3)]:
            saved=pd.read_csv(path).set_index(["imputation_id","model_variant","split"]).sort_index()
            calc=expected.set_index(saved.index.names).sort_index()
            pd.testing.assert_index_equal(saved.index,calc.index)
            np.testing.assert_allclose(saved[["mae","rmse","r2","n_samples"]],calc[["mae","rmse","r2","n_samples"]])
        print("Validated 35 task receipts, six versions, three ensembles, E2/E3 metrics and delivery checksums.")
        return
    comparisons=[]
    for s,part in m.groupby("split"):
        p=part.set_index(["imputation_id","model_variant"])
        for variant in ("A1","A3"):
            comparisons.append(dict(split=s,comparison="Mean to MICE",model_variant=variant,
                                **deltas(p.loc[("mean",variant)],p.loc[("ensemble",variant)])))
        for v in ("mean","ensemble"):
            comparisons.append(dict(split=s,comparison="Informer to hybrid",imputation_id=v,
                                **deltas(p.loc[(v,"A1")],p.loc[(v,"A3")])))
    for i,row in e3.iterrows():
        peers=e3[e3.imputation_id.eq(row.imputation_id)&e3.split.eq(row.split)].set_index("model_variant")
        for ref in ("A1","A2"):
            for field,value in deltas(peers.loc[ref],row).items():
                e3.loc[i,field+"_vs_"+ref]=value
    for name,data in [("model_metrics",e2),("e2_summary",e2[e2.imputation_id.isin(["mean","ensemble"])]),
                      ("fold_boundaries",pd.DataFrame(boundaries)),("run_summary",pd.DataFrame(summaries)),
                      ("ablation_metrics",e3),("comparison_deltas",pd.DataFrame(comparisons)),
                      ("error_groups",pd.DataFrame(groups)),("peak_diagnostics",pd.DataFrame(peaks)),
                      ("example_windows",pd.concat(examples)),("train_thresholds",thresholds.rename_axis("quantile").reset_index(name="threshold"))]:
        path=result/(name+".csv"); csv(path,data); files.add(path)
    catalog(files,cfg)
    files.update([OUT/"manifest.csv",OUT/"chart_catalog.csv"])
    save_json(OUT/"delivery.json",dict(config_id=cfg,files=hybrid.hashes(files)))
