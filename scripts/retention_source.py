"""Read stage 1–3 artifacts and create small summaries or sparse visualization tables."""
import re
import numpy as np
import pandas as pd


def data_tables(a):
    f, cols = a.frame, a.cols
    tr = f.loc[f.split=="train",cols]
    summaries, periods, correlations, lagged, intervals = [], [], [], [], []
    for split, group in f.groupby("split"):
        for c in cols:
            x = group[c]
            row = dict(split=split, variable=c, unit=a.units[c], count=x.count(), missing_count=x.isna().sum(),
                       mean=x.mean(), std=x.std(), min=x.min(), max=x.max())
            row.update(dict(zip(["p25","median","p75","p90","p95","p99"],x.quantile([.25,.5,.75,.9,.95,.99]))))
            summaries.append(row)
    for col in cols:
        x = tr[col]
        for kind, labels in [("hour",tr.index.hour),("weekday",tr.index.day_of_week),("month",tr.index.month)]:
            stats = x.groupby(labels).agg(["count","mean","median","std"])
            periods.append(stats.rename_axis("group_value").reset_index().assign(group_type=kind, variable=col,unit=a.units[col],split="train"))
        for other in cols:
            pair = pd.concat([x,tr[other]],axis=1).dropna()
            correlations.append(dict(variable_a=col,variable_b=other,n_pairs=len(pair),split="train",
                                     pearson=x.corr(tr[other]),spearman=x.corr(tr[other],method="spearman")))
        for lag in range(1,169):
            shifted = x.shift(lag)
            lagged.append(dict(variable=col,target="PM2_5",lag_hours=lag,split="train",
                               pearson=shifted.corr(tr.PM2_5),n_pairs=(shifted.notna() & tr.PM2_5.notna()).sum()))
        # Break intervals when the cleaning reason or the split changes.
        reason = pd.Series(np.where(f.csv_row.isna(),"absent_hour","source_sentinel"),index=f.index)
        active = f[col].isna()
        start = active.ne(active.shift()) | reason.ne(reason.shift()) | f.split.ne(f.split.shift())
        for _, group in f[active].groupby(start.cumsum()[active]):
            stamp = group.index[0]
            intervals.append(dict(variable=col,start=stamp,end=group.index[-1],length_hours=len(group),
                                  reason=reason[stamp],split=group.split.iloc[0]))
    a.write("data/variable_summary.csv",summaries,"split variable")
    a.write("data/missing_intervals.csv",intervals,"variable start")
    a.write("data/correlation.csv",correlations,"variable_a variable_b")
    a.write("data/periodic_summary.csv",pd.concat(periods),"variable group_type group_value")
    a.write("features/lag_correlation.csv",lagged,"variable lag_hours")
    bounds = a.json("outputs/data_audit/split_indices.json")["splits"]
    a.write("data/split_boundaries.csv",[dict(split=k,start=v["first_timestamp"],end=v["last_timestamp"],
             n_hours=v["hours"],n_observed_targets=v["valid_targets"]) for k,v in bounds.items()],"split")
    abnormal = pd.read_csv(a.root/"outputs/data_audit/abnormal_records.csv")
    rows = []
    for _,r in abnormal.drop_duplicates("reason").iterrows():
        t = pd.Timestamp(r.source_time)
        var = r.reason.split(":")[0] if ":" in r.reason else {1:"display_time",2:"timestamp",7:"sea_level_pressure"}[r.csv_column]
        cleaned = f.at[t,var] if var in cols else (t if var=="timestamp" else None)
        rows.append(dict(timestamp=t,variable=var,raw_value=r.raw_value,cleaned_value=str(cleaned) if pd.notna(cleaned) else None,
                         reason=r.reason,split=f.at[t,"split"]))
    t=f.index[f.csv_row.isna()][0]
    rows.append(dict(timestamp=t,variable="PM2_5",raw_value=None,cleaned_value=None,reason="absent_hour",split=f.at[t,"split"]))
    a.write("data/cleaning_examples.csv",rows,"variable reason")


def imputation_tables(a):
    root = a.root/"outputs/imputation"
    f, cols = a.frame,a.cols
    obs = f[cols].notna()
    r,c = np.where(~obs)
    seedmap=a.json("outputs/imputation/run_config.json")["seeds"]
    cells, masks, examples, logs = [], [], [], []
    idx = ["scenario_id","timestamp","variable"]
    for name,seed in seedmap.items():
        file = "mean_imputed" if name=="mean" else name.replace("mice_","mice_imputed_")
        filled = pd.read_parquet(root/(file+".parquet"))
        pd.testing.assert_frame_equal(filled.where(obs), f[cols])
        cells.append(pd.DataFrame(dict(timestamp=f.index[r],variable=obs.columns[c],split=f.split.to_numpy()[r],
                     missing_reason=np.where(f.csv_row.isna().to_numpy()[r],"absent_hour","source_sentinel"),
                     imputed_value=filled.to_numpy()[r,c],imputation_id=name,imputation_seed=seed,
                     method="Mean" if seed is None else "MICE",scenario_id="natural",mask_id=None,is_artificial_mask=False)))
    pred = pd.read_csv(root/"imputation_predictions.csv",parse_dates=["timestamp"]).rename(columns={"scenario":"scenario_id"})
    for path in sorted(root.glob("mask_*.parquet")):
        scenario = path.stem[5:]
        mask = pd.read_parquet(path)
        rr,cc=np.where(mask)
        truth=f.loc[mask.index,cols]
        block = mask.all(axis=1)
        gaps=(block & ~block.shift(1,fill_value=False)).cumsum()
        mid=scenario+"-"+a.hash(path)[:12]
        m=pd.DataFrame(dict(scenario_id=scenario,mask_id=mid,timestamp=mask.index[rr],variable=mask.columns[cc],
                            true_value=truth.to_numpy()[rr,cc],gap_id=gaps.to_numpy()[rr] if scenario=="block_12h" else None))
        assert m.true_value.notna().all()
        masks.append(m)
        p=pred[pred.scenario_id==scenario].merge(m,on=idx,validate="many_to_one")
        assert len(p)==len(m)*7
        np.testing.assert_allclose(p.y_true,p.true_value)
        v=p[p.imputation_id!="ensemble"].copy()
        cells.append(v[idx+["mask_id","imputation_id","method","y_imputed"]].rename(columns={"y_imputed":"imputed_value"}).assign(
              split="validation",imputation_seed=v.imputation_id.map(seedmap),is_artificial_mask=True,missing_reason="E1_mask"))
        pv=p[p.variable=="PM2_5"].pivot(index="timestamp",columns="imputation_id",values="y_imputed")
        first=pv.index.min()
        window=truth.PM2_5.loc[max(mask.index.min(),first-pd.Timedelta(hours=6)):first+pd.Timedelta(hours=17)]
        ex=pd.DataFrame(dict(true_value=window,masked_value=window.mask(mask.loc[window.index,"PM2_5"]),
                             is_masked=mask.loc[window.index,"PM2_5"]))
        for name in pv:
            ex[name]=pv[name].reindex(window.index).where(ex.is_masked,window)
        examples.append(ex.reset_index().assign(variable="PM2_5",scenario_id=scenario,mask_id=mid,split="validation"))
    allcells=pd.concat(cells,ignore_index=True)
    allcells["original_value"]=np.nan
    allcells["imputation_method"]=allcells.method
    wide=allcells[allcells.method=="MICE"].pivot(index=idx,columns="imputation_id",values="imputed_value")
    assert wide.notna().all().all() and len(wide.columns)==5
    result=wide.assign(mean=wide.mean(axis=1),std=wide.std(axis=1),min=wide.min(axis=1),max=wide.max(axis=1)).reset_index()
    agg=pred[pred.imputation_id=="ensemble"].set_index(idx)
    np.testing.assert_allclose(result.set_index(idx).loc[agg.index,"mean"],agg.y_imputed)
    result["split"]=result.timestamp.map(f.split)
    a.write("imputation/cell_ensemble.parquet",result,"scenario_id timestamp variable")
    a.write("imputation/imputed_cells.parquet",allcells,"scenario_id timestamp variable imputation_id")
    a.write("imputation/mask_details.parquet",pd.concat(masks).assign(split="validation"),"scenario_id timestamp variable")
    a.write("imputation/examples.csv",pd.concat(examples),"scenario_id timestamp variable")
    metric=pd.read_csv(root/"imputation_metrics.csv").rename(columns={"scenario":"scenario_id","n_samples":"n"})
    for key,g in pred.groupby(["scenario_id","variable","method","imputation_id"]):
        row=metric.set_index(["scenario_id","variable","method","imputation_id"]).loc[key]
        e=g.y_true-g.y_imputed
        np.testing.assert_allclose([len(g),abs(e).mean(),np.sqrt((e**2).mean())],[row.n,row.mae,row.rmse])
    a.write("imputation/metrics.csv",metric.assign(unit=metric.variable.map(a.units),runtime_sec=np.nan,
            imputation_method=metric.method,imputation_seed=metric.imputation_id.map(seedmap),split="validation"),"scenario_id variable method imputation_id")
    import joblib
    for mode in ["full","smoke"]:
        sub="" if mode=="full" else "/smoke"
        key=a.json(f"outputs/features{sub}/summary.json")["stage2_key"]
        folder=a.root/f"outputs/imputation{sub}/checkpoints"/key
        for path in folder.glob("*.joblib"):
            model=joblib.load(path)
            info=a.json(path.with_suffix(".json"))
            logs.append(dict(mode=mode,run_id="stage2_"+mode,config_id=key,scope="final",imputation_id=path.stem,
                      imputation_seed=model.seed,imputation_method="Mean" if model.seed is None else "MICE",
                      fit_start=model.fit_start,fit_end=model.fit_end,variables=",".join(model.columns),
                      max_iter=model.max_iter if model.model is not None else None,actual_iter=getattr(model.model,"n_iter_",None),
                      runtime_sec=None,pipeline_sec=info["elapsed_seconds"],status="completed"))
    for p in (a.root/"outputs/baselines/smoke").glob("*/fold_*/imputer.joblib"):
        model=joblib.load(p)
        logs.append(dict(mode="smoke",run_id="stage4_smoke",config_id=a.json(p.parent/"manifest.json")["key"],
                    scope="Stacking_OOF",fold_id=int(p.parent.name[5:]),imputation_id=p.parent.parent.name,
                    imputation_method="Mean" if model.seed is None else "MICE",imputation_seed=model.seed,
                    fit_start=model.fit_start,fit_end=model.fit_end,variables=",".join(model.columns),
                    max_iter=model.max_iter if model.model is not None else None,actual_iter=getattr(model.model,"n_iter_",None),
                    runtime_sec=None,pipeline_sec=None,status="completed"))
    a.write("imputation/fit_log.csv",logs,"mode scope imputation_id fold_id")


def feature_tables(a):
    base=a.root/"outputs/features"
    meta=a.json(base/"summary.json")
    sample=pd.read_parquet(base/"samples.parquet")
    selected=sample.groupby("split",sort=False).head(1)
    dictionaries,win,tab=[],[],[]
    for field in a.json(base/"mean/manifest.json")["tree_columns"]:
        src=next((c for c in a.cols if field.startswith(c+"_")),None)
        op=field[len(src)+1:] if src else field
        n=re.search(r"(\d+)$",op)
        k=int(n[1]) if n else None
        kind=op[:n.start()] if n else op
        definition={"lag":"x(s−k)","missing_lag":"缺失标志(s−k)","missing_count":"最近 k 个历史小时的缺失数",
                    "mean":"最近 k 小时均值","std":"最近 k 小时总体标准差","min":"最近 k 小时最小值",
                    "max":"最近 k 小时最大值","change":"x(s−1)−x(s−1−k)"}.get(kind,"目标时刻日历 "+field)
        dictionaries.append(dict(feature_name=field,source_variable=src or "timestamp",definition=definition,
              lag_hours=k if kind in ("lag","change","missing_lag") else None,
              window_hours=k if kind in ("mean","std","min","max","missing_count") else None,
              unit=a.units[src] if src and "missing" not in op else "dimensionless",available_at_forecast_origin=True,
              models="RF/GBM/LightGBM/Stacking base",standardized=False))
    for c in a.cols:
        dictionaries.append(dict(feature_name="sequence_"+c,source_variable=c,definition="x(s−24)..x(s−1) 按时间升序",
               window_hours=24,unit="train MinMax",available_at_forecast_origin=True,models="LSTM",standardized=True))
    for c in list(a.cols)+meta["calendar"]:
        dictionaries.append(dict(feature_name="sequence_aux_"+c,source_variable=c if c in a.cols else "timestamp",
              definition="历史缺失标记" if c in a.cols else "历史日历；LSTM 月份除以12",
              unit="dimensionless",available_at_forecast_origin=True,models="LSTM",standardized=False,window_hours=24))
    for name in meta["versions"]:
        file="mean_imputed" if name=="mean" else name.replace("mice_","mice_imputed_")
        data=pd.read_parquet(a.root/"outputs/imputation"/(file+".parquet"))
        tree=pd.read_parquet(base/name/"tree.parquet").loc[selected.index]
        common=dict(imputation_id=name,imputation_seed=a.seeds[name],imputation_method="Mean" if name=="mean" else "MICE")
        tab.append(tree.join(selected[["split","forecast_origin","y_true"]]).reset_index().assign(**common,input_dim=tree.shape[1],
                    sample_id=selected.target_position.to_numpy()))
        for t,r in selected.iterrows():
            hist=data.loc[r.window_start:r.forecast_origin]
            flags=a.frame.loc[hist.index,a.cols].isna().add_prefix("missing_")
            assert len(hist)==24 and hist.index.max()<t
            win.append(hist.join(flags).rename_axis("input_timestamp").reset_index().assign(**common,
                       split=r.split,sample_id=r.target_position,target_timestamp=t,forecast_origin=r.forecast_origin,
                       relative_hour=np.arange(-24,0),target_value=r.y_true))
    a.write("features/feature_dictionary.csv",dictionaries,"feature_name")
    a.write("features/window_examples.parquet",pd.concat(win),"imputation_id sample_id input_timestamp")
    a.write("features/tabular_examples.csv",pd.concat(tab),"imputation_id sample_id")
