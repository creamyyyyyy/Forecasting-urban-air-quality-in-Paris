"""Read full-precision forecasts and compare them to observed source-hour labels."""
from e4_final_io import *

def reference(t):
    clean=pd.read_csv("data/processed/hourly_cleaned.csv",index_col="timestamp",parse_dates=True)
    mask=pd.read_csv("data/processed/observed_mask.csv",index_col="timestamp",parse_dates=True)
    col=t.replace("PM2.5","PM2_5")
    require(clean.index.equals(pd.date_range("2023-01-01", periods=8760,freq="h")),"hour grid")
    expected=np.select([clean.index<=pd.Timestamp("2023-08-22 13:00"),clean.index<pd.Timestamp("2023-10-20")],["train","validation"],default="test")
    require((clean.split==expected).all() and mask.index.equals(clean.index) and mask[col].equals(clean[col].notna()),"split/mask "+t)
    return clean.loc[mask[col] & (np.arange(len(clean))>=24),[col,"split"]].rename(columns={col:"y_true"})

def load(t):
    if t=="PM2.5":
        p=PM/"predictions.parquet"
        f=pd.read_parquet(p).query("model_variant!='A2'").copy()
        f["source_side"]=np.where(f.model_variant=="baseline","partner","local")
        f["source_path"]=f.source_file
        f["target_pollutant"]=t
        f=f.rename(columns={"is_observed":"observed"})
    else:
        p=CORE/"results/e4_core_predictions.parquet"
        f=pd.read_parquet(p,filters=[("target_pollutant","=",t)]).assign(source_side="local",source_path=p.as_posix())
        frames=[f]
        for p in sorted((partner(t)/"predictions").glob("*.csv")):
            b=pd.read_csv(p).rename(columns={"target":"target_pollutant","is_observed":"observed"})
            require(b.target_pollutant.eq(t).all() and b["mode"].eq("formal").all() and b.experiment_id.eq(p.stem).all(),p)
            frames.append(b.assign(source_side="partner",source_path=p.as_posix(),model_variant="baseline"))
        f=pd.concat(frames,ignore_index=True)
    f["original_model_name"]=f.model_name
    f.model_name=f.model_name.replace(ALIASES)
    f.timestamp=pd.to_datetime(f.timestamp)
    f.forecast_origin=pd.to_datetime(f.forecast_origin)
    f["unit"]=unit(t)
    f["source_experiment"]=np.where((t!="PM2.5") & f.source_side.eq("local"),"E4","E2")
    return f.sort_values(["model_name","imputation_id","timestamp"])

def reported(t):
    if t=="PM2.5":
        p=PM
        pairs=[p/"e2_single.csv",p/"e2_summary.csv"]
    else:
        p=CORE/"results"
        pairs=[p/"e4_core_single.csv",p/"e4_core_summary.csv",partner(t)/"results/model_metrics.csv",partner(t)/"results/main_comparison.csv"]
    frames=[]
    for p in pairs:
        f=pd.read_csv(p).rename(columns={"target":"target_pollutant","n_samples":"n"})
        if t=="PM2.5":
            f["target_pollutant"]=t
        frames.append(f[f.target_pollutant==t].assign(metric_source=p.as_posix()))
    result=pd.concat(frames)
    result.model_name=result.model_name.replace(ALIASES)
    return result

def folds(t,ref):
    stack=[]
    residual=[]
    root=partner(t)
    vfy=obj(root/"logs/verification.json")
    require(vfy["status"]=="passed" and len(vfy["direct_configurations"])==42 and len(vfy["fold_checks"])==18,"partner replay "+t)
    point=pd.read_parquet(root/"visualization_data/oof/predictions.parquet")
    bounds=pd.read_csv(root/"visualization_data/oof/fold_boundaries.csv")
    local=pd.read_csv(CORE/"results/oof_fold_boundaries.csv").query("target_pollutant==@t")
    for table in [bounds,local]:
        require(len(table)==18 and set(zip(table.imputation_id,table.fold_id))=={(v,i) for v in VERSIONS[:-1] for i in (1,2,3)},"fold matrix")
    for v in VERSIONS[:-1]:
        train=pd.read_parquet(CORE/t/"tasks"/v/"a3/residual_training.parquet")
        require(train.index.is_unique,"residual training duplicates")
        count=0
        for b in bounds[bounds.imputation_id==v].itertuples():
            times=ref.loc[b.prediction_start:b.prediction_end]
            part=point[(point.fold_id==b.fold_id)&(point.imputation_id==v)]
            require(b.preprocessor_fit_cutoff<=b.fit_end<b.prediction_start and times.split.eq("train").all() and set(part.base_model)=={"RF","GBM"},"stack boundary")
            for _,g in part.groupby("base_model"):
                g=g.set_index("timestamp").sort_index()
                require(g.index.equals(times.index) and len(times)==b.n_oof_valid,"OOF sample")
                np.testing.assert_allclose(g.y_true,times.y_true,rtol=0,atol=TOL)
                np.testing.assert_allclose(g.residual_true,g.y_true-g.y_pred_base_raw,rtol=0,atol=TOL)
            count+=len(times)
            stack.append(dict(target_pollutant=t,**b._asdict(),validation_status="pass"))
        meta=obj(root/"checkpoints"/v/"Stacking/complete.json")
        require(count==meta["n_train"]==meta["n_oof_valid"],"stack meta training size")
        for b in local[local.imputation_id==v].itertuples():
            base=CORE/t/"tasks"/v/b.task
            pred=pd.read_parquet(base/"predictions.parquet").set_index("timestamp").sort_index()
            times=ref.loc[b.prediction_start:b.prediction_end]
            subset=train[train.fold_id==b.fold_id].sort_index()
            require(b.fit_end<b.internal_val_start<=b.internal_val_end<b.prediction_start and times.split.eq("train").all() and subset.index.equals(times.index) and pred.index.equals(times.index),"residual OOF alignment")
            np.testing.assert_allclose(subset.y_pred_base_raw,pred.y_pred_raw,rtol=0,atol=TOL)
            np.testing.assert_allclose(subset.residual_true,times.y_true-pred.y_pred_raw,rtol=0,atol=TOL)
            require(Path(b.preprocessor_source).is_file() and obj(base/"settings.json")["preflight"]["future_perturbation_max_abs_delta"]==0,"preprocessor/decoder")
            residual.append(dict(**b._asdict(),validation_status="pass"))
    return stack,residual

def validate_target(t):
    ref=reference(t)
    expected=ref[ref.split!="train"]
    f=load(t)
    require(set(zip(f.model_name,f.imputation_id))=={(m,v) for m in MODELS for v in VERSIONS},"config matrix")
    require(f.seed.eq(42).all() and f.observed.eq(True).all() and np.isfinite(f[["y_pred","y_true","y_pred_raw"]]).all().all(),"observations or nonfinite")
    stats=[]; ensembles=[]; configs=[]; mismatch=[]
    imp=Path("outputs/imputation")
    for (m,v),rows in f.groupby(["model_name","imputation_id"]):
        g=rows.set_index("timestamp")
        if not g.index.equals(expected.index):
            for label,idx in [("missing",expected.index.difference(g.index)),("extra",g.index.difference(expected.index)),("duplicate",g.index[g.index.duplicated()])]:
                mismatch.extend(dict(target_pollutant=t,model_name=m,imputation_id=v,timestamp=i,issue=label) for i in idx)
            csv(AUD/f"{t}_timestamp_errors.csv",mismatch)
            raise ValueError(f"{t} {m} {v} timestamp mismatch")
        require(g.split.equals(expected.split) and (g.index-g.forecast_origin==pd.Timedelta(hours=1)).all(),"split or origin")
        def same(a,b):
            np.testing.assert_allclose(a,b,rtol=0,atol=TOL,err_msg=f"{t} {m} {v}")
        same(g.y_true,expected.y_true)
        same(g.error,g.y_true-g.y_pred)
        require(g.imputation_method.eq("Mean" if v=="mean" else "MICE").all(),"method")
        if v in MICE:
            require(g.imputation_seed.eq(42+MICE.index(v)).all(),"seed")
        if v!="ensemble":
            same(g.y_pred,g.y_pred_raw.clip(lower=0))
            if m in MODELS[:2]:
                lag=1 if m==MODELS[0] else 168
                p=imp/("mean_imputed.parquet" if v=="mean" else f"mice_imputed_{v[-2:]}.parquet")
                same(g.y_pred_raw,pd.read_parquet(p,columns=[t.replace("PM2.5","PM2_5")]).iloc[:,0].loc[g.index-pd.Timedelta(hours=lag)])
        else:
            members=f[(f.model_name==m)&f.imputation_id.isin(MICE)]
            avg=members.groupby("timestamp")[["y_pred","y_pred_raw"]].mean()
            for col in avg:
                same(g[col],avg[col])
                ensembles.append(dict(target_pollutant=t,model_name=m,field=col,max_absolute_difference=(g[col]-avg[col]).abs().max(),validation_status="pass"))
        if m=="Informer-LightGBM":
            base=f[(f.model_name=="Informer")&(f.imputation_id==v)].set_index("timestamp")
            same(g.y_pred_base_raw,base.y_pred_raw)
            same(g.y_pred_raw,g.y_pred_base_raw+g.residual_pred)
            same(g.residual_true,g.y_true-g.y_pred_base_raw)
        for split,part in g.groupby("split"):
            stats.append(dict(target_pollutant=t,model_name=m,imputation_id=v,split=split,unit=unit(t),
                imputation_method=g.imputation_method.iloc[0],model_variant=g.model_variant.iloc[0],experiment_id=g.experiment_id.iloc[0],source_side=g.source_side.iloc[0],**score(part)))
    stats=pd.DataFrame(stats)
    ledger=[]
    old=reported(t)
    require(set(map(tuple,old[KEY].values))==set(map(tuple,stats[KEY].values)),"reported configs")
    joined=old.merge(stats,on=KEY,suffixes=("_old","_new"),validate="many_to_one")
    for metric in ["mae","rmse","r2","n","mse"]:
        for _,r in joined.iterrows():
            # MSE is derived from the published full-precision RMSE when absent.
            original=r["rmse_old"]**2 if metric=="mse" else r[metric+"_old"]
            value=r["mse"] if metric=="mse" else r[metric+"_new"]
            delta=abs(value-original)
            ledger.append(dict(**r[KEY].to_dict(),metric=metric,reported_value=original,recomputed_value=value,
                absolute_difference=delta,relative_difference=delta/abs(original) if original else None,tolerance=TOL,
                validation_status="pass" if delta<=TOL or pd.isna(value) and pd.isna(original) else "fail",source_path=r.metric_source,notes="derived from reported RMSE" if metric=="mse" else ""))
    cache=OUT/"validated"/t
    csv(cache/"metric_reconciliation.csv",ledger)
    require(all(r["validation_status"]=="pass" for r in ledger),"metric reconciliation")
    if t in E4:
        s,r=folds(t,ref)
        csv(cache/"stacking_oof_validation.csv",s)
        csv(cache/"residual_oof_validation.csv",r)
        frozen=obj(partner(t)/"configs/frozen.json")
        require(frozen["target"]==t and frozen["config"]==obj(imp/"run_config.json")["config"],"frozen config")
        for side,cid in [("local",obj(CORE/"freeze.json")["id"]),("partner",frozen["config_id"])]:
            require(f.loc[f.source_side==side,"config_id"].eq(cid).all(),"config identity")
    csv(cache/"ensemble_reconciliation.csv",ensembles)
    csv(cache/"metrics.csv",stats)
    csv(cache/"samples.csv",ref.groupby("split").size().rename("n").reset_index().assign(target_pollutant=t))
    csv(cache/"timestamps.csv",expected.reset_index().assign(target_pollutant=t,forecast_origin=expected.index-pd.Timedelta(hours=1),observed=True))
    cols=["target_pollutant","unit","experiment_id","run_id","model_name","original_model_name","model_variant","imputation_method","imputation_id","split","timestamp","forecast_origin","y_true","y_pred_raw","y_pred","error","observed","seed","imputation_seed","source_side","source_experiment","source_path","config_id","y_pred_base_raw","residual_true","residual_pred"]
    f[cols].to_parquet(cache/"predictions.parquet",index=False)
    print(t,len(f),len(stats),flush=True)

def validate(targets=TARGETS):
    errors=[]
    ledger=AUD/"validation_errors.csv"
    if ledger.exists():
        previous=pd.read_csv(ledger)
        errors.extend(previous[~previous.target_pollutant.isin(targets)].to_dict("records"))
    for t in targets:
        try:
            validate_target(t)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            errors.append(dict(target_pollutant=t,error=str(exc)))
    csv(ledger,pd.DataFrame(errors,columns=["target_pollutant","error"]))
    require(not errors,errors)

