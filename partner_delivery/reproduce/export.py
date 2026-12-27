"""Export formal single-version and timestamp-aligned ensemble scores and supporting tables."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

vis=out/"visualization_data"
metrics=[]; predictions=[]; runs=[]; fold_rows=[]; oof_parts=[]; fold_scores=[]
importance=[]; tree_hist=[]; epochs=[]; fit_log=[]; group_rows=[]; peaks=[]; examples=[]
metric_cols=["target","experiment_id","model_name","imputation_method","imputation_id","split","lookback","horizon","seed",
             "n_samples","mae","rmse","r2","train_time_sec","inference_time_sec","config_id"]
pred_cols=["target","timestamp","forecast_origin","y_true","y_pred_raw","y_pred","y_pred_base","residual_true","residual_pred",
           "error","abs_error","is_observed","model_name","imputation_method","imputation_id","seed","split",
           "experiment_id","config_id","run_id","fold_id","imputation_seed","mode","squared_error"]

def full_precision_csv(path):
    return pd.read_csv(path,float_precision="round_trip")

def write_table(relpath,frame):
    p=vis/relpath
    if p.suffix==".parquet":
        publish(p,lambda f:frame.to_parquet(f,index=False))
    else:
        csv_out(p,frame)

def verify_stamp(folder):
    rec=read(folder/"complete.json")
    assert rec["config_id"]==config_id and all(sha(folder/f)==v for f,v in rec["files"].items()), folder
    return rec

def check_pred(frame,model,name):
    ids=sample[sample.split.isin(splits)]
    assert frame.index.is_unique and frame.index.equals(ids.index)
    assert frame.y_true.equals(ids.y_true) and frame.forecast_origin.equals(ids.forecast_origin) and frame.split.equals(ids.split)
    assert frame.is_observed.all() and frame.model_name.eq(model).all() and frame.imputation_id.eq(name).all()
    assert frame[["y_pred_base","residual_true","residual_pred"]].isna().all().all()
    assert (frame.y_pred>=0).all() and np.isfinite(frame[["y_true","y_pred","y_pred_raw"]]).all().all()
    if name!="ensemble": np.testing.assert_array_equal(frame.y_pred,np.maximum(frame.y_pred_raw,0))
    np.testing.assert_array_equal(frame.error,frame.y_true-frame.y_pred)
    np.testing.assert_array_equal(frame.abs_error,abs(frame.error))

def keep_preds(model,name,frame,fit_time,infer_times):
    check_pred(frame,model,name)
    # Widen single-precision neural forecasts before decimal serialization so a
    # float64 CSV reader restores exactly the same value as the binary checkpoint.
    p=frame.astype({"y_pred_raw":"float64","y_pred":"float64"}).assign(squared_error=frame.error**2).reset_index()[pred_cols]
    csv_out(out/"predictions"/(exp_id(name,model)+".csv"),p)
    predictions.append(p)
    for split,g in frame.groupby("split"):
        m=scores(g.y_true,g.y_pred)
        metrics.append(dict(**seed_tags(name,model),split=split,fold_id=None,lookback=168 if model=="Seasonal Persistence" else 24,
             horizon=1,n_samples=m["n"],mae=m["mae"],rmse=m["rmse"],r2=m["r2"],train_time_sec=fit_time,
             inference_time_sec=infer_times[split],unit=unit))

def tree_info(est,name,model,stage,fold=None,base_model=None):
    family=base_model or model
    cols=est.feature_names_in_
    if family in ("GBM","RF"):
        types={"impurity":est.feature_importances_}
    else:
        types={t:est.booster_.feature_importance(importance_type=t) for t in ("gain","split")}
    for t,values in types.items():
        ranks=pd.Series(values).rank(method="min",ascending=False).astype(int)
        importance.append(pd.DataFrame(dict(**seed_tags(name,model),model=family,base_model=base_model,stage=stage,
                   fold_id=fold,split="train",feature_name=cols,importance_type=t,importance_value=values,rank=ranks)))
    if family=="RF":
        return dict(actual_trees=len(est.estimators_),mean_tree_depth=float(np.mean([e.tree_.max_depth for e in est.estimators_])))
    return dict(actual_trees=est.n_estimators_ if family=="GBM" else est.booster_.current_iteration())

def collect_model(name,model):
    folder=out/"checkpoints"/name/model.replace(" ","_")
    rec=verify_stamp(folder)
    pred=pd.read_parquet(folder/"predictions.parquet")
    fit=rec["train_time_sec"]+rec["reused_training_sec"]
    infer={s:rec["inference_time_sec"][s]+rec["reused_inference_sec"][s] for s in splits}
    keep_preds(model,name,pred,fit,infer)
    extra={}
    if (folder/"epochs.csv").is_file():
        epochs.append(full_precision_csv(folder/"epochs.csv"))
    if (folder/"model.joblib").is_file():
        extra=tree_info(joblib.load(folder/"model.joblib"),name,model,"final")
    if (folder/"tree_history.csv").is_file():
        tree_hist.append(full_precision_csv(folder/"tree_history.csv"))
    scalars={k:v for k,v in rec.items() if k not in ("keys","files","inference_time_sec","reused_inference_time_sec","reused_inference_sec","input_shape","config_id")}
    runs.append(dict(**seed_tags(name,model),**scalars,**extra,fold_id=None,split="train",device="cpu",threads=4,
                config_file="configs/frozen.json",inclusive_train_sec=fit,inference_time_sec=sum(infer.values()),
                validation_inference_sec=infer["validation"],test_inference_sec=infer.get("test"),
                includes_preprocessing=(model=="Stacking"),hardware=hardware["processor"]))
    return pred,fit,infer

def ensemble(model,versions_out):
    draws=[versions_out[n] for n in versions if n!="mean"]
    assert len(draws)==5
    reference=draws[0][0]
    for p,_,_ in draws:
        pd.testing.assert_frame_equal(p[["y_true","forecast_origin","split"]],reference[["y_true","forecast_origin","split"]])
    parts=[]; times={}
    for split in splits:
        t=perf_counter()
        idx=reference.index[reference.split==split]
        yraw=np.column_stack([p.loc[idx,"y_pred_raw"] for p,_,_ in draws]).mean(axis=1,dtype=np.float64)
        clipped=np.column_stack([p.loc[idx,"y_pred"] for p,_,_ in draws]).mean(axis=1,dtype=np.float64)
        times[split]=sum(infer[split] for _,_,infer in draws)+perf_counter()-t
        f=reference.loc[idx].copy()
        f["y_pred_raw"]=yraw; f["y_pred"]=clipped
        f["error"]=f.y_true-f.y_pred; f["abs_error"]=abs(f.error)
        parts.append(f.assign(**seed_tags("ensemble",model)))
    keep_preds(model,"ensemble",pd.concat(parts),sum(fit for _,fit,_ in draws),times)

def collect_oof():
    for name in versions:
        all_index=[]
        for i in (1,2,3):
            folder=out/"checkpoints"/name/f"fold_{i}"
            prep=verify_stamp(folder/"preprocess")
            fold_meta={k:prep[k] for k in ["fold_id","fit_start","fit_end","preprocessor_fit_cutoff","prediction_start","prediction_end","n_train","n_oof_valid"]}
            tags=seed_tags(name,"Stacking")
            fold_rows.append(dict(**tags,**fold_meta,split="train",internal_val_start=None,internal_val_end=None,best_epoch=None))
            fit_log.append(dict(**tags,**fold_meta,split="train",actual_iter=prep["iterations"],imputer_fit_sec=prep["imputer_fit_sec"],
                            fit_and_features_sec=prep["preprocessing_time_sec"],imputer_file=rel(folder/"preprocess/imputer.joblib")))
            for b in ("RF","GBM"):
                r=verify_stamp(folder/b)
                f=pd.read_parquet(folder/b/"oof.parquet")
                assert f.index.is_unique and pd.Timestamp(r["preprocessor_fit_cutoff"])<f.index.min() and f.y_true.equals(sample.loc[f.index,"y_true"])
                assert f.split.eq("train").all() and f.fold_id.eq(i).all()
                if b=="RF": all_index.extend(f.index)
                oof_parts.append(f.reset_index())
                fold_scores.append(dict(**tags,fold_id=i,split="train",base_model=b,**scores(f.y_true,f.y_pred_base_raw),unit=unit))
                extra=tree_info(joblib.load(folder/b/"model.joblib"),name,"Stacking","OOF",i,b)
                runs.append(dict(**tags,**fold_meta,**extra,stage="OOF",base_model=b,split="train",device="cpu",threads=4,hardware=hardware["processor"],
                     train_started_at=r["train_started_at"],train_finished_at=r["train_finished_at"],train_time_sec=r["train_time_sec"],
                     inclusive_train_sec=r["train_time_sec"],inference_time_sec=r["oof_inference_sec"],includes_preprocessing=False,
                     model_file=r["model_file"],config_file="configs/frozen.json"))
                if (folder/b/"tree_history.csv").exists(): tree_hist.append(full_precision_csv(folder/b/"tree_history.csv"))
        expected=sample[(sample.split=="train") & (sample.target_position>=ic["fit_rows"]//2)].index
        assert pd.DatetimeIndex(all_index).equals(expected)

def diagnose():
    train_y=obs.loc[obs.split=="train","y_true"].dropna()
    quantiles=train_y.quantile([.25,.50,.75,.90,.95])
    thresholds=dict(Q25=float(quantiles.loc[.25]),Q50=float(quantiles.loc[.5]),Q75=float(quantiles.loc[.75]),
                    P90=float(quantiles.loc[.9]),P95=float(quantiles.loc[.95]))
    json_out(vis/"evaluation/grouping_rules.json",dict(fit_split="train",n_training_observations=len(train_y),target=target,unit=unit,thresholds=thresholds,
       small_group_n_below=30,bins="(-inf,Q25],(Q25,Q50],(Q50,Q75],(Q75,+inf)",peak="y_true >= threshold",
       change="current minus previous exact-hour original truth; missing predecessor = unknown",
       missingness="any missing raw measurement among ten variables during 24 prior hours; common diagnostic grouping for all models",
       windows="first consecutive 24 and 168 observed test hours, first maximum ±12 h within test; UTC offset unresolved"))
    x=obs[ic["columns"]]
    miss=x.isna().any(axis=1).shift(1).rolling(24,min_periods=24).max()
    idx=sample[sample.split.isin(splits)].index
    prev=obs.y_true.shift(1).loc[idx]; diff=obs.y_true.loc[idx]-prev
    group=pd.DataFrame(dict(hour=idx.hour,weekday=idx.dayofweek,month=idx.month,
             concentration=pd.cut(obs.y_true.loc[idx],[-np.inf,*[thresholds[k] for k in ("Q25","Q50","Q75")],np.inf],
                                    labels=["≤Q25","Q25–Q50","Q50–Q75",">Q75"]),
             direction=np.select([diff.isna(),diff<0,diff>0],["unknown","down","up"],default="equal"),
             missing_input=np.where(miss.loc[idx]>0,"yes","no")),index=idx)
    test=sample[sample.split.eq("test")].y_true
    windows={}
    if len(test):
        segments=(test.index.to_series().diff()!=pd.Timedelta(hours=1)).cumsum()
        for hours in (24,168):
            seg=next((g for _,g in test.groupby(segments) if len(g)>=hours),None)
            if seg is not None: windows[f"first_{hours}h"]=seg.index[:hours]
        peak=test.idxmax(); windows["highest_observed_target"]=test.loc[peak-pd.Timedelta(hours=12):peak+pd.Timedelta(hours=12)].index
    for p in predictions:
        p=p.set_index("timestamp")
        tags=seed_tags(p.imputation_id.iloc[0],p.model_name.iloc[0])
        for split,f in p.groupby("split"):
            keys=group.loc[f.index]
            for k in keys:
                for level,g in f.groupby(keys[k],observed=True):
                    m=scores(g.y_true,g.y_pred)
                    group_rows.append(dict(**tags,split=split,fold_id=None,group_type=k,group_value=str(level),
                                         n=m["n"],small_group=m["n"]<30,mae=m["mae"],rmse=m["rmse"],mean_error=m["mean_error"],unit=unit))
            for label in ("P90","P95"):
                high=f[f.y_true>=thresholds[label]]
                m=scores(high.y_true,high.y_pred)
                peaks.append(dict(**tags,split=split,fold_id=None,threshold_name=label,threshold=thresholds[label],n=m["n"],
                            mae=m["mae"],rmse=m["rmse"],mean_error=m["mean_error"],underestimated_fraction=(high.error>0).mean(),unit=unit))
        for key,ix in windows.items(): examples.append(p.loc[ix].assign(window=key,post_hoc_peak=key=="highest_observed_target").reset_index())
    for relpath,df in [("evaluation/error_groups.csv",pd.DataFrame(group_rows)),("evaluation/peak_diagnostics.csv",pd.DataFrame(peaks))]:
        write_table(relpath,df)
    if examples: write_table("evaluation/example_windows.csv",pd.concat(examples,ignore_index=True))
    return thresholds

def main():
    start=perf_counter()
    assert read(out/"configs/frozen.json")["config_id"]==config_id
    input_snapshot()
    for model in model_names:
        d={n:collect_model(n,model) for n in versions}
        if not args.smoke: ensemble(model,d)
    collect_oof()
    for path,df in [
        ("oof/fold_boundaries.csv",pd.DataFrame(fold_rows)),("oof/predictions.parquet",pd.concat(oof_parts,ignore_index=True)),
        ("oof/fold_metrics.csv",pd.DataFrame(fold_scores)),("imputation/fold_fit_log.csv",pd.DataFrame(fit_log)),
        ("training/run_summary.csv",pd.DataFrame(runs)),("training/epoch_history.csv",pd.concat(epochs,ignore_index=True)),
        ("training/tree_history.csv",pd.concat(tree_hist,ignore_index=True)),("interpretability/tree_importance.csv",pd.concat(importance,ignore_index=True)),
        ("evaluation/all_predictions.parquet",pd.concat(predictions,ignore_index=True))]:
        write_table(path,df)
    json_out(vis/"training/hyperparameters.json",read(out/"configs/frozen.json"))
    metrics_frame=pd.DataFrame(metrics)[metric_cols+["run_id","fold_id","imputation_seed","mode","unit"]]
    assert not metrics_frame.duplicated(["experiment_id","split"]).any()
    csv_out(out/"results/model_metrics.csv",metrics_frame)
    write_table("evaluation/model_metrics.csv",metrics_frame)
    main_rows=metrics_frame[metrics_frame.imputation_id.isin(["mean","ensemble"])]
    csv_out(out/"results/main_comparison.csv",main_rows)
    if not args.smoke:
        deltas=[]
        for (model,split),both in main_rows.groupby(["model_name","split"]):
            rows=both.set_index("imputation_id")
            old,new=rows.loc["mean"],rows.loc["ensemble"]
            change=lambda k:(old[k]-new[k])/old[k] if old[k] else np.nan
            deltas.append(dict(run_id=new.run_id,experiment_id=new.experiment_id,reference_experiment_id=old.experiment_id,model_name=model,
                imputation_method="MICE",imputation_id="ensemble",seed=42,fold_id=None,config_id=config_id,mode=mode,split=split,
                mae_reduction_fraction=change("mae"),rmse_reduction_fraction=change("rmse"),r2_change=new.r2-old.r2,
                mae_change=new.mae-old.mae,rmse_change=new.rmse-old.rmse))
        write_table("evaluation/comparison_deltas.csv",pd.DataFrame(deltas))
    thresh=diagnose()
    json_out(out/"logs/export_summary.json",dict(generated_utc=now(),metric_rows=len(metrics_frame),prediction_rows=sum(map(len,predictions)),
              configs=len(predictions),folds=len(fold_rows),oof_rows=sum(map(len,oof_parts)),thresholds=thresh,elapsed_sec=perf_counter()-start))
    log("export_complete",metric_rows=len(metrics_frame),prediction_rows=sum(map(len,predictions)))

if __name__=="__main__":
    with threadpool_limits(limits=4): main()
