"""Stage 8.1: read-only replay of the formal core endpoint and independent metric audit."""
from pathlib import Path
import math
from time import perf_counter

from core_formal_inputs import (CFG, FEAT, OUT, ROOT, VERSIONS, base, csv, digest, hybrid, inspect, key,
                                np, pd, raw_frame, read, rel, require, tasks, torch, yaml)
from core_formal_models import completed, directory, read_predictions
from src.data.features import calendar, tree_features, windows
from src.models.informer import Informer, InformerConfig
from src.training.hybrid import residual_features
from stage2 import joblib, save_json, threadpool_limits

DEST=ROOT/"outputs/stage8_core"
SPLITS=("validation","test")
METRICS=("mae","rmse","r2")


def close(a,b,atol=1e-10):
    np.testing.assert_allclose(a,b,rtol=0,atol=atol,equal_nan=False)


def measure(truth,pred):
    y=np.asarray(truth,dtype="float64")
    p=np.asarray(pred,dtype="float64")
    require(len(y)>1 and np.isfinite(y).all() and np.isfinite(p).all(),"Invalid metric input")
    error=y-p
    sse=math.fsum(error**2)
    return dict(mae=math.fsum(abs(error))/len(y),rmse=math.sqrt(sse/len(y)),
                r2=1-sse/math.fsum((y-math.fsum(y)/len(y))**2))


def one_path(receipt,name):
    (p,)=[ROOT/p for p in receipt["files"] if Path(p).name==name]
    return p


def replay(weights,settings,arrays,ids,ys):
    ck=torch.load(weights,weights_only=True,map_location="cpu")
    require(ck["model_config"]==settings["model"],str(weights))
    model=Informer(InformerConfig(**ck["model_config"]))
    model.load_state_dict(ck["model"],strict=True)
    return hybrid.original_scale(model,arrays,ids,ys,settings["model_seed"])


def fold_replay(v,i,receipt,settings,raw,samples,expected,cfg):
    folder=directory(v,f"fold{i}")/f"fold_{i}"
    require(read(folder.parent/"settings.json")==settings,"Fold configuration mismatch")
    meta=read(folder/"manifest.json")
    s=meta["summary"]
    for field,plan_field in [("fit_start","fit_start"),("fit_end","fit_end"),("internal_val_start","internal_val_start"),
          ("internal_val_end","internal_val_end"),("prediction_start","oof_start"),("prediction_end","oof_end")]:
        require(s[field]==expected[plan_field],"Fold boundaries")
    require(s["fit_end"]<s["internal_val_start"]<=s["internal_val_end"]<s["prediction_start"],"Fold overlap")
    channels=settings["channels"]
    source=raw.loc[s["fit_start"]:s["prediction_end"],channels]
    fit=source.loc[:s["fit_end"]]
    imp,xs,ys=joblib.load(folder/"preprocessors.joblib")
    require(imp.fit_start==fit.index[0] and imp.fit_end==fit.index[-1] and imp.seed==settings["imputation_seed"],"Fold imputer")
    close(imp.means,fit.mean())
    filled=imp.transform(source)
    nobs=fit.PM2_5.count()
    require(xs.n_samples_seen_==len(fit) and ys.n_samples_seen_==nobs,"Fit counts")
    close(xs.data_min_,filled.loc[fit.index].min());close(xs.data_max_,filled.loc[fit.index].max())
    close([ys.data_min_[0],ys.data_max_[0]],[fit.PM2_5.min(),fit.PM2_5.max()])
    sub=samples.loc[s["prediction_start"]:s["prediction_end"]]
    pos=source.index.get_indexer(sub.index)
    require(sub.split.eq("train").all() and (source.index[pos-24]==sub.window_start).all() and
            (source.index[pos-1]==sub.forecast_origin).all(),"OOF feature clock")
    marks=calendar(source.index).to_numpy(np.float32)
    marks[:,4]/=12
    arrays=tuple(torch.from_numpy(a) for a in (windows(xs.transform(filled).astype(np.float32),pos),windows(marks,pos),marks[pos]))
    out=pd.read_parquet(ROOT/meta["predictions"]).set_index("timestamp")
    pd.testing.assert_index_equal(sub.index,out.index)
    require(out.is_observed.all() and out.fold_id.eq(i).all() and out.config_id.eq(cfg).all() and
            out.imputation_id.eq(v).all() and out["mode"].eq("full").all(),"OOF identity")
    close(out.y_true,sub.y_true)
    recalculated=replay(folder/"best.pt",settings,arrays,torch.arange(len(pos)),ys)
    close(out.y_pred_base_raw,recalculated,1e-5)
    close(out.residual_true,sub.y_true-out.y_pred_base_raw)
    tree=tree_features(filled,source.notna(),sub.assign(target_position=pos))
    features=residual_features(tree,out.y_pred_base_raw,channels)
    saved=pd.read_parquet(ROOT/meta["features"])
    pd.testing.assert_frame_equal(features,saved,check_exact=False,atol=1e-9,rtol=1e-12)
    return s,features,out,float(abs(recalculated-out.y_pred_base_raw).max())


def check_rows(f,samples,v,variant,cfg):
    pd.testing.assert_index_equal(f.index,samples.index)
    require(f.index.is_unique and f.index.is_monotonic_increasing and f.is_observed.eq(True).all(),"Prediction keys")
    for col,value in [("mode","full"),("imputation_id",v),("model_variant",variant),("config_id",cfg),("seed",42)]:
        require(f[col].eq(value).all(),f"{v} {variant} {col}")
    np.testing.assert_array_equal(f.split,samples.split)
    np.testing.assert_array_equal(f.forecast_origin,samples.forecast_origin)
    close(f.y_true,samples.y_true)
    if v!="ensemble":
        close(f.y_pred,f.y_pred_raw.clip(lower=0))
    close(f.error,f.y_true-f.y_pred);close(f.abs_error,abs(f.error));close(f.squared_error,f.error**2)


def comparisons(rows,path,frame):
    for r in frame.itertuples():
        ident=(r.imputation_id,r.model_variant,r.split)
        f=rows[ident]
        require(r.n_samples==len(f),f"Metric count {ident}")
        for k,value in measure(f.y_true,f.y_pred).items():
            stored=getattr(r,k)
            yield dict(imputation_id=ident[0],model_variant=ident[1],split=ident[2],metric=k,n=len(f),
                       source=rel(path),stored=stored,recomputed=value,absolute_delta=abs(stored-value))


def audit():
    start=perf_counter()
    torch.set_num_threads(4)
    dest=DEST;dest.mkdir(exist_ok=True,parents=True)
    shared,splits,plan=inspect()
    frozen=read(OUT/"preparation/freeze.json")
    cfg=key(frozen)
    require(shared==read(OUT/"preparation/shared_sha256.json") and frozen["shared_id"]==key(shared),"Shared data mismatch")
    samples=pd.read_parquet(FEAT/"samples.parquet")
    raw=raw_frame()
    eligible=samples[samples.split.ne("train")]
    counts=samples.split.value_counts().to_dict()
    require(counts==dict(train=5467,validation=1355,test=1723),"Effective sample counts")
    expected_tasks=set(tasks())
    for name in ["done.json","state.json","run.log"]:
        found={(p.parent.parent.name,p.parent.name) for p in (OUT/"tasks").glob("*/*/"+name)}
        require(found==expected_tasks,"Incomplete or extra "+name)
    pred={};times=[];checks=[];dispersions=[];hourly=[];changes=[];deltas=[]
    for v in VERSIONS:
        settings=frozen["settings"][v]
        _,arrays,ys,_,_,_=base.audited_inputs(yaml.safe_load(CFG.read_bytes()),CFG,"full",v)
        tree=pd.read_parquet(FEAT/v/"tree.parquet")
        foldsets=[];foldpred=[]
        for t in ["base","fold1","fold2","fold3","a3"]+(["a2"] if v!="mean" else []):
            folder=directory(v,t)
            rec=completed(v,t,cfg)
            require(rec["mode"]=="full" and read(folder/"state.json")["status"]=="completed" and
                    (folder/"run.log").stat().st_size>0 and all("smoke" not in Path(p).parts for p in rec["files"]),"Task provenance")
            row=dict(imputation_id=v,task=t,train_sec=rec["train_sec"],**{s+"_infer_sec":x for s,x in rec["infer_sec"].items()})
            replay_delta=0.
            if t=="base":
                hp=read(one_path(rec,"hyperparameters.json"))
                require(all(hp[k]==a for k,a in settings.items()),"Base hyperparameters")
                weights=one_path(rec,"best.pt")
                summary=read(one_path(rec,"run_summary.json"))
                require(key(hp)==summary["config_id"]==torch.load(weights,weights_only=True)["config_id"],"Base identity")
                last=torch.load(one_path(rec,"last.pt"),weights_only=True)
                require(last["best_epoch"]==summary["best_epoch"] and len(last["history"])==summary["actual_epochs"],"Resume checkpoint")
                f=read_predictions(folder)
                for s in SPLITS:
                    ids=torch.from_numpy(np.flatnonzero(samples.split.eq(s)))
                    estimate=replay(weights,settings,arrays,ids,ys)
                    original=f.loc[samples.index[ids.numpy()],"y_pred_raw"]
                    close(estimate,original,1e-5)
                    replay_delta=max(replay_delta,float(abs(estimate-original).max()))
            elif t.startswith("fold"):
                fid=int(t[-1])
                summary,features,oof,replay_delta=fold_replay(v,fid,rec,settings,raw,samples,plan.iloc[fid-1],cfg)
                foldsets.append(features);foldpred.append(oof)
            else:
                summary={}
                variant=t.upper()
                model=joblib.load(folder/"residual.joblib")
                cols=model.booster_.feature_name()
                params=read(folder/"settings.json")
                require(params["parameters"]==frozen["residual_params"] and all(model.get_params()[k]==val for k,val in
                        frozen["residual_params"].items()) and cols==params["features"],"Residual configuration")
                tr=pd.concat(foldsets)
                require((cols==["y_pred_base_raw"] if t=="a2" else cols==list(tr)),"Residual feature set")
                oo=pd.concat(foldpred)
                pd.testing.assert_index_equal(oo.index,samples.loc[plan.iloc[0].oof_start:plan.iloc[-1].oof_end].index)
                retained=pd.read_parquet(one_path(rec,"residual_training_features.parquet")).set_index("timestamp")
                pd.testing.assert_index_equal(retained.index,oo.index)
                close(retained[cols],tr[cols]);close(retained.residual_true,oo.residual_true)
                close(retained.residual_pred_train,model.predict(tr[cols],validate_features=True))
                importance=pd.read_csv(folder/"tree_importance.csv")
                for kind in ("gain","split"):
                    a=importance[importance.importance_type.eq(kind)].set_index("feature_name").loc[cols]
                    np.testing.assert_allclose(a.importance_value,model.booster_.feature_importance(kind),rtol=1e-12)
                tree_log=pd.read_csv(folder/"tree_history.csv")
                require(tree_log.iteration.tolist()==list(range(1,301)) and np.isfinite(tree_log.train_metric).all(),"Boosting history")
                row["boosting_iterations"]=model.booster_.current_iteration()
                f=read_predictions(folder)
                for s in SPLITS:
                    g=f[f.split.eq(s)]
                    b=pred[(v,"A1",s)].y_pred_raw
                    close(g.y_pred_base_raw,b);close(g.y_pred_base,b)
                    x=residual_features(tree.loc[b.index],b.rename("y_pred_base_raw"),settings["channels"])[cols]
                    estimates=model.predict(x,validate_features=True)
                    close(estimates,g.residual_pred)
                    replay_delta=max(replay_delta,float(abs(estimates-g.residual_pred).max()))
                    close(g.residual_true,g.y_true-b);close(g.y_pred_hybrid_raw,b+estimates)
                    close(g.y_pred_raw,g.y_pred_hybrid_raw);close(g.y_pred,g.y_pred_hybrid)
            if "actual_epochs" in summary:
                hist=pd.read_parquet(one_path(rec,"epoch_history.parquet"))
                require(hist.epoch.tolist()==list(range(1,summary["actual_epochs"]+1)) and
                        hist.learning_rate.eq(settings["lr"]).all() and np.isfinite(hist[["train_loss","val_loss","epoch_time_sec"]]).all().all()
                        and hist.iloc[hist.val_loss.argmin()].epoch==summary["best_epoch"],"Epoch history")
                row.update({k:summary[k] for k in ("actual_epochs","best_epoch","stop_reason")})
            times.append(dict(**row,max_prediction_replay_delta=replay_delta))
            if not t.startswith("fold"):
                variant="A1" if t=="base" else t.upper()
                check_rows(f,eligible,v,variant,cfg)
                for s,g in f.groupby("split"):
                    pred[v,variant,s]=g
                p=folder/"model_metrics.csv"
                checks.extend(comparisons(pred,p,pd.read_csv(p)))
        print("Verified checkpoints, fold preprocessing, features and predictions:",v,flush=True)
    for variant in ("A1","A2","A3"):
        f=pd.read_csv(OUT/"predictions"/f"core_full_ensemble_{variant}.csv",index_col="timestamp",
                      parse_dates=["timestamp","forecast_origin"],float_precision="round_trip")
        check_rows(f,eligible,"ensemble",variant,cfg)
        for s,g in f.groupby("split"):
            parts=[pred[v,variant,s] for v in VERSIONS[1:]]
            for c in ["y_pred","y_pred_raw"]+(["residual_true","residual_pred","y_pred_base_raw","y_pred_hybrid_raw"] if variant!="A1" else []):
                close(g[c],np.stack([p[c] for p in parts]).mean(axis=0))
            pred["ensemble",variant,s]=g
            matrix=np.stack([p.y_pred for p in parts])
            hourly.append(pd.DataFrame(dict(timestamp=g.index,split=s,model_variant=variant,member_count=5,
                minimum=matrix.min(axis=0),maximum=matrix.max(axis=0),mean=matrix.mean(axis=0),sample_sd=matrix.std(axis=0,ddof=1))))
            for metric in METRICS:
                values=np.array([measure(p.y_true,p.y_pred)[metric] for p in parts])
                dispersions.append(dict(model_variant=variant,split=s,metric=metric,n_members=5,minimum=min(values),
                    maximum=max(values),member_mean=values.mean(),sample_sd=values.std(ddof=1),ensemble=measure(g.y_true,g.y_pred)[metric]))
    metrics=[]
    for (v,variant,s),g in pred.items():
        m=measure(g.y_true,g.y_pred)
        ident=dict(imputation_id=v,model_variant=variant,split=s,n=len(g))
        metrics.append(dict(**ident,**m))
        if variant=="A1":
            continue
        b=pred[v,"A1",s]
        prior=measure(b.y_true,b.y_pred)
        diff=abs(b.error)-abs(g.error)
        close(g.base_error,b.error);close(g.hybrid_error,g.error)
        close(g.base_abs_error,abs(b.error));close(g.hybrid_abs_error,abs(g.error));close(diff,g.abs_error_reduction)
        deltas.append(dict(**ident,mae_change_pct=100*(m["mae"]/prior["mae"]-1),rmse_change_pct=100*(m["rmse"]/prior["rmse"]-1),
                           r2_difference=m["r2"]-prior["r2"]))
        changes.append(dict(**ident,improved=int((diff>0).sum()),worsened=int((diff<0).sum()),unchanged=int((diff==0).sum()),
            mean_abs_error_reduction=diff.mean(),median=diff.median(),p05=diff.quantile(.05),p95=diff.quantile(.95),
            base_mae=prior["mae"],hybrid_mae=m["mae"]))
    for name in ("model_metrics","e2_summary","ablation_metrics"):
        p=OUT/"results"/(name+".csv")
        source=pd.read_csv(p)
        required={(v,a,s) for v,a,s in pred if (v!="mean" if name=="ablation_metrics" else a!="A2" and
                   (name=="model_metrics" or v in ("mean","ensemble")))}
        require(len(source)==len(required) and set(zip(source.imputation_id,source.model_variant,source.split))==required,"Coverage "+name)
        checks.extend(comparisons(pred,p,source))
    audit_metrics=pd.DataFrame(checks)
    csv(dest/"metric_reconciliation.csv",audit_metrics)
    require(audit_metrics.absolute_delta.le(1e-10).all(),"See metric_reconciliation.csv for differences")
    m=pd.DataFrame(metrics).sort_values(["imputation_id","model_variant","split"])
    for name,data in [("e2_summary",m[m.imputation_id.isin(["mean","ensemble"]) & m.model_variant.ne("A2")]),
        ("e2_single",m[m.imputation_id.ne("ensemble") & m.model_variant.ne("A2")]),("e3_ablation",m[m.imputation_id.ne("mean")]),
        ("model_timing",pd.DataFrame(times)),("changes_vs_informer",pd.DataFrame(deltas)),("mice_metric_spread",pd.DataFrame(dispersions)),
        ("residual_error_changes",pd.DataFrame(changes)),("evaluation_timestamps",eligible[["split","forecast_origin","y_true"]].reset_index())]:
        csv(dest/(name+".csv"),data)
    pd.concat(hourly).to_parquet(dest/"mice_hourly_spread.parquet",index=False)
    save_json(dest/"audit.json",dict(status="passed",config_id=cfg,shared_id=key(shared),counts=counts,
        n_tasks=len(times),n_metric_comparisons=len(checks),max_metric_difference=float(audit_metrics.absolute_delta.max()),
        max_prediction_replay_difference=max(x["max_prediction_replay_delta"] for x in times),elapsed_sec=perf_counter()-start))


if __name__=="__main__":
    with threadpool_limits(limits=4):
        audit()
