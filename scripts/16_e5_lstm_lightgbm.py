"""E5 preflight and isolated/resumable three-fold LSTM–LightGBM training."""
import argparse
import os
from pathlib import Path
from time import perf_counter

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "4"

import msvcrt
from contextlib import contextmanager
from e5_preflight import (AUD, OUT, ROOT, TARGETS, VERSIONS, POLICY, FROZEN, UNITS,
                          SUPPORTED_TARGETS, a3, aligned, base_prediction, baselines, calendar,
                          csv, digest, fingerprint, fold_source, frame, joblib, key, lightgbm,
                          np, official, pd, preflight, read, rel, require, sample, save_json,
                          torch, treefile, windows)
from e4_models import pq, residual_inputs
from src.evaluation.retention import scores
from stage2 import publish
from sklearn.preprocessing import MinMaxScaler


@contextmanager
def writer(dest):
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/".writer.lock").open("a+b") as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def check_freeze():
    audit=read(AUD/"preflight_audit.json")
    identity=digest(OUT/"freeze.json")
    require(audit["passed"] and identity==audit["freeze_sha256"],"Preflight required")
    for p,h in read(OUT/"freeze.json")["inputs"].items():
        require(fingerprint(ROOT/p)==h,f"Frozen input changed: {p}")
    return identity


def verified(dest,identity):
    manifest=read(dest/"done.json")
    require(manifest["identity"]==identity,"Task configuration or dependency changed")
    for name,sha in manifest["files"].items():
        require(digest(dest/name)==sha,f"Invalid task output: {dest/name}")
    return manifest


def train_fold(dest,t,v,i):
    meta,prep,feat=fold_source(t,v,i)
    imp,xscale,_=joblib.load(prep)
    channels=FROZEN["settings"][v]["channels"]
    source=frame().loc[:meta["prediction_end"],channels]
    filled=imp.transform(source)
    historical=filled.loc[meta["fit_start"]:meta["fit_end"]]
    np.testing.assert_allclose(xscale.data_min_,historical.min())
    np.testing.assert_allclose(xscale.data_max_,historical.max())
    yfit=source.loc[historical.index,SUPPORTED_TARGETS[t]].dropna().to_frame("y_true")
    yscale=MinMaxScaler().fit(yfit)
    rows=sample(t).loc[:meta["prediction_end"]]
    pos=rows.target_position.to_numpy()
    x=baselines.sequence_input(windows(xscale.transform(filled).astype(np.float32),pos),
           windows(calendar(source.index).to_numpy(np.float32),pos),windows(source.isna().to_numpy(),pos))
    y=yscale.transform(rows[["y_true"]]).astype(np.float32)
    indices=[rows.index.slice_indexer(meta[start],meta[end]) for start,end in
             [("fit_start","fit_end"),("internal_val_start","internal_val_end"),("prediction_start","prediction_end")]]
    train,validation,oof=indices
    start=perf_counter()
    model,best,history=baselines.train_lstm(x,y,train,validation,POLICY)
    train_sec=perf_counter()-start
    publish(dest/"best.pt",lambda p:torch.save(dict(state_dict=model.state_dict(),channels=x.shape[2],best_epoch=best),p))
    publish(dest/"scalers.joblib",lambda p:joblib.dump((xscale,yscale),p))
    csv(dest/"epoch_history.csv",pd.DataFrame(history))
    start=perf_counter()
    raw=yscale.inverse_transform(baselines.predict_lstm(model,x[oof])).ravel().astype(float)
    infer_sec=perf_counter()-start
    result=rows.iloc[oof][["forecast_origin","y_true"]].assign(base_pred_raw=raw,fold_id=i,observed_flag=True)
    result["residual_true"]=result.y_true-result.base_pred_raw
    pq(dest/"oof.parquet",result,index=True)
    grid=source.loc[meta["prediction_start"]:meta["prediction_end"],SUPPORTED_TARGETS[t]].notna()
    pq(dest/"observed_mask.parquet",grid.to_frame("observed_flag"),index=True)
    return dict(train_sec=train_sec,infer_sec=infer_sec,best_epoch=best,policy=POLICY,
                bounds={k:meta[k] for k in ("fit_start","fit_end","internal_val_start","internal_val_end","prediction_start","prediction_end")},
                source_preprocessor=rel(prep),source_features=rel(feat),n_train=len(x[train]),n_oof=len(result))


def train_residual(dest,t,v):
    features=[]
    tables=[]
    channels=FROZEN["settings"][v]["channels"]
    for i in (1,2,3):
        pred=pd.read_parquet(dest.parent/f"fold{i}/oof.parquet")
        _,_,path=fold_source(t,v,i)
        original=pd.read_parquet(path)
        require(pred.index.equals(original.index),"OOF timestamps")
        x=residual_inputs(original,pred.base_pred_raw,channels,t)
        require(list(x)==list(original),"A3 feature order")
        features.append(x)
        tables.append(pred)
    x=pd.concat(features,verify_integrity=True)
    oof=pd.concat(tables,verify_integrity=True)
    np.testing.assert_array_equal(oof.residual_true,oof.y_true-oof.base_pred_raw)
    cfg=read(a3(t,v,"a3")/"settings.json")
    require(list(x)==cfg["features"],"A3 ordered schema")
    model=lightgbm.LGBMRegressor(**cfg["parameters"],verbosity=-1)
    curves={}
    start=perf_counter()
    model.fit(x,oof.residual_true,eval_set=[(x,oof.residual_true)],eval_names=["oof_train"],
              eval_metric="l1",callbacks=[lightgbm.record_evaluation(curves)])
    train_sec=perf_counter()-start
    publish(dest/"residual.joblib",lambda p:joblib.dump(model,p))
    pq(dest/"residual_training.parquet",x.assign(y_true=oof.y_true,residual_true=oof.residual_true,
          residual_pred_in_sample=model.predict(x,validate_features=True),fold_id=oof.fold_id),index=True)
    csv(dest/"tree_history.csv",pd.DataFrame(curves["oof_train"]).rename_axis("iteration_zero_based").reset_index())
    csv(dest/"tree_importance.csv",pd.concat([pd.DataFrame(dict(feature_name=x.columns,importance_type=k,
            importance_value=model.booster_.feature_importance(k))) for k in ["gain","split"]]))
    base=base_prediction(t,v)
    tree=pd.read_parquet(treefile(t,v))
    output=[]
    elapsed={}
    metrics=[]
    persist=official(t,v,"Persistence")
    aligned(base,persist)
    for split,g in base.groupby("split",sort=False):
        start=perf_counter()
        m=residual_inputs(tree.loc[g.index],g.y_pred_raw,channels,t)
        delta=model.predict(m,validate_features=True)
        elapsed[split]=perf_counter()-start
        f=g[["y_true","forecast_origin","split"]].assign(observed_flag=True,base_pred_raw=g.y_pred_raw,
            base_pred=g.y_pred,residual_true=g.y_true-g.y_pred_raw,residual_pred=delta,y_pred_raw=g.y_pred_raw+delta)
        f=f.assign(y_pred=f.y_pred_raw.clip(lower=0))
        f=f.assign(error=f.y_true-f.y_pred,experiment_id=f"E5_{t}_{v}",target_pollutant=t,
                   unit=UNITS[t],model_name="LSTM-LightGBM",model_variant="full_residual",imputation_id=v)
        output.append(f)
        s=scores(f.y_true,f.y_pred)
        metrics.append(dict(**s,split=split,mse=np.mean(f.error**2),
            skill_score=1-s["rmse"]/scores(f.y_true,persist.loc[g.index,"y_pred"])["rmse"]))
    pq(dest/"predictions.parquet",pd.concat(output),index=True)
    csv(dest/"metrics.csv",pd.DataFrame(metrics))
    return dict(train_sec=train_sec,infer_sec=elapsed,parameters=cfg["parameters"],features=list(x),n_fit=len(x))


def task(dest,identity,work,*args):
    with writer(dest):
        if (dest/"done.json").exists():
            verified(dest,identity)
            print("Verified; skipping",rel(dest),flush=True)
            return
        save_json(dest/"status.json",dict(status="running"))
        try:
            result=work(dest,*args)
            files={p.name:digest(p) for p in dest.iterdir() if p.is_file() and p.name!="status.json" and not p.name.startswith(".")}
            save_json(dest/"done.json",dict(identity=identity,files=files,**result))
            save_json(dest/"status.json",dict(status="completed"))
        except Exception as err:
            save_json(dest/"status.json",dict(status="failed",error=repr(err)))
            raise
        print("Completed",rel(dest),flush=True)


def inspect_result(root,t,v,identity):
    stamps=[]
    for i in (1,2,3):
        path=root/f"fold{i}"
        verified(path,key([identity,t,v,i]))
        stamps.append(digest(path/"done.json"))
        rows=pd.read_parquet(path/"oof.parquet")
        observed=pd.read_parquet(path/"observed_mask.parquet").observed_flag
        require(rows.index.equals(observed.index[observed]),"OOF mask")
        np.testing.assert_array_equal(rows.y_true,sample(t).loc[rows.index,"y_true"])
        np.testing.assert_array_equal(rows.residual_true,rows.y_true-rows.base_pred_raw)
    dest=root/"residual"
    verified(dest,key([identity,t,v,stamps]))
    f=pd.read_parquet(dest/"predictions.parquet")
    base=base_prediction(t,v)
    aligned(f,base)
    np.testing.assert_array_equal(f.base_pred_raw,base.y_pred_raw)
    np.testing.assert_array_equal(f.residual_true,f.y_true-f.base_pred_raw)
    np.testing.assert_array_equal(f.y_pred_raw,f.base_pred_raw+f.residual_pred)
    np.testing.assert_array_equal(f.y_pred,f.y_pred_raw.clip(lower=0))
    metric=pd.read_csv(dest/"metrics.csv").set_index("split")
    for split,g in f.groupby("split"):
        for k,val in scores(g.y_true,g.y_pred).items():
            np.testing.assert_allclose(val,metric.loc[split,k])
        np.testing.assert_allclose(np.mean((g.y_true-g.y_pred)**2),metric.loc[split,"mse"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["preflight","plan","smoke","run","status","validate"])
    parser.add_argument("--target",choices=TARGETS)
    parser.add_argument("--version",choices=VERSIONS)
    parser.add_argument("--fold",type=int,choices=[1,2,3])
    parser.add_argument("--resume",action="store_true",help="verified completed tasks are always skipped")
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.action=="preflight":
        with writer(AUD):
            try:
                preflight()
            except Exception as err:
                save_json(AUD/"preflight_audit.json",dict(passed=False,error=repr(err)))
                raise
        return
    if args.action=="plan":
        print(pd.read_csv(OUT/"experiment_matrix.csv").to_string(index=False))
        return
    if args.action=="status":
        for name in ["smoke","tasks"]:
            paths=list((OUT/name).glob("*/*/*/status.json"))
            print(name,[(rel(p.parent),read(p)["status"]) for p in paths])
        return
    identity=check_freeze()
    smoke=OUT/"smoke/PM25/mean"
    if args.action=="validate" or args.action=="run":
        inspect_result(smoke,"PM2.5","mean",identity)
    if args.action=="validate" and args.target is None:
        print("Smoke validated")
        return
    if args.action=="smoke":
        require(not any([args.target,args.version,args.fold]),"Smoke is fixed to PM2.5 mean, three folds")
    else:
        require(args.target,"Select a formal target with --target")
    t=args.target or "PM2.5"
    versions=([args.version] if args.version else VERSIONS) if args.action!="smoke" else ["mean"]
    for v in versions:
        root=smoke if args.action=="smoke" else OUT/"tasks"/("PM25" if t=="PM2.5" else t)/v
        if args.action=="validate":
            inspect_result(root,t,v,identity)
            continue
        for i in ([args.fold] if args.fold else [1,2,3]):
            task(root/f"fold{i}",key([identity,t,v,i]),train_fold,t,v,i)
        if not args.fold:
            stamps=[digest(root/f"fold{i}/done.json") for i in (1,2,3)]
            task(root/"residual",key([identity,t,v,stamps]),train_residual,t,v)
            inspect_result(root,t,v,identity)


if __name__=="__main__":
    main()

