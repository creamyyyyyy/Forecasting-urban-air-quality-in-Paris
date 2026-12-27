"""Serial and resumable core E4 training, smoke and independent acceptance."""
import argparse
import sys
import traceback
from datetime import datetime,timezone
from e4_models import *
from stage2 import threadpool_limits
from core_formal_models import prediction
from src.training.hybrid import residual_features

lock=importlib.import_module("08_core_formal").writer_lock
def now():
    return datetime.now(timezone.utc).isoformat()
def contract(mode):
    hand=read(ROOT/"outputs/stage8_core/handoff.json")
    finals=read(ROOT/"outputs/stage8_final/delivery.json")["files"]
    hybrid.verify(finals)
    required=[PM/"preparation/freeze.json",ROOT/"data/processed/hourly_cleaned.csv",ROOT/"data/processed/observed_mask.csv",ROOT/"configs/core.yaml",*sorted((ROOT/"data/raw").glob("*"))]
    for v in VERSIONS:
        required.extend([imputed_file(v),FEAT/v/"input_scaler.joblib",*[foldprep(v,t) for t in TASKS[1:4]]])
    for p in required:
        assert digest(p)==hand["files"][rel(p)],p
    source_files=[ROOT/"scripts/e4_models.py",ROOT/"scripts/13_stage8_5_e4.py",ROOT/"scripts/06_train_informer.py",ROOT/"scripts/07_train_hybrid.py",ROOT/"src/data/features.py",ROOT/"src/data/imputation.py",ROOT/"src/models/informer.py",*sorted((ROOT/"src/models/informer2020").glob("*.py"))]
    inputs=hybrid.hashes(required)
    data=dict(mode=mode,models=FROZEN["settings"],residual=FROZEN["residual_params"],targets=TARGETS,units=UNITS,seeds=[42,43,44,45,46],torch=str(torch.__version__),lightgbm=lightgbm.__version__,input_sha256=inputs,code_sha256=hybrid.hashes(source_files),pm_core_handoff_sha256=digest(ROOT/"outputs/stage8_core/handoff.json"),pm_final_delivery_sha256=digest(ROOT/"outputs/stage8_final/delivery.json"))
    data["id"]=key(data)
    return data
def prepared(out,mode):
    cfg=contract(mode)
    path=out/"freeze.json"
    if path.exists():
        require(read(path)==cfg,"E4 freeze changed; inspect before training")
    else:
        save_json(path,cfg)
    targets=TARGETS if mode=="full" else ["NO"]
    versions=VERSIONS if mode=="full" else ["mean"]
    matrix=[dict(target_pollutant=t,imputation_id=v,task=task,config_id=cfg["id"]) for t in targets for v in versions for task in TASKS]
    csv(out/"task_list.csv",pd.DataFrame(matrix))
    d=raw()
    obs=masks()
    require(obs.index.equals(d.index),"observation grid")
    for v in versions:
        filled=pd.read_parquet(imputed_file(v))
        require(filled.index.equals(d.index) and list(filled)==list(obs) and np.isfinite(filled).all().all(),"imputation grid")
        for t in targets:
            np.testing.assert_array_equal(filled.loc[obs[t],t],d.loc[obs[t],t])
    stamps=pd.concat([labels(d,t).assign(target_pollutant=t,unit=UNITS[t]).reset_index() for t in targets])
    csv(out/"results/evaluation_timestamps.csv",stamps)
    csv(out/"results/sample_counts.csv",stamps.groupby(["target_pollutant","unit","split"]).size().rename("n").reset_index())
    return cfg,matrix
def validate_task(out,row,cfg):
    t,v,task=[row[k] for k in ["target_pollutant","imputation_id","task"]]
    folder=taskdir(out,t,v,task)
    stamp=read(folder/"done.json")
    require(all(stamp[k]==row[k] for k in row),"wrong completion record")
    hybrid.verify(stamp["files"])
    if task=="a3":
        require(stamp["dependency_hashes"]==hybrid.hashes([taskdir(out,t,v,n)/"done.json" for n in TASKS[:-1]]),"stale A3 dependencies")
    data=pd.read_parquet(folder/"predictions.parquet").set_index("timestamp")
    expected=labels(raw(),t)
    if task.startswith("fold"):
        s=read(folder/"settings.json")
        assert pd.Timestamp(s["fit_end"])<pd.Timestamp(s["internal_val_start"])<=pd.Timestamp(s["internal_val_end"])<pd.Timestamp(s["prediction_start"])
        expected=expected.loc[s["prediction_start"]:s["prediction_end"]]
        assert data.split.eq("oof").all()
        if cfg["mode"]=="smoke": expected=expected.iloc[:48]
    else:
        expected=expected[expected.split!="train"]
        if cfg["mode"]=="smoke": expected=pd.concat([expected[expected.split=="validation"].iloc[:32],expected[expected.split=="test"].iloc[:48]])
        assert data.split.equals(expected.split)
    assert data.index.equals(expected.index) and data.forecast_origin.equals(expected.forecast_origin) and data.index.is_unique
    np.testing.assert_array_equal(data.y_true,expected.y_true)
    require(data.config_id.eq(cfg["id"]).all() and data.target_pollutant.eq(t).all() and data.imputation_id.eq(v).all() and data["mode"].eq(cfg["mode"]).all() and data.observed.all(),"task identity")
    assert np.isfinite(data[["y_true","y_pred","y_pred_raw","y_pred_base_raw"]]).all().all()
    np.testing.assert_array_equal(data.y_pred,data.y_pred_raw.clip(lower=0))
    np.testing.assert_array_equal(data.residual_true,data.y_true-data.y_pred_base_raw)
    if task=="a3":
        independent=pd.read_parquet(taskdir(out,t,v,"base")/"predictions.parquet").set_index("timestamp")
        np.testing.assert_array_equal(data.y_pred_base_raw,independent.loc[data.index,"y_pred_raw"])
        np.testing.assert_array_equal(data.y_pred_raw,data.y_pred_base_raw+data.residual_pred)
    return stamp
def execute(out,row,cfg):
    t,v,task=[row[k] for k in ["target_pollutant","imputation_id","task"]]
    dest=taskdir(out,t,v,task)
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/"done.json").exists():
        return validate_task(out,row,cfg)
    save_json(dest/"state.json",dict(**row,status="running",pid=os.getpid(),started=now()))
    start=perf_counter()
    dep={}
    try:
        if task=="a3":
            dep=hybrid.hashes([taskdir(out,t,v,n)/"done.json" for n in TASKS[:-1]])
            result=residual(out,t,v,cfg)
        else:
            result=network(out,t,v,task,cfg)
        pred=pd.read_parquet(dest/"predictions.parquet")
        csv(dest/"metrics.csv",pd.DataFrame([dict(split=s,**scores(g.y_true,g.y_pred)) for s,g in pred.groupby("split")]))
        paths=[p for p in dest.iterdir() if p.is_file() and p.name not in ["done.json","state.json"]]
        rec=dict(**row,**result,elapsed_sec=perf_counter()-start,finished=now(),dependency_hashes=dep,files=hybrid.hashes(paths))
        save_json(dest/"done.json",rec)
        validate_task(out,row,cfg)
    except Exception:
        save_json(dest/"state.json",dict(**row,status="failed",error=traceback.format_exc(),time=now()))
        raise
    save_json(dest/"state.json",dict(**row,status="passed",finished=now()))
    return rec
def progress(out,matrix):
    records=[]
    for row in matrix:
        dest=taskdir(out,row["target_pollutant"],row["imputation_id"],row["task"])
        r=read(dest/"state.json") if (dest/"state.json").exists() else {"status":"pending"}
        records.append(dict(row,status=r["status"]))
    csv(out/"progress.csv",pd.DataFrame(records))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["smoke","run","validate","status"])
    ap.add_argument("--target",choices=TARGETS)
    ap.add_argument("--version",choices=VERSIONS)
    args=ap.parse_args()
    mode="smoke" if args.action=="smoke" else "full"
    out=E4/("smoke" if mode=="smoke" else "core")
    if args.action=="status":
        print(pd.read_csv(out/"progress.csv").groupby(["target_pollutant","status"]).size()); return
    with lock(out),threadpool_limits(limits=4):
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        if mode=="full" and args.action=="run":
            smoke=read(E4/"smoke/audit.json")
            require(smoke["status"]=="passed" and smoke["engine"]==digest(ROOT/"scripts/e4_models.py"),"run smoke first")
        cfg,matrix=prepared(out,mode)
        if args.action=="validate":
            for row in matrix: validate_task(out,row,cfg)
            from e4_delivery import deliver
            deliver(out,matrix,cfg)
            return
        progress(out,matrix)
        save_json(out/"process.json",dict(pid=os.getpid(),started=now(),command=sys.argv,python=sys.executable,log_path=rel(out/"training.log")))
        for row in matrix:
            if args.target and args.target!=row["target_pollutant"] or args.version and args.version!=row["imputation_id"]: continue
            print(now(),row,flush=True)
            try: execute(out,row,cfg)
            finally: progress(out,matrix)
        if mode=="smoke":
            before=hybrid.hashes([taskdir(out,"NO","mean",n)/"done.json" for n in TASKS])
            for r in matrix: execute(out,r,cfg)
            hybrid.verify(before)
            save_json(out/"audit.json",dict(status="passed",engine=digest(ROOT/"scripts/e4_models.py"),tasks=len(matrix),resume="verified cached tasks"))
        elif not args.target and not args.version:
            from e4_delivery import deliver
            deliver(out,matrix,cfg)
if __name__=="__main__":
    main()

