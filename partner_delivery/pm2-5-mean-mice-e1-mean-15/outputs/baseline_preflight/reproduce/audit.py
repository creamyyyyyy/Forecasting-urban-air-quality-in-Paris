"""Read an existing Paris PM2.5 project. No training entry point is called."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import unittest
from pathlib import Path
from time import perf_counter

parser = argparse.ArgumentParser()
parser.add_argument("--project", required=True, type=Path)
parser.add_argument("--out", required=True, type=Path)
parser.add_argument("--packages", type=Path, help="Optional isolated, ABI-compatible Python packages")
args = parser.parse_args()
root, out = args.project.resolve(), args.out.resolve()
assert out != root and root not in out.parents
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "4"
sys.path[:0] = [str(p) for p in (args.packages, root/"scripts", root/".stage4-deps", root/"tests") if p]
from stage2 import np, pd, joblib, yaml, pyarrow, threadpool_limits
from src.data import features
from retention_source import data_tables, imputation_tables, feature_tables
import scipy
import sklearn
import lightgbm

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

def check_file(path, expected, source):
    actual = hashes[path.relative_to(root).as_posix()]
    checks.append((path.relative_to(root).as_posix(), source, expected, actual))
    assert actual == expected, (path, source, expected, actual)

def test_readback():
    ids = ["test_stage1_outputs", "test_stage2_outputs.StageTwo.test_main_outputs",
           "test_stage2_outputs.StageTwo.test_all_e1_masks_predictions_and_metrics", "test_stage3_outputs"]
    suite = unittest.TestLoader().loadTestsFromNames(ids)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful(), "Shared read-back regression failed"
    return result.testsRun

def provenance():
    cfg = yaml.safe_load((root/"configs/core.yaml").read_bytes())
    exp = cfg["experiment"]
    assert exp == dict(lookback_hours=24, horizon_hours=1, split_fractions=[.64,.16,.20], model_seed=42,
                       imputation_seeds=list(range(42,47)), oof_folds=3, max_epochs=30, patience=5,
                       device="cpu", max_threads=4, dataloader_workers=0)
    assert cfg["imputation"] == dict(lags=[1,3,6,12,24], max_iter=10, mask_seed=42,
                                      random_fractions=[.05,.1], block_hours=12, block_count=3)
    source = read(root/"outputs/data_audit/source_check.json")
    for rec in source["files"]:
        path = root/"data/raw"/rec["file"]
        check_file(path, rec["sha256"], "data_audit/source_check.json")
        assert hashlib.md5(path.read_bytes()).hexdigest() == cfg["data"]["published_md5"][path.name] == rec["published_md5"]
    assert len(source["files"]) == len(cfg["data"]["published_md5"]) == 4
    before = (root/"configs/core.yaml").read_bytes().split(b"imputation:")[0]
    assert hashlib.sha256(before).hexdigest() == source["config_sha256"]
    for mode in ("full", "smoke"):
        im = root/"outputs/imputation"; ft = root/"outputs/features"
        if mode == "smoke":
            im /= mode; ft /= mode
        ic, fs = read(im/"run_config.json"), read(ft/"summary.json")
        assert ic["config"] == cfg and ic["mode"] == fs["mode"] == mode
        names = {"mean":None, **{f"mice_{i+1:02}": seed for i, seed in enumerate(exp["imputation_seeds"])}}
        if mode == "smoke":
            names = {"mean":None, "mice_01":42}
        assert ic["seeds"] == names and set(fs["versions"]) == set(names)
        paths = [root/"data/processed/hourly_cleaned.csv", root/"data/processed/observed_mask.csv",
                 root/"outputs/data_audit/split_indices.json", root/"configs/core.yaml", root/"scripts/stage2.py",
                 root/"src/data/imputation.py", root/"scripts/03_evaluate_imputation.py"]
        for p in paths:
            check_file(p, ic["sha256"][p.name], f"{mode}/imputation/run_config")
        assert fs["stage2_key"] == key(ic)
        for p in (root/"scripts/04_build_features.py", root/"src/data/features.py", ft/"samples.parquet", im/"observed_mask.parquet"):
            check_file(p, fs["inputs"][p.name], f"{mode}/features/summary")
        assert fs["feature_key"] == key([key(ic), fs["inputs"]])
        cache = im/"checkpoints"/key(ic)
        def cache_files(stamp):
            obj = read(stamp)
            assert obj["key"] == key(ic)
            for f, h in obj["files"].items():
                check_file((cache if f.endswith(".joblib") else im)/f, h, stamp.relative_to(root).as_posix())
        cache_files(cache/"e1.json")
        for name, seed in names.items():
            cache_files(cache/(name+".json"))
            m = read(ft/name/"manifest.json")
            fill = "mean_imputed" if seed is None else name.replace("mice_", "mice_imputed_")
            check_file(im/(fill+".parquet"), m["provenance"]["imputed_sha256"], f"{mode}/{name}/provenance")
            assert m["provenance"]["key"] == fs["feature_key"] and m["provenance"]["seed"] == seed
            for f in ("tree.parquet","sequence.npz","input_scaler.joblib","target_scaler.joblib"):
                check_file(ft/name/f, m["outputs"][f], f"{mode}/features/{name}/manifest")
    bs, ft = root/"outputs/baselines/smoke", root/"outputs/features/smoke"
    bc = read(bs/"run_config.json")
    assert bc["config"] == cfg and bc["mode"] == "smoke" and bc["feature_key"] == fs["feature_key"]
    assert bc["versions"] == names
    rt = bc["runtime"]
    assert (rt["model_seed"],rt["threads"],rt["device"]) == (42,4,"cpu")
    assert rt["lstm"] == dict(hidden_size=64,layers=1,output_dropout=.2,loss="MSE",optimizer="Adam",
                               lr=.001,batch_size=32,max_epochs=30,patience=5,workers=0,selection="minimum validation MSE")
    for name, params in rt["trees"].items():
        assert params["random_state"] == 42
        required = dict(RF=dict(n_estimators=800,min_samples_leaf=8,n_jobs=4),
                        GBM=dict(n_estimators=600,learning_rate=.1,max_depth=3,min_samples_leaf=8))
        for k,v in required.get(name, dict(n_estimators=300,learning_rate=.05,num_leaves=15,max_depth=5,
                                           min_child_samples=20,n_jobs=4,objective="regression")).items():
            assert params[k] == v
    parts = [fs["feature_key"],rt,sha(ft/"sequence_context.npz"),sha(root/"scripts/05_train_baselines.py"),
             sha(root/"src/models/baselines.py"),sha(root/"src/data/features.py")]
    for n in names:
        fm = read(ft/n/"manifest.json")
        k = key(parts+[n,fm["provenance"],fm["outputs"]])
        for i,(left,right) in enumerate([(240,320),(320,400),(400,480)],1):
            assert read(bs/n/f"fold_{i}/manifest.json")["key"] == key([k,i,left,right])
        assert read(bs/n/"manifest.json")["key"] == k
    for f in bs.rglob("manifest.json"):
        for name,h in read(f)["files"].items():
            check_file(f.parent/name,h,f.relative_to(root).as_posix())
    return cfg,bc

class Retention:
    def __init__(self):
        self.root = root
        self.frame = pd.read_csv(root/"data/processed/hourly_cleaned.csv", index_col="timestamp", parse_dates=True)
        ic = read(root/"outputs/imputation/run_config.json")
        self.cols, self.seeds = ic["columns"], ic["seeds"]
        dic = pd.read_csv(root/"outputs/data_audit/column_description.csv")
        self.units = dic.set_index("field").unit_or_format.to_dict()

    def json(self, path):
        return read(self.root/path)

    hash = staticmethod(sha)

    def write(self, name, rows, pk):
        f = pd.DataFrame(rows).copy()
        assert not f.empty and not f.duplicated(pk.split()).any(), (name, pk)
        if "mode" not in f:
            f["mode"] = "smoke" if name.startswith(("training/","oof/","evaluation/","interpretability/")) else "full"
        if "imputation_method" not in f and "method" in f:
            f["imputation_method"] = f.method
        if "run_id" not in f:
            f["run_id"] = "stage4_smoke" if f["mode"].eq("smoke").all() else "shared_stage1_3"
        if "config_id" not in f:
            if name.startswith("features/"):
                f["config_id"] = read(root/"outputs/features/summary.json")["feature_key"]
            elif name.startswith("imputation/"):
                f["config_id"] = read(root/"outputs/features/summary.json")["stage2_key"]
            elif name.startswith("data/"):
                f["config_id"] = read(root/"outputs/data_audit/source_check.json")["config_sha256"]
            else:
                f["config_id"] = sha(root/"configs/core.yaml")
        for c in ("experiment_id","model_name","imputation_method","imputation_id","seed","split","fold_id"):
            if c not in f:
                f[c] = None
        if name.startswith("imputation/") and "imputation_seed" not in f:
            f["imputation_seed"] = f.imputation_id.map(self.seeds)
        path = out/"visualization_data"/name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".parquet":
            f.to_parquet(path, index=False)
        else:
            f.to_csv(path, index=False)
        print(name, len(f), flush=True)

def check_e1(a):
    im = root/"outputs/imputation"
    predictions = pd.read_csv(im/"imputation_predictions.csv")
    metric = pd.read_csv(im/"imputation_metrics.csv")
    assert set(zip(predictions.method,predictions.imputation_id)) == {("Mean","mean"), *(("MICE",v) for v in [*list(a.seeds)[1:],"ensemble"])}
    assert not metric.duplicated(["scenario","variable","method","imputation_id"]).any()
    # Deterministic mask replay in memory; no imputation or experiment execution.
    spec = importlib.util.spec_from_file_location("existing_e1",root/"scripts/03_evaluate_imputation.py")
    e1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1)
    valid = a.frame.loc[a.frame.split=="validation",a.cols]
    masks = {}
    for name, mask in e1.masks(valid,cfg["imputation"]):
        stored = pd.read_parquet(im/("mask_"+name+".parquet"))
        pd.testing.assert_frame_equal(mask,stored)
        masks[name] = int(mask.to_numpy().sum())
    assert set(masks) == set(metric.scenario) and sum(masks.values())*7 == len(predictions)
    return dict(rows=len(predictions),metric_rows=len(metric),masked_cells=masks)

def smoke(a,bc):
    from src.evaluation.retention import scores
    base, ft, im = root/"outputs/baselines/smoke",root/"outputs/features/smoke", root/"outputs/imputation/smoke"
    s = pd.read_parquet(ft/"samples.parquet")
    val = s[s.split=="validation"]
    np.testing.assert_array_equal(val.y_true, a.frame.loc[val.index,"y_true"])
    summary = pd.read_csv(base/"model_metrics.csv")
    assert len(summary)==14 and summary.experiment_id.is_unique
    names = {"Persistence","Seasonal Persistence","RF","GBM","Stacking","LightGBM","LSTM"}
    predictions,metrics,epochs,importance,bounds,oof,tree_history,runs,fold_metrics=[],[],[],[],[],[],[],[],[]
    for n in ["mean","mice_01"]:
        dest = base/n
        meta = read(dest/"manifest.json")
        raw = pd.read_csv(dest/"predictions.csv", parse_dates=["timestamp","forecast_origin"],float_precision="round_trip")
        local = pd.read_csv(dest/"metrics.csv",float_precision="round_trip")
        assert set(local.model_name)==set(raw.model_name)==names and len(local)==7
        pd.testing.assert_frame_equal(local.sort_values("experiment_id").reset_index(drop=True),
                    summary[summary.imputation_id==n].sort_values("experiment_id").reset_index(drop=True))
        tags = dict(imputation_id=n, imputation_method="Mean" if n=="mean" else "MICE",
                    imputation_seed=a.seeds[n],seed=42,config_id=meta["key"])
        tr = pd.read_parquet(ft/n/"tree.parquet").loc[val.index]
        vpath = "mean_imputed.parquet" if n=="mean" else "mice_imputed_01.parquet"
        series = pd.read_parquet(im/vpath).PM2_5
        replay = {label:series.loc[val.index-pd.Timedelta(hours=lag)].to_numpy()
                  for label,lag in [("Persistence",1),("Seasonal Persistence",168)]}
        hist = pd.read_csv(dest/"lstm_epochs.csv")
        assert hist.epoch.tolist()==list(range(1,len(hist)+1)) and meta["best_epoch"]==int(hist.iloc[hist.validation_mse_scaled.argmin()].epoch)
        best = float("inf"); best_epoch = 0
        for r in hist.itertuples():
            better = r.validation_mse_scaled < best
            if better:
                best,best_epoch=r.validation_mse_scaled,r.epoch
            epochs.append(dict(**tags,model_name="LSTM",experiment_id=f"smoke_{n}_LSTM",epoch=r.epoch,
                   train_loss=r.train_mse_scaled,val_loss=r.validation_mse_scaled,epoch_time_sec=r.elapsed_seconds,
                   best_epoch_so_far=best_epoch,is_best=better,early_stop_counter=r.epoch-best_epoch,
                   loss_name="MSE",loss_scale="target MinMax",learning_rate=.001,n_train=meta["fit_samples"],n_val=len(val)))
        for model,file in [("RF","RF"),("GBM","GBM"),("LightGBM","LightGBM"),("Stacking","stack_meta")]:
            est=joblib.load(dest/(file+".joblib"))
            x=tr if model!="Stacking" else pd.DataFrame({k:replay[k] for k in ("RF","GBM")},index=val.index)
            replay[model]=est.predict(x)
            imp = {"impurity":est.feature_importances_} if model in ("RF","GBM") else {
                typ:est.booster_.feature_importance(importance_type=typ) for typ in ("gain","split")}
            for typ, values in imp.items():
                ranks = pd.Series(values).rank(method="min",ascending=False).astype(int)
                for col,value,rank in zip(x.columns,values,ranks):
                    importance.append(dict(**tags,model_name=model,model=model,experiment_id=f"smoke_{n}_{model}",
                        feature_name=col,importance_type=typ,importance_value=value,rank=rank))
            if model=="GBM":
                for i,value in enumerate(est.train_score_,1):
                    tree_history.append(dict(**tags,model_name=model,experiment_id=f"smoke_{n}_{model}",
                          iteration=i,train_metric=value,val_metric=None,metric_name="squared_error",scale="original squared",split="train"))
        scaler=joblib.load(ft/n/"target_scaler.joblib")
        save(out/"logs"/("lstm_input_"+n+".json"),dict(val_positions=np.flatnonzero(s.split=="validation").tolist(),
             scale=scaler.scale_.tolist(),offset=scaler.min_.tolist(),best_epoch=meta["best_epoch"]))
        for label, group in raw.groupby("model_name"):
            g=group.set_index("timestamp")
            row=local.set_index("model_name").loc[label]
            assert g.index.equals(val.index) and g.index.is_unique and g.is_observed.eq(True).all()
            assert g.split.eq("validation").all() and g.seed.eq(42).all() and g.imputation_id.eq(n).all()
            assert g.forecast_origin.equals(val.forecast_origin) and g.experiment_id.eq(row.experiment_id).all()
            assert g[["y_pred_base","residual_true","residual_pred"]].isna().all().all()
            np.testing.assert_allclose(g.y_true,val.y_true)
            np.testing.assert_allclose(g.y_pred, np.maximum(g.y_pred_raw,0),atol=1e-6)
            np.testing.assert_allclose(g.error,g.y_true-g.y_pred, atol=2e-6)
            np.testing.assert_allclose(g.abs_error,abs(g.error), atol=1e-10)
            scores_=scores(val.y_true.to_numpy(),g.y_pred.to_numpy())
            assert (row.n_samples,row.horizon,row.lookback,row.config_id)==(len(val),1,168 if label=="Seasonal Persistence" else 24,meta["key"])
            np.testing.assert_allclose([row.mae,row.rmse,row.r2],[scores_[k] for k in ["mae","rmse","r2"]],atol=1e-7)
            if label!="LSTM":
                np.testing.assert_allclose(g.y_pred_raw,replay[label],rtol=1e-7,atol=1e-6)
            metrics.append(dict(**row.to_dict(),model_name=label,imputation_seed=a.seeds[n],unit="µg/m³"))
            predictions.append(group.assign(config_id=meta["key"],imputation_seed=a.seeds[n],squared_error=group.error**2))
            ck = {"RF":"RF.joblib","GBM":"GBM.joblib","LightGBM":"LightGBM.joblib","Stacking":"stack_meta.joblib","LSTM":"lstm.pt"}.get(label)
            runs.append(dict(**tags,experiment_id=row.experiment_id,model_name=label,stage="final",split="validation",
                 n_train=meta["fit_samples"] if ck else None,n_val=len(val),train_time_sec=row.train_time_sec,
                 inference_time_sec=row.inference_time_sec,fit_start=s.index[s.split=="train"].min() if ck else None,
                 fit_end=s.index[s.split=="train"].max() if ck else None,val_start=val.index.min(),val_end=val.index.max(),
                 epochs=meta["epochs"] if label=="LSTM" else None,best_epoch=meta["best_epoch"] if label=="LSTM" else None,
                 stop_reason=("patience" if len(hist)<30 else "epoch_limit") if label=="LSTM" else None,
                 model_file=(dest/ck).relative_to(root).as_posix() if ck else None,config_file="outputs/baselines/smoke/run_config.json",
                 device="cpu",threads=4,train_started_at=None,train_finished_at=None,
                 includes_preprocessing=label=="Stacking",n_parameters=(4*64*(26+64+2)+65) if label=="LSTM" else None))
        st=pd.read_csv(dest/"stack_oof.csv",parse_dates=["timestamp","fit_last"])
        history=a.frame.loc[series.index[:480],a.cols]
        targets=s[(s.split=="train") & (s.target_position>=240)]
        assert st.timestamp.is_unique and pd.Index(st.timestamp).equals(targets.index) and (st.fit_last<st.timestamp).all()
        np.testing.assert_allclose(st.y_true,targets.y_true)
        for i,(left,right) in enumerate([(240,320),(320,400),(400,480)],1):
            d=dest/f"fold_{i}"; b=read(d/"manifest.json")
            part=pd.read_csv(d/"oof.csv",parse_dates=["timestamp","fit_last"])
            g=st[st.fold==i].reset_index(drop=True); pd.testing.assert_frame_equal(g,part)
            assert b["fit_hours"]==left and b["fit_samples"]==int((s.target_position<left).sum()) and b["predictions"]==len(g)
            model=joblib.load(d/"imputer.joblib")
            assert model.fit_start==history.index[0] and model.fit_end==history.index[left-1] and model.seed==a.seeds[n]
            assert pd.Timestamp(b["block_first"])==history.index[left] and pd.Timestamp(b["block_last"])==history.index[right-1]
            np.testing.assert_allclose(model.means,history.iloc[:left].mean())
            # Replay only the already-trained fold's prediction features in memory.
            block=history.iloc[:right]; filled=model.transform(block)
            fold_s=targets[targets.target_position.between(left,right-1)]
            ftree=features.tree_features(filled,block.notna(),fold_s)
            assert pd.Index(g.timestamp).equals(fold_s.index)
            bounds.append(dict(**tags,model_name="Stacking",experiment_id=f"smoke_{n}_Stacking",fold_id=i,split="train",
                   fold_config_id=b["key"],
                   fit_start=model.fit_start,fit_end=model.fit_end,preprocessor_fit_cutoff=model.fit_end,
                   prediction_start=b["block_first"],prediction_end=b["block_last"],n_train=b["fit_samples"],n_oof_valid=len(g),
                   internal_val_start=None,internal_val_end=None,best_epoch=None))
            for base_model in ("RF","GBM"):
                np.testing.assert_allclose(joblib.load(d/(base_model+".joblib")).predict(ftree),g[base_model],atol=1e-7)
                runs.append(dict(**tags,experiment_id=f"smoke_{n}_Stacking",model_name="Stacking",stage="OOF",
                         base_model=base_model,split="train",fold_id=i,fold_config_id=b["key"],n_train=b["fit_samples"],n_val=len(g),
                         fit_start=s.index[s.target_position<left].min(),fit_end=s.index[s.target_position<left].max(),
                         val_start=g.timestamp.min(),val_end=g.timestamp.max(),model_file=(d/(base_model+".joblib")).relative_to(root).as_posix(),
                         config_file=(d/"manifest.json").relative_to(root).as_posix(),device="cpu",threads=4))
                oof.append(pd.DataFrame(dict(**tags,model_name="Stacking",experiment_id=f"smoke_{n}_Stacking",
                      fold_id=i,base_model=base_model,split="train",timestamp=g.timestamp,forecast_origin=g.timestamp-pd.Timedelta(hours=1),
                      y_true=g.y_true,y_pred_base_raw=g[base_model],residual_true=g.y_true-g[base_model],is_observed=True)))
                fold_metrics.append(dict(**tags,model_name="Stacking",experiment_id=f"smoke_{n}_Stacking",fold_id=i,
                      base_model=base_model,split="train",**scores(g.y_true,g[base_model])))
    for path,table,pk in [
        ("training/epoch_history.csv",epochs,"imputation_id epoch"),("training/run_summary.csv",runs,"experiment_id stage fold_id base_model"),
        ("training/tree_history.csv",tree_history,"experiment_id iteration"),
        ("interpretability/tree_importance.csv",importance,"experiment_id feature_name importance_type"),
        ("oof/fold_boundaries.csv",bounds,"imputation_id fold_id"),("oof/predictions.parquet",pd.concat(oof),"imputation_id base_model timestamp"),
        ("oof/fold_metrics.csv",fold_metrics,"imputation_id base_model fold_id"),
        ("evaluation/model_metrics.csv",metrics,"experiment_id"),("evaluation/all_predictions.parquet",pd.concat(predictions),"experiment_id timestamp")]:
        if path=="evaluation/model_metrics.csv":
            table=pd.DataFrame(table)[["experiment_id","model_name","imputation_method","imputation_id","split",
                   "lookback","horizon","seed","n_samples","mae","rmse","r2","train_time_sec","inference_time_sec",
                   "config_id","imputation_seed","unit"]]
        a.write(path,table,pk)
    save(out/"visualization_data/training/hyperparameters.json",bc)

if __name__=="__main__":
    start=perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    for sub in ("configs","logs"):
        (out/sub).mkdir(exist_ok=True)
    selected=[p for p in root.rglob("*") if p.is_file() and not any(
        q in (".git",".stage2-deps",".stage4-deps","__pycache__") for q in p.relative_to(root).parts)]
    hashes={p.relative_to(root).as_posix():sha(p) for p in sorted(selected)}
    pd.DataFrame([dict(path=p,sha256=h,bytes=(root/p).stat().st_size) for p,h in hashes.items()]).to_csv(out/"source_files_sha256.csv",index=False)
    checks=[]
    cfg,bc=provenance()
    pd.DataFrame(checks,columns=["path","reference","expected_sha256","actual_sha256"]).to_csv(out/"hash_checks.csv",index=False)
    shutil.copyfile(root/"configs/core.yaml",out/"configs/core.yaml")
    print(f"Project files {len(hashes)}; matched SHA-256 references {len(checks)}",flush=True)
    a=Retention()
    with threadpool_limits(limits=4):
        tests=test_readback()
        e1=check_e1(a)
        data_tables(a); imputation_tables(a); feature_tables(a); smoke(a,bc)
    save(out/"logs/audit_run.json",dict(project=str(root),python=sys.version,executable=sys.executable,
         versions=dict(numpy=np.__version__,pandas=pd.__version__,pyarrow=pyarrow.__version__,sklearn=sklearn.__version__,
                       scipy=scipy.__version__,lightgbm=lightgbm.__version__,joblib=joblib.__version__,pyyaml=yaml.__version__),
         E1=e1,shared_tests=tests,source_files=len(hashes),matched_sha256=len(checks),elapsed_sec=perf_counter()-start,
         six_non_lstm_models_replayed_per_imputation=6,folds_replayed=6))
    print("Audit and non-LSTM replay finished",flush=True)
