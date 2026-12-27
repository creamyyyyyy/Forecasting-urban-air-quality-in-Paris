"""Shared I/O, validated inputs, configuration identity and atomic progress records."""
import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

for setting in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[setting]="4"
parser=argparse.ArgumentParser()
parser.add_argument("--project",required=True,type=Path)
parser.add_argument("--out",required=True,type=Path)
parser.add_argument("--packages",type=Path,nargs="*",default=[])
parser.add_argument("--config",default="configs/core.yaml")
parser.add_argument("--resume",action="store_true")
parser.add_argument("--smoke",action="store_true")
parser.add_argument("--target",choices=["NO","NO2","PM10","CO"],required=True)
args=parser.parse_args()
target=args.target
unit="source unit (unresolved)" if target=="CO" else "µg/m³"
root=args.project.resolve()
out=args.out.resolve()/target
if root==out or root in out.parents or out in root.parents:
    raise ValueError("Use an independent destination")
if args.smoke:
    out=out/"smoke"
out.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(p.resolve()) for p in args.packages]+[str(root),str(root/"scripts"),str(root/".stage4-deps"),str(root/".stage2-deps/cp312")]
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import pyarrow
import yaml
import lightgbm as lgb
import torch
from threadpoolctl import threadpool_limits
from src.models import baselines as models
from src.data.features import tree_features
from src.data.imputation import FoldImputer
from src.evaluation.retention import scores

def now():
    return datetime.now(timezone.utc).isoformat()

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def sign(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=True).encode()).hexdigest()

def publish(path,writer):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        writer(tmp)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)

def json_out(path,obj):
    publish(path,lambda f:f.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str,allow_nan=False),encoding="utf-8"))

def csv_out(path,frame):
    publish(path,lambda f:frame.to_csv(f,index=False))

def pq_out(path,frame):
    publish(path,lambda f:frame.to_parquet(f,index=True))

def dump(path,obj):
    publish(path,lambda f:joblib.dump(obj,f,compress=1))

def rel(path):
    return path.relative_to(out).as_posix()

cfg=yaml.safe_load((root/args.config).read_bytes())
policy=cfg["experiment"]
tab=root/"outputs/features"; im=root/"outputs/imputation"
if args.smoke:
    tab/="smoke"; im/="smoke"
meta=read(tab/"summary.json"); ic=read(im/"run_config.json")
runtime=read(root/"outputs/baselines/smoke/run_config.json")["runtime"]
versions=ic["seeds"]
mode="smoke" if args.smoke else "formal"
model_names=["Persistence","Seasonal Persistence","RF","GBM","Stacking","LightGBM","LSTM"]
splits=["validation"] if args.smoke else ["validation","test"]
obs=pd.read_csv(root/"data/processed/hourly_cleaned.csv",index_col="timestamp",parse_dates=True)
from target_features import adapt
obs=obs.assign(y_true=obs[target],target_observed=obs[target].notna())
tab,sample=adapt(tab,im,obs,target,out,ic)
train=sample.split.eq("train")
valid=sample.split.eq("validation")
hardware=dict(processor=platform.processor(),os=platform.platform(),logical_cores=os.cpu_count(),threads=4,device="cpu")
environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                 **{"scikit-learn":sklearn.__version__},joblib=joblib.__version__,pyarrow=pyarrow.__version__,
                 torch=str(torch.__version__),lightgbm=lgb.__version__,PyYAML=yaml.__version__)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
assert ic["config"]==cfg and sign(ic)==meta["stage2_key"] and meta["mode"]==ic["mode"]
assert all(environment[k]==v for k,v in ic["versions"].items())
assert environment["torch"]==runtime["torch"] and environment["lightgbm"]==runtime["lightgbm"]
assert platform.python_version()=="3.12.0"
assert cfg==read(root/"outputs/baselines/smoke/run_config.json")["config"]
assert all(models.tree_model(n,42,4).get_params()==runtime["trees"][n] for n in ("RF","GBM","Stacking","LightGBM"))
assert (policy["model_seed"],policy["max_threads"],policy["lookback_hours"],policy["horizon_hours"],policy["oof_folds"])==(42,4,24,1,3)
assert versions==({"mean":None,"mice_01":42} if args.smoke else {"mean":None,**{f"mice_{i:02}":41+i for i in range(1,6)}})
assert sample.index.is_unique and sample.index.is_monotonic_increasing and sample.forecast_origin.eq(sample.index-pd.Timedelta(hours=1)).all()
assert sample.y_true.equals(obs.loc[sample.index,"y_true"]) and obs.loc[sample.index,"target_observed"].all()

def input_snapshot():
    preflight=Path(__file__).resolve().parents[2]/"baseline_preflight"/"source_files_sha256.csv"
    if not preflight.exists():
        preflight=out/"configs/source_files_sha256.csv"
    snap=pd.read_csv(preflight)
    for it in snap.itertuples():
        assert sha(root/it.path)==it.sha256, f"Changed shared file {it.path}"
    return snap

def exp_id(name,model):
    return f"E2_{target}_{name}_{model.replace(' ','_')}"

def seed_tags(name,model):
    return dict(target=target,run_id=f"E2_{target}_{mode}",experiment_id=exp_id(name,model),model_name=model,
                imputation_method="Mean" if name=="mean" else "MICE",imputation_id=name,
                seed=42,imputation_seed=versions.get(name),mode=mode,config_id=config_id)

here=Path(__file__).resolve().parent
frozen=dict(target=target,mode=mode,config=cfg,feature_key=meta["feature_key"],stage2_key=meta["stage2_key"],environment=environment,
            model_specs=runtime,versions=versions,source_config_sha256=sha(root/args.config),
            local_training_sources={p:sha(here/p) for p in ("common.py","train.py","target_features.py")},
            selection="fixed parameters; LSTM minimum external validation scaled MSE",aggregation="timestamp mean of five individually clipped final predictions",
            model_code_sha256=sha(root/"src/models/baselines.py"),baseline_reference_sha256=sha(root/"scripts/05_train_baselines.py"),
            full_forecast_index_sha256=sha(tab/"samples.parquet"),context_sha256=sha(tab/"sequence_context.npz"),
            bundle_manifests={v:sha(tab/v/"manifest.json") for v in versions},unit=unit,time_basis="source clock label")
config_id=sign(frozen)

def completed(folder,keys):
    stamp=folder/"complete.json"
    if not stamp.exists():
        return False
    rec=read(stamp)
    if rec["config_id"]!=config_id or rec["keys"]!=keys:
        raise RuntimeError(f"Different frozen configuration in {folder}")
    if not args.resume:
        raise RuntimeError("Existing run: use --resume")
    return all((folder/f).is_file() and sha(folder/f)==h for f,h in rec["files"].items())

def commit(folder,keys,files,**extra):
    json_out(folder/"complete.json",dict(config_id=config_id,keys=keys,
             files={p.relative_to(folder).as_posix():sha(p) for p in files},**extra))

def log(action,**extra):
    path=out/"logs/events.jsonl"
    path.parent.mkdir(parents=True,exist_ok=True)
    row=dict(utc=now(),action=action,config_id=config_id,**extra)
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(row,ensure_ascii=False,default=str)+"\n")
    print(row["utc"],action,extra,flush=True)
