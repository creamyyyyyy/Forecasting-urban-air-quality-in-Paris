"""Run the two saved CPU LSTMs strictly on the shared smoke validation rows."""
import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

p=argparse.ArgumentParser()
p.add_argument("--project",required=True,type=Path)
p.add_argument("--out",required=True,type=Path)
a=p.parse_args()
root,out=a.project.resolve(),a.out.resolve()
assert root != out and root not in out.parents
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="4"
sys.path[:0]=[str(root),str(root/".stage4-deps")]
import numpy as np
import pandas as pd
import torch
from src.models.baselines import LSTMRegressor, sequence_input, predict_lstm

start=perf_counter()
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.manual_seed(42)
records=[]
ft=root/"outputs/features/smoke"
for n in ("mean","mice_01"):
    path=root/"outputs/baselines/smoke"/n
    cfg=json.loads((out/"logs"/("lstm_input_"+n+".json")).read_bytes())
    ck=torch.load(path/"lstm.pt",map_location="cpu",weights_only=True)
    model=LSTMRegressor(ck["channels"]); model.load_state_dict(ck["state_dict"])
    assert ck["best_epoch"]==cfg["best_epoch"] and ck["channels"]==26
    rows=np.array(cfg["val_positions"])
    with np.load(ft/n/"sequence.npz") as s,np.load(ft/"sequence_context.npz") as ctx:
        x=sequence_input(s["x"][rows],ctx["history_calendar"][rows],ctx["history_missing"][rows])
        y_scaled=s["y_scaled"][rows]
    t=perf_counter()
    pred=predict_lstm(model,x)
    elapsed=perf_counter()-t
    raw=pred.copy()
    raw-=np.asarray(cfg["offset"])
    raw/=np.asarray(cfg["scale"])
    prev=pd.read_csv(path/"predictions.csv").query("model_name=='LSTM'")
    assert len(prev)==len(rows) and prev.split.eq("validation").all()
    abs_diff=abs(prev.y_pred_raw.to_numpy()-raw.ravel())
    np.testing.assert_allclose(raw.ravel(),prev.y_pred_raw,rtol=1e-6,atol=2e-6)
    history=pd.read_csv(path/"lstm_epochs.csv")
    mse=float(np.mean((y_scaled-pred)**2))
    np.testing.assert_allclose(mse,history.validation_mse_scaled.min(),rtol=1e-6,atol=1e-8)
    records.append(dict(imputation_id=n,model_name="LSTM",mode="smoke",split="validation",
        n=len(prev),best_epoch=ck["best_epoch"],max_abs_diff=float(abs_diff.max()),val_mse_scaled=mse,
        n_parameters=sum(v.numel() for v in model.parameters()),local_inference_sec=elapsed))
    print(records[-1],flush=True)
(out/"logs/lstm_replay.json").write_text(json.dumps(dict(python=sys.version,executable=sys.executable,
    torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,threads=4,workers=0,
    elapsed_sec=perf_counter()-start,checkpoints=records),indent=2),encoding="utf-8")
