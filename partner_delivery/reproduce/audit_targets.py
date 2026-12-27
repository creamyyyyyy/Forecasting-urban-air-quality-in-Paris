"""Verify existing E1 masks, means and scores for the four additional targets."""
import argparse,csv,hashlib,json,math,sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

p=argparse.ArgumentParser()
p.add_argument("--project",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
a=p.parse_args(); root=a.project; dest=a.out/"audit"; dest.mkdir(exist_ok=True,parents=True)
targets=["NO","NO2","PM10","CO"]
def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(name,data):
    with (dest/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
snap=rows(a.out.parent/"baseline_preflight/source_files_sha256.csv")
for r in snap:assert digest(root/r["path"])==r["sha256"],r["path"]
dataset=rows(root/"data/processed/hourly_cleaned.csv"); mask=rows(root/"data/processed/observed_mask.csv")
raw={r["timestamp"].replace("T"," "):r for r in dataset}
counts=[]
for target in targets:
    for s in ["train","validation","test"]:
        ids=[i for i,r in enumerate(dataset) if r["split"]==s]
        for i in ids:assert bool(dataset[i][target])==(mask[i][target]=="True")
        n=sum(bool(dataset[i][target]) and i>=(24 if s=="train" else 168) for i in ids)
        counts.append(dict(target=target,split=s,first=dataset[ids[0]]["timestamp"],last=dataset[ids[-1]]["timestamp"],
                           hours=len(ids),observed=sum(bool(dataset[i][target]) for i in ids),samples=n,
                           unit="source unit (unresolved)" if target=="CO" else "µg/m³"))
write("split_counts.csv",counts)
im=root/"outputs/imputation"; preds=defaultdict(dict); err=defaultdict(list)
for r in rows(im/"imputation_predictions.csv"):
    t=r["variable"]
    if t not in targets:continue
    stamp=r["timestamp"].replace("T"," "); key=(r["scenario"],stamp,t); n=r["imputation_id"]
    assert raw[stamp]["split"]=="validation" and float(raw[stamp][t])==float(r["y_true"])
    assert n not in preds[key];preds[key][n]=float(r["y_imputed"])
    err[key[0],t,n].append(float(r["y_true"])-float(r["y_imputed"]))
for d in preds.values():
    assert len(d)==7 and math.isclose(d["ensemble"],fmean(d[f"mice_{i:02}"] for i in range(1,6)),abs_tol=1e-10)
metrics=[]
for r in rows(im/"imputation_metrics.csv"):
    if r["variable"] not in targets:continue
    e=err[r["scenario"],r["variable"],r["imputation_id"]]
    assert len(e)==int(r["n_samples"]) and math.isclose(fmean(map(abs,e)),float(r["mae"]),abs_tol=1e-10)
    assert math.isclose(math.sqrt(fmean(v*v for v in e)),float(r["rmse"]),abs_tol=1e-10)
    metrics.append(dict(**r,unit="source unit (unresolved)" if r["variable"]=="CO" else "µg/m³"))
assert len(metrics)==84
write("E1_metrics.csv",metrics)
(dest/"source_checks.json").write_text(json.dumps(dict(files_verified=len(snap),E1_scores=len(metrics),cells=len(preds),
    source_metrics_sha256=digest(im/"imputation_metrics.csv"),predictions_sha256=digest(im/"imputation_predictions.csv"),
    mask_sha256={p.name:digest(p) for p in im.glob("mask_*.parquet")},counts=counts),indent=2),encoding="utf-8")
