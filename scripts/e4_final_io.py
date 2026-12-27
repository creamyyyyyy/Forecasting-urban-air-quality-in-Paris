"""Shared, read-only source access for stage 8.5 final acceptance."""
import hashlib
import json
import os
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "4"
sys.path.insert(0, str(ROOT / ".stage2-deps" / "cp312"))
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(4)
pa.set_io_thread_count(4)
CORE = Path("outputs/stage8_5_e4/core")
PM = Path("outputs/stage8_final")
OUT = CORE.parent / "final"
AUD = OUT / "audit"
PARTNER = Path("partner_delivery")
E4 = ["PM10", "NO", "NO2", "CO"]
TARGETS = ["PM2.5", *E4]
MICE = [f"mice_{i:02}" for i in range(1, 6)]
VERSIONS = ["mean", *MICE, "ensemble"]
MODELS = ["Persistence","Seasonal Persistence","Random Forest","Gradient Boosting","Stacking","LightGBM","LSTM","Informer","Informer-LightGBM"]
ALIASES = {"RF": MODELS[2], "GBM": MODELS[3]}
KEY = ["target_pollutant","model_name","imputation_id","split"]
TOL = 1e-10

def partner(t):
    path, = [p for p in PARTNER.iterdir() if p.name.casefold()==t.casefold()]
    return path

def obj(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")

def csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(frame).to_csv(path,index=False)

@cache
def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def require(ok,detail):
    if not ok:
        raise ValueError(str(detail))

def unit(t):
    return "source unit (unresolved)" if t=="CO" else "µg/m³"

def score(f):
    d=f.y_true-f.y_pred
    mse=(d*d).mean()
    den=((f.y_true-f.y_true.mean())**2).sum()
    return dict(n=len(f),mae=d.abs().mean(),mse=mse,rmse=np.sqrt(mse),r2=1-(d*d).sum()/den if den else np.nan)

def scan():
    paths=set()
    expected=[]
    def register(base, records, source):
        for path,sha in records:
            p=base/str(path)
            paths.add(p)
            expected.append((p,sha,source))
    for base in [PARTNER,CORE,PM]:
        paths.update(p for p in base.rglob("*") if p.is_file())
    for base in [PM,CORE]:
        register(Path(),obj(base/"delivery.json")["files"].items(),base/"delivery.json")
        f=pd.read_csv(base/"manifest.csv").dropna(subset=["file_path","sha256"])
        register(Path(),zip(f.file_path,f.sha256),base/"manifest.csv")
    for t in E4:
        for name,root in [("delivery_files.csv",partner(t)),("configs/source_files_sha256.csv",Path())]:
            p=partner(t)/name
            f=pd.read_csv(p)
            register(root,zip(f.path,f.sha256),p)
    records=[]
    for p in sorted(paths):
        parts=p.parts
        t=next((v for v in E4 if v.casefold() in [s.casefold() for s in parts]),"PM2.5" if p.is_relative_to(PM) or "pm2-5-mean-mice-e1-mean-15" in parts else "shared")
        source="partner" if p.is_relative_to(PARTNER) else "local"
        records.append(dict(relative_path=p.as_posix(),file_size=p.stat().st_size if p.is_file() else None,
            sha256=digest(p) if p.is_file() else None,source_side=source,target_pollutant=t,
            scope="smoke" if any("smoke" in s.lower() for s in parts) else "reference",file_format=p.suffix[1:]))
    f=pd.DataFrame(records)
    csv(AUD/"source_inventory.csv",f)
    hashes=f.set_index("relative_path").sha256
    verification=[dict(source_path=p.as_posix(),expected_sha256=h,actual_sha256=hashes[p.as_posix()],
        source_manifest=s.as_posix(),status="pass" if hashes[p.as_posix()]==h else "difference") for p,h,s in expected]
    csv(AUD/"source_file_manifest.csv",verification)
    diff=[r for r in verification if r["status"]!="pass"]
    dump(AUD/"source_audit.json",dict(files=len(f),comparisons=len(expected),differences=diff))
    print("files",len(f),"hash differences",len(diff),[r["source_path"] for r in diff[:12]])

if __name__=="__main__":
    scan()

