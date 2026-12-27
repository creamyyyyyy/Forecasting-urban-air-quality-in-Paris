"""Run stage 9 modules against sealed forecasts, with hash-verified receipts."""
import argparse
import importlib
import traceback
from time import perf_counter
from s9_common import *

MODULES={"data_analysis":"s9_data","imputation_analysis":"s9_data","ensemble_analysis":"s9_data","training_analysis":"s9_training","peak_analysis":"s9_peaks","residual_analysis":"s9_residual","stacking_analysis":"s9_stacking","feature_importance":"s9_training","statistical_tests":"s9_bootstrap","cross_pollutant_analysis":"s9_summary","summary":"s9_summary"}
DEPS={"residual_analysis":["peak_analysis"],"cross_pollutant_analysis":["data_analysis","peak_analysis","ensemble_analysis","residual_analysis","stacking_analysis","feature_importance","statistical_tests","imputation_analysis"],"summary":list(MODULES)[:-1]}
def receipt(k): return DEST/"receipts"/(k+".json")
def status():
    rows=[obj(receipt(k)) if receipt(k).exists() else dict(module=k,status="pending") for k in MODULES]
    csv(DEST/"execution_status.csv",pd.DataFrame(rows).drop(columns=["outputs"],errors="ignore"))
    return [(r["module"],r["status"]) for r in rows]
def fingerprint(k):
    files=[Path(__file__),Path(__file__).with_name("s9_common.py"),Path(__file__).with_name(MODULES[k]+".py"),DEST/"analysis_config.json",DEST/"frozen_inputs.json"]
    if k=="summary":
        files.append(Path(__file__).with_name("s9_report.py"))
    keys=[digest(p) for p in files]
    for dep in DEPS.get(k,[]):
        r=obj(receipt(dep))
        require(r["status"]=="completed",dep)
        keys.extend(r["outputs"].values())
    return hashlib.sha256("|".join(keys).encode()).hexdigest()
def run(k,resume):
    key=fingerprint(k)
    if resume and receipt(k).exists():
        r=obj(receipt(k))
        if r["status"]=="completed" and r["input_config_code_hash"]==key and all(Path(p).is_file() and digest(Path(p))==h for p,h in r["outputs"].items()):
            print("reuse",k,flush=True); return
    r=dict(module=k,input_config_code_hash=key,started=now(),status="running",outputs={})
    if receipt(k).exists():
        previous=obj(receipt(k))
        history=previous.get("attempts",[])
        if "ended" in previous:
            history.append({a:previous.get(a) for a in ["started","ended","seconds","status"]})
        r["attempts"]=history
    dump(receipt(k),r);status();start=perf_counter()
    try:
        getattr(importlib.import_module(MODULES[k]),k)()
        paths=[p for p in (DEST/k).glob("*") if p.is_file()]
        if k=="summary":paths.extend(DEST/p for p in ["analysis_findings.csv","manifest.csv","chart_catalog.csv","field_schema.json"])
        require(paths,k+" empty")
        digest.cache_clear()
        r.update(status="completed",outputs={p.as_posix():digest(p) for p in paths})
    except Exception:
        r.update(status="failed",error=traceback.format_exc());raise
    finally:
        r.update(ended=now(),seconds=perf_counter()-start);dump(receipt(k),r);status()
    print(k,round(r["seconds"],1),"s",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=["prepare","run","all","status","validate"]);p.add_argument("--module",choices=MODULES,nargs="+");p.add_argument("--resume",action="store_true");a=p.parse_args()
    if a.action=="run" and not a.module: p.error("run requires --module")
    if a.action=="status": print(status());return
    if a.action=="prepare": prepare();status();return
    if a.action=="validate":
        from s9_validate import validate
        validate();return
    prepare()
    for k in (MODULES if a.action=="all" else a.module or []): run(k,a.resume)
    if a.action=="all":
        from s9_validate import validate
        validate()
if __name__=="__main__":main()

