"""Run the frozen stage-seven entry point with first-version acceptance and durable handoff."""
import importlib
import os
from pathlib import Path
import subprocess
import sys
import traceback

runner = importlib.import_module("08_core_formal")
from core_formal_inputs import FEAT, OUT, ROOT, key, np, pd, read, require
from core_formal_models import completed, directory, read_predictions
from core_formal_results import check_prediction, verify_neural
from stage2 import save_json

MON = OUT/"supervision"


def accept_first(cfg):
    v = "mice_01"
    samples = pd.read_parquet(FEAT/"samples.parquet")
    counts = samples.split.value_counts().to_dict()
    base = read_predictions(directory(v,"base"))
    checks = {}
    for _,task in runner.selected(v,"all"):
        rec = completed(v,task,cfg)
        if task.startswith("fold"):
            expected = pd.read_csv(OUT/"preparation/oof_plan.csv").iloc[int(task[-1])-1]
            verify_neural(rec,expected)
            path = next(ROOT/p for p in rec["files"] if Path(p).name=="oof_predictions.parquet")
            part = pd.read_parquet(path).set_index("timestamp")
            labels = samples.loc[expected.oof_start:expected.oof_end]
            pd.testing.assert_index_equal(part.index,labels.index)
            np.testing.assert_array_equal(part.y_true,labels.y_true)
            checks[task] = dict(n=len(part),files=len(rec["files"]))
        else:
            if task=="base":
                verify_neural(rec,dict(n_fit=counts["train"],n_internal_val=counts["validation"]))
            else:
                columns = read(directory(v,task)/"settings.json")["features"]
                require(columns==["y_pred_base_raw"] if task=="a2" else len(columns)==202,"Residual schema mismatch")
            check_prediction(read_predictions(directory(v,task)),samples,None if task=="base" else base)
            checks[task] = dict(n=len(base),files=len(rec["files"]))
    save_json(MON/"first_acceptance.json",dict(checked_utc=runner.now(),version=v,config_id=cfg,
              status="passed",sample_counts=counts,tasks=checks))


def run():
    with runner.writer_lock(MON):
        status = dict(pid=os.getpid(),started_utc=runner.now())
        def record(phase, **updates):
            status.update(phase=phase,updated_utc=runner.now(),**updates)
            save_json(MON/"state.json",status)
            print(status["updated_utc"],phase,flush=True)
        try:
            record("preflight")
            frozen = runner.current()
            cfg = key(frozen)
            record("mice_01",config_id=cfg)
            entry = [sys.executable,"-B","-u",str(ROOT/"scripts/08_core_formal.py")]
            subprocess.run(entry+["run","--version","mice_01","--resume"],cwd=ROOT,check=True)
            record("first_acceptance")
            accept_first(cfg)
            record("remaining_and_publish")
            subprocess.run(entry+["run","--resume"],cwd=ROOT,check=True)
            record("validate")
            subprocess.run(entry+["validate"],cwd=ROOT,check=True)
            record("completed",delivery="outputs/core_formal/delivery.json")
        except BaseException as exc:
            record("stopped",stopped_phase=status["phase"],error=repr(exc))
            traceback.print_exc()
            raise


if __name__=="__main__":
    run()
