"""Prepare, run, resume and verify the core endpoint's formal E2/E3 tasks."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from core_formal_inputs import (OUT, ROOT, VERSIONS, csv, freeze, hybrid, key, pd, prepare, read, rel,
                                require, tasks, torch)
from core_formal_models import completed, dependencies, dep_hashes, directory, final_model, fold, residual, single_metrics
from core_formal_results import catalog, collect
from stage2 import save_json, threadpool_limits


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def writer_lock(folder=OUT):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".writer.lock").open("a+b") as handle:
        handle.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def current():
    shared=read(OUT/"preparation/shared_sha256.json")
    hybrid.verify(shared)
    frozen=freeze(shared)
    require(frozen==read(OUT/"preparation/freeze.json"),"Formal input, runtime or source changed since prepare")
    return frozen


def status(write=False):
    rows=[]
    for v,t in tasks():
        dest=directory(v,t)
        state=read(dest/"state.json") if (dest/"state.json").exists() else {"status":"pending"}
        rows.append(dict(imputation_id=v,task=t,**state))
    f=pd.DataFrame(rows)
    if write:
        csv(OUT/"progress.csv",f)
    print(f.groupby("status").size().to_string(), "remaining", int(f.status.ne("completed").sum()),flush=True)
    return f


def worker(v,t):
    require((v,t) in tasks(),"Invalid formal task")
    frozen=current()
    cfg=key(frozen)
    dest=directory(v,t)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"done.json").exists():
        completed(v,t,cfg)
        print("verified",v,t,flush=True)
        return
    for d in dependencies(t):
        completed(v,d,cfg)
    if t=="base":
        result=final_model(v,cfg,frozen,dest)
    else:
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        result=(fold if t.startswith("fold") else residual)(v,t,cfg,frozen,dest)
    if not t.startswith("fold"):
        single_metrics(dest,result,v,t,cfg)
    files=result.pop("files")
    save_json(dest/"done.json",dict(version=v,task=t,mode="full",config_id=cfg,files=hybrid.hashes(files),
                                   dependencies=dep_hashes(v,t),**result))


def selected(version, task):
    vs=VERSIONS if version=="all" else [version]
    if task=="a2" and version=="mean":
        raise ValueError("A2 uses five MICE versions only")
    return [(v,t) for v,t in tasks() if v in vs and (task=="all" or
            ((v,task) in tasks() and t in [task,*dependencies(task)]))]


def run(args):
    frozen=current()
    cfg=key(frozen)
    for v,t in selected(args.version,args.task):
        dest=directory(v,t)
        dest.mkdir(parents=True,exist_ok=True)
        tick=perf_counter()
        statefile=dest/"state.json"
        state=dict(status="running",started_utc=now(),pid=os.getpid(),config_id=cfg)
        try:
            if (dest/"done.json").exists():
                completed(v,t,cfg)
                if not statefile.exists() or read(statefile)["status"]!="completed":
                    save_json(statefile,dict(status="completed",verified_utc=now(),config_id=cfg))
                print("verified, skipping",v,t,flush=True)
                continue
            save_json(statefile,state)
            status(True)
            print("running",v,t,rel(dest/"run.log"),flush=True)
            with (dest/"run.log").open("a",encoding="utf-8") as log:
                print(now(),v,t,file=log,flush=True)
                cmd=[sys.executable,"-B","-u",__file__,"_worker","--version",v,"--task",t]
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
            completed(v,t,cfg)
            save_json(statefile,dict(**{**state,"status":"completed"},ended_utc=now(),elapsed_sec=perf_counter()-tick))
        except BaseException as exc:
            logpath=dest/"run.log"
            tail=logpath.read_text(encoding="utf-8",errors="replace").splitlines()[-5:] if logpath.exists() else []
            save_json(statefile,dict(**{**state,"status":"interrupted" if isinstance(exc,KeyboardInterrupt) else "failed"},
                      ended_utc=now(),elapsed_sec=perf_counter()-tick,error=str(exc),log_tail=tail))
            status(True)
            raise
        status(True)
    if args.version=="all" and args.task=="all":
        collect(frozen)
    status(True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",nargs="?",default="prepare",choices=["prepare","plan","status","run","publish","validate","_worker"])
    p.add_argument("--version",choices=["all",*VERSIONS],default="all")
    p.add_argument("--task",choices=["all","base","fold1","fold2","fold3","a2","a3"],default="all")
    p.add_argument("--partner",type=Path,help="partner's shared_sha256.json (prepare only)")
    p.add_argument("--resume",action="store_true",help="resume is always enabled for formal runs")
    args=p.parse_args()
    if args.action=="plan":
        print(pd.DataFrame(selected(args.version,args.task),columns=["imputation_id","task"]).to_string(index=False))
        return
    if args.action=="status":
        print(status().to_string(index=False))
        return
    if args.action=="_worker":
        require((args.version,args.task) in tasks(),"Invalid formal task")
        with writer_lock(directory(args.version,args.task)):
            worker(args.version,args.task)
        return
    with writer_lock():
        if args.action=="prepare":
            frozen=prepare(args.partner)
            if not (OUT/"delivery.json").exists():
                catalog(list((OUT/"preparation").glob("*")),key(frozen),pending=True)
            status(True)
        elif args.action=="run":
            run(args)
        else:
            frozen=current()
            remaining=[(v,t) for v,t in tasks() if not (directory(v,t)/"done.json").is_file()]
            require(not remaining,f"Formal results incomplete: {len(remaining)} tasks pending: {remaining}")
            collect(frozen,validate=args.action=="validate")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O; the frozen upstream checks require assertions")
    with threadpool_limits(limits=4):
        main()
