"""Train exactly the assigned baselines and retain their per-model evidence."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import msvcrt
import traceback

def elapsed(start):
    return perf_counter()-start

def model_times(start,end,seconds):
    return dict(train_started_at=start,train_finished_at=end,train_time_sec=seconds)

def fit_tree(label,x,y,xval=None,yval=None):
    est=models.tree_model(label,policy["model_seed"],policy["max_threads"])
    opts={}
    if label in ("LightGBM","Stacking"):
        sets=[(x,y)]
        if xval is not None:
            sets.append((xval,yval))
        opts=dict(eval_set=sets,eval_names=["train","validation"][:len(sets)],eval_metric="l2")
    start=now(); t=perf_counter()
    est.fit(x,y,**opts)
    return est,model_times(start,now(),elapsed(t))

def native_history(label,est):
    if label=="GBM":
        return pd.DataFrame(dict(iteration=np.arange(1,len(est.train_score_)+1),train_metric=est.train_score_,
                                 val_metric=np.nan,metric_name="MSE",scale=f"({unit})²"))
    if label in ("LightGBM","Stacking"):
        h=est.evals_result_
        # LightGBM may identify a training dataset by its reserved name.
        tr=next(v["l2"] for k,v in h.items() if k!="validation")
        return pd.DataFrame(dict(iteration=np.arange(1,len(tr)+1),train_metric=tr,
            val_metric=h.get("validation",{}).get("l2",np.nan),metric_name="MSE",scale=f"({unit})²"))

def timed_predict(fn):
    t=perf_counter(); values=np.asarray(fn()).reshape(-1)
    assert np.isfinite(values).all()
    return values,elapsed(t)

def training_bounds(rows):
    return dict(train_start=str(rows.index[0]),train_end=str(rows.index[-1]),n_train=len(rows))

def evaluate(name,label,infer):
    frames=[]; times={}
    for split in splits:
        use=sample.split.eq(split); s=sample.loc[use]
        raw,times[split]=timed_predict(lambda:infer(use))
        assert len(raw)==len(s)
        pred=np.maximum(raw,0)
        err=s.y_true.to_numpy()-pred
        frames.append(pd.DataFrame(dict(forecast_origin=s.forecast_origin,y_true=s.y_true,y_pred_raw=raw,
                 y_pred=pred,y_pred_base=np.nan,residual_true=np.nan,residual_pred=np.nan,error=err,
                 abs_error=abs(err),is_observed=True,split=split,fold_id=np.nan,**seed_tags(name,label)),index=s.index))
    return pd.concat(frames),times

def version_folder(name,label):
    return out/"checkpoints"/name/label.replace(" ","_")

def run_final(name,label):
    folder=version_folder(name,label)
    keys=[name,label,"final"]
    if completed(folder,keys): return
    log("start_model",imputation=name,model=label)
    train_rows=sample[train]
    val_rows=sample[valid]
    started=now(); timing=model_times(started,started,0.)
    extras={}; files=[]; est=None; history=None
    shared_train_time=0.; shared_infer_time={s:0. for s in splits}
    fit_bounds=training_bounds(train_rows)
    if label in ("Persistence","Seasonal Persistence"):
        lag=1 if label=="Persistence" else 168
        fn="mean_imputed" if name=="mean" else name.replace("mice_","mice_imputed_")
        values=pd.read_parquet(im/(fn+".parquet"),columns=[target])[target]
        infer=lambda use:values.loc[sample.index[use]-pd.Timedelta(hours=lag)].to_numpy()
        fit_bounds=dict(train_start=None,train_end=None,n_train=None)
        extras["rule_lag_hours"]=lag
        json_out(folder/"rule.json",dict(lag_hours=lag,source_file=(im/(fn+".parquet")).relative_to(root).as_posix(),seed=42))
        files.append(folder/"rule.json")
    elif label=="LSTM":
        with np.load(tab/name/"sequence.npz") as seq,np.load(tab/"sequence_context.npz") as ctx:
            x=models.sequence_input(seq["x"],ctx["history_calendar"],ctx["history_missing"]); y=seq["y_scaled"]
        scaler=joblib.load(tab/name/"target_scaler.joblib")
        begin=now(); t=perf_counter()
        net,best,epochs=models.train_lstm(x,y,train.to_numpy(),valid.to_numpy(),policy)
        timing=model_times(begin,now(),elapsed(t))
        epoch_log=pd.DataFrame(epochs).rename(columns={"train_mse_scaled":"train_loss","validation_mse_scaled":"val_loss",
                                                       "elapsed_seconds":"epoch_time_sec"})
        prior=epoch_log.val_loss.cummin().shift().fillna(np.inf)
        epoch_log["is_best"]=epoch_log.val_loss.lt(prior)
        epoch_log["best_epoch_so_far"]=epoch_log.epoch.where(epoch_log.is_best).ffill().astype(int)
        epoch_log["early_stop_counter"]=epoch_log.epoch-epoch_log.best_epoch_so_far
        epoch_log=epoch_log.assign(**seed_tags(name,label),split="validation",fold_id=None,loss_scale="target MinMax",
                                loss_name="MSE",learning_rate=.001,n_train=int(train.sum()),n_val=int(valid.sum()))
        assert best==epoch_log.loc[epoch_log.val_loss.idxmin(),"epoch"]
        ck=folder/"model.pt"
        publish(ck,lambda f:torch.save(dict(state_dict=net.state_dict(),channels=x.shape[2],best_epoch=int(best)),f))
        files.append(ck)
        restored=torch.load(ck,map_location="cpu",weights_only=True)
        net.load_state_dict(restored["state_dict"])
        np.testing.assert_allclose(np.mean((models.predict_lstm(net,x[valid])-y[valid])**2),epoch_log.val_loss.min(),rtol=1e-6)
        csv_out(folder/"epochs.csv",epoch_log); files.append(folder/"epochs.csv")
        infer=lambda use:scaler.inverse_transform(models.predict_lstm(net,x[use.to_numpy()]))
        extras=dict(actual_epochs=len(epochs),best_epoch=int(best),stop_reason="patience" if int(epoch_log.early_stop_counter.iloc[-1])>=policy["patience"] else "max_epochs",
                    n_parameters=sum(v.numel() for v in net.parameters()),input_shape=list(x.shape[1:]))
    elif label=="Stacking":
        oof=[]; base={}
        for i in (1,2,3):
            fd=out/"checkpoints"/name/f"fold_{i}"
            shared_train_time+=read(fd/"preprocess/complete.json")["preprocessing_time_sec"]
            for b in ("RF","GBM"):
                data=pd.read_parquet(fd/b/"oof.parquet").rename(columns={"y_pred_base_raw":b})
                if b=="RF":
                    block=data[["y_true",b]].copy()
                else:
                    assert block.index.equals(data.index) and block.y_true.equals(data.y_true)
                    block[b]=data[b]
                m=read(fd/b/"complete.json")
                shared_train_time+=m["train_time_sec"]+m["oof_inference_sec"]
            oof.append(block)
        oof=pd.concat(oof)
        assert oof.index.is_unique and oof.index.is_monotonic_increasing and oof.y_true.equals(sample.loc[oof.index,"y_true"])
        for b in ("RF","GBM"):
            dest=version_folder(name,b)
            base[b]=pd.read_parquet(dest/"predictions.parquet").y_pred_raw
            m=read(dest/"complete.json")
            shared_train_time+=m["train_time_sec"]
            for s in splits: shared_infer_time[s]+=m["inference_time_sec"][s]
        base=pd.DataFrame(base)
        est,timing=fit_tree(label,oof[["RF","GBM"]],oof.y_true,base.loc[val_rows.index],val_rows.y_true)
        fit_bounds=training_bounds(oof)
        infer=lambda use:est.predict(base.loc[sample.index[use]])
        extras["n_oof_valid"]=len(oof)
    else:
        tree=pd.read_parquet(tab/name/"tree.parquet")
        assert tree.index.equals(sample.index)
        est,timing=fit_tree(label,tree.loc[train],train_rows.y_true,tree.loc[valid],val_rows.y_true)
        infer=lambda use:est.predict(tree.loc[use])
    if est is not None:
        p=folder/"model.joblib"; dump(p,est); files.append(p)
        est=joblib.load(p)
        history=native_history(label,est)
        if history is not None:
            h=folder/"tree_history.csv"; csv_out(h,history.assign(**seed_tags(name,label),fold_id=None,stage="final"))
            files.append(h)
    preds,times=evaluate(name,label,infer)
    dest=folder/"predictions.parquet"; pq_out(dest,preds); files.append(dest)
    assert pd.read_parquet(dest).index.equals(preds.index)
    commit(folder,keys,files,**timing,**fit_bounds,**extras,model_file=rel(files[0]),stage="final",
           validation_start=str(val_rows.index[0]),validation_end=str(val_rows.index[-1]),n_val=len(val_rows),
           inference_time_sec=times,reused_training_sec=shared_train_time,reused_inference_sec=shared_infer_time)
    log("finished_model",imputation=name,model=label,train_sec=round(timing["train_time_sec"],3))

def run_folds(name):
    timeline=obs[ic["columns"]].loc[ic["fit_first"]:ic["fit_last"]]
    blocks=np.array_split(np.arange(len(timeline)//2,len(timeline)),3)
    for i,block in enumerate(blocks,1):
        left,right=int(block[0]),int(block[-1])+1
        base=out/"checkpoints"/name/f"fold_{i}"; prep=base/"preprocess"
        local=sample[sample.target_position<right]; tr=local.target_position<left
        bounds=dict(fold_id=i,fit_start=str(timeline.index[0]),fit_end=str(timeline.index[left-1]),
                    preprocessor_fit_cutoff=str(timeline.index[left-1]),prediction_start=str(timeline.index[left]),
                    prediction_end=str(timeline.index[right-1]),n_train=int(tr.sum()),n_oof_valid=int((~tr).sum()))
        assert timeline.index[left-1]<local.index[~tr].min()
        keys=[name,i,"preprocessor",left,right]
        if not completed(prep,keys):
            start=now(); t=perf_counter()
            raw=timeline.iloc[:right]
            prior=(root/"outputs/baselines/smoke"/name/f"fold_{i}" if args.smoke else Path(__file__).resolve().parents[2]/"e2_baselines/checkpoints"/name/f"fold_{i}"/"preprocess")
            prior_meta=read(prior/("manifest.json" if args.smoke else "complete.json"))
            assert sha(prior/"imputer.joblib")==prior_meta["files"]["imputer.joblib"]
            imp=joblib.load(prior/"imputer.joblib")
            assert imp.fit_end==timeline.index[left-1] and imp.seed==versions[name]
            fit_sec=None  # target-independent fold imputer reused
            filled=imp.transform(raw).drop(columns=imp.empty)
            tree=tree_features(filled,raw[filled.columns].notna(),local)
            seconds=elapsed(t)
            assert np.isfinite(tree.to_numpy()).all()
            dump(prep/"imputer.joblib",imp); pq_out(prep/"tree.parquet",tree)
            commit(prep,keys,[prep/"imputer.joblib",prep/"tree.parquet"],**bounds,preprocessing_time_sec=seconds,
                   imputer_source=str(prior/"imputer.joblib"),imputer_fit_sec=fit_sec,started=start,finished=now(),imputation_seed=versions[name],
                   iterations=getattr(imp.model,"n_iter_",None))
        for b in ("RF","GBM"):
            dest=base/b; keys=[name,i,b,left,right]
            if completed(dest,keys): continue
            log("start_fold",imputation=name,fold=i,model=b)
            tree=pd.read_parquet(prep/"tree.parquet")
            assert tree.index.equals(local.index)
            est,timing=fit_tree(b,tree.loc[tr],local.y_true[tr])
            dump(dest/"model.joblib",est)
            est=joblib.load(dest/"model.joblib")
            raw,seconds=timed_predict(lambda:est.predict(tree.loc[~tr]))
            f=local.loc[~tr,["y_true","forecast_origin"]].assign(y_pred_base_raw=raw,is_observed=True,split="train",
                    fold_id=i,base_model=b,**seed_tags(name,"Stacking"))
            f["residual_true"]=f.y_true-raw
            pq_out(dest/"oof.parquet",f)
            files=[dest/"model.joblib",dest/"oof.parquet"]
            h=native_history(b,est)
            if h is not None:
                csv_out(dest/"tree_history.csv",h.assign(**seed_tags(name,"Stacking"),stage="OOF",base_model=b,fold_id=i))
                files.append(dest/"tree_history.csv")
            commit(dest,keys,files,**bounds,**timing,model_file=rel(files[0]),stage="OOF",base_model=b,oof_inference_sec=seconds)
            log("finished_fold",imputation=name,fold=i,model=b,train_sec=round(timing["train_time_sec"],3))

def main():
    snap=input_snapshot()
    cfg_path=out/"configs/frozen.json"
    if cfg_path.exists() and read(cfg_path)["config_id"]!=config_id:
        raise ValueError("Different existing run configuration")
    csv_out(out/"configs/source_files_sha256.csv",snap)
    json_out(cfg_path,dict(config_id=config_id,hardware=hardware,**frozen))
    publish(out/"configs/core.yaml",lambda f:f.write_bytes((root/args.config).read_bytes()))
    log("inputs_verified",files=len(snap),mode=mode)
    for name in versions:
        for label in ("Persistence","Seasonal Persistence","LightGBM","LSTM"):
            run_final(name,label)
    for name in versions:
        for label in ("RF","GBM"):
            run_final(name,label)
        run_folds(name)
        run_final(name,"Stacking")
    log("training_complete",final_configs=len(versions)*7)

if __name__=="__main__":
    lock=(out/"training.lock").open("a+b")
    lock.seek(0); msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        with threadpool_limits(limits=4):
            main()
    except Exception:
        log("failed",detail=traceback.format_exc())
        raise
    finally:
        lock.close()
