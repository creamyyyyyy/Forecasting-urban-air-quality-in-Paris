"""Target-aware single-output core experiments on frozen measurement histories."""
from copy import deepcopy
from dataclasses import asdict
from time import perf_counter
import os
import json
from pathlib import Path
import importlib

from core_formal_inputs import (ROOT,OUT as PM,FEAT,IMP,VERSIONS,csv,read,rel,key,
                               hybrid,base,torch,np,pd,require)
from stage2 import joblib,publish,save_json,digest
from stage4_runtime import lightgbm
from src.models.informer import InformerConfig,Informer
from src.data.features import samples,calendar,windows,tree_features,fit_scalers,ROLL,CHANGES,CALENDAR
from src.training.hybrid import expanding_blocks
from src.evaluation.retention import scores
from sklearn.preprocessing import MinMaxScaler

E4=ROOT/"outputs/stage8_5_e4"
SUPPORTED_TARGETS={"PM2.5":"PM2_5","PM10":"PM10","NO":"NO","NO2":"NO2","CO":"CO"}
TARGETS=["NO","CO","PM10","NO2"]
TASKS=["base","fold1","fold2","fold3","a3"]
UNITS={t:"µg/m³" for t in SUPPORTED_TARGETS}
UNITS["CO"]="unresolved (mg/m³ or µg/m³)"
FROZEN=read(PM/"preparation/freeze.json")
def raw():
    return pd.read_csv(ROOT/"data/processed/hourly_cleaned.csv",parse_dates=["timestamp"],index_col="timestamp")
def masks():
    return pd.read_csv(ROOT/"data/processed/observed_mask.csv",parse_dates=["timestamp"],index_col="timestamp")
def labels(frame,target):
    col=SUPPORTED_TARGETS[target]
    mask=masks().loc[frame.index,col]
    require(mask.equals(frame[col].notna()),"Target mask: "+target)
    return samples(frame.assign(y_true=frame[col].where(mask),target_observed=mask))[0]
def imputed_file(v):
    return IMP/("mean_imputed.parquet" if v=="mean" else f"mice_imputed_{v[-2:]}.parquet")
def foldprep(v,task):
    return PM/"tasks"/v/task/f"fold_{task[-1]}"/"preprocessors.joblib"
def residual_inputs(tree,base_raw,channels,target):
    col=SUPPORTED_TARGETS[target]
    names=[f"{col}_lag1"]
    for field in channels:
        for width in ROLL:
            names.extend([f"{field}_mean{width}",f"{field}_std{width}"])
        for width in (6,24):
            names.extend([f"{field}_min{width}",f"{field}_max{width}"])
        if field==col:
            names.extend(f"{field}_change{h}" for h in CHANGES)
        names.extend(f"{field}_missing_lag{h}" for h in (1,2,3,6,12,24))
        names.append(f"{field}_missing_count24")
    require(tree.index.equals(base_raw.index),"base timestamps")
    x=tree[names+list(CALENDAR)].copy()
    x.insert(0,"predicted_change",base_raw-x[names[0]])
    x.insert(0,"y_pred_base_raw",base_raw)
    require(np.isfinite(x).all().all(),"A3 features")
    return x
def pq(path,f,index=False):
    publish(path,lambda p:f.to_parquet(p,index=index))
def taskdir(out,t,v,task):
    return out/t/"tasks"/v/task
def tags(target,v,model,freeze):
    exp=f"E4_{target}_{model}_{v}_{freeze['mode']}"
    return dict(target_pollutant=target,unit=UNITS[target],experiment_id=exp,run_id=exp+"_"+freeze["id"][:12],model_variant=model,model_name="Informer" if model=="A1" else "Informer-LightGBM",imputation_id=v,imputation_method="Mean" if v=="mean" else "MICE",imputation_seed=41+int(v[-2:]) if v in VERSIONS[1:] else None,seed=42,mode=freeze["mode"],config_id=freeze["id"])
def forecast(targets,raw,identity,delta=None):
    f=targets[["y_true","split","forecast_origin"]].copy()
    f["y_pred_base_raw"]=np.asarray(raw,dtype=float)
    f["y_pred_base"]=f.y_pred_base_raw.clip(lower=0)
    f["residual_true"]=f.y_true-f.y_pred_base_raw
    f["residual_pred"]=np.nan if delta is None else delta
    f["y_pred_raw"]=f.y_pred_base_raw if delta is None else f.y_pred_base_raw+delta
    f["y_pred"]=f.y_pred_raw.clip(lower=0)
    f["error"]=f.y_true-f.y_pred
    return f.assign(observed=True,abs_error=f.error.abs(),squared_error=f.error**2,abs_error_reduction=(f.y_true-f.y_pred_base).abs()-f.error.abs(),**identity)
def cap(ids,n):
    return ids if n is None else ids[:n]
def train_net(settings,arrays,train,val,dest,config_id):
    """Same optimizer, ordering, stochastic attention and early-stop criterion as stage five."""
    torch.manual_seed(settings["model_seed"])
    model=Informer(InformerConfig(**settings["model"]))
    opt=torch.optim.Adam(model.parameters(),lr=settings["lr"])
    checkpoint=dest/"last.pt"
    history,best,best_epoch=[],float("inf"),0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        require(state["config_id"]==config_id,"checkpoint identity")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        history,best,best_epoch,best_weights=(state[k] for k in ["history","best","best_epoch","best_weights"])
    patience=settings["experiment"]["patience"]
    for epoch in range(len(history)+1,settings["epoch_cap"]+1):
        if epoch-best_epoch>patience: break
        start=perf_counter()
        total=0.
        model.train()
        for batch in train[torch.randperm(len(train))].split(settings["batch_size"]):
            opt.zero_grad(set_to_none=True)
            output=model(*(a[batch] for a in arrays[:3]))
            loss=(output-arrays[3][batch]).square().mean()
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(batch)
        valid=float((base.predict(model,arrays,val,42)-arrays[3][val]).square().mean())
        require(np.isfinite([total,valid]).all(),"nonfinite loss")
        if valid<best:
            best,best_epoch,best_weights=valid,epoch,deepcopy(model.state_dict())
        history.append(dict(epoch=epoch,train_loss=total/len(train),val_loss=valid,learning_rate=settings["lr"],epoch_time_sec=perf_counter()-start,n_train=len(train),n_val=len(val),best_epoch_so_far=best_epoch,loss_name="MSE",loss_scale="fit target MinMax"))
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),history=history,best=best,best_epoch=best_epoch,best_weights=best_weights,config_id=config_id)
        publish(checkpoint,lambda path:torch.save(state,path))
        csv(dest/"epoch_history.csv",pd.DataFrame(history).assign(is_best_epoch=lambda g:g.epoch==best_epoch))
        print(dest.parent.parent.parent.name,dest.parent.name,dest.name,"epoch",epoch,valid,flush=True)
    publish(dest/"best.pt",lambda path:torch.save(dict(model=best_weights,model_config=settings["model"],epoch=best_epoch,config_id=config_id),path))
    model.load_state_dict(torch.load(dest/"best.pt",map_location="cpu",weights_only=True)["model"])
    return model,dict(actual_epochs=len(history),best_epoch=best_epoch,stop_reason="patience" if len(history)-best_epoch>=patience else "epoch_cap",train_sec=sum(h["epoch_time_sec"] for h in history),best_val_loss=best)
def network(out,target,v,task,frozen):
    dest=taskdir(out,target,v,task)
    settings=dict(FROZEN["settings"][v])
    smoke=frozen["mode"]=="smoke"
    if smoke: settings["epoch_cap"]=2
    channels=settings["channels"]
    frame=raw()
    all_labels=labels(frame,target)
    train_hours=frame.index[frame.split=="train"]
    if task=="base":
        fit=train_hours
        val=frame.index[frame.split=="validation"]
        block=frame.index[frame.split=="test"]
        filled=pd.read_parquet(imputed_file(v))
        xs=joblib.load(FEAT/v/"input_scaler.joblib")
        src=imputed_file(v)
    else:
        fit,val,block=list(expanding_blocks(train_hours))[int(task[-1])-1]
        src=foldprep(v,task)
        imp,xs,_=joblib.load(src)
        require(imp.fit_end==fit[-1] and imp.fit_start==fit[0] and imp.seed==settings["imputation_seed"],"fold identity")
        filled=imp.transform(frame.loc[:block[-1],channels])
    assert filled.columns.tolist()==channels and filled.index.equals(frame.loc[:block[-1]].index)
    assert xs.n_samples_seen_==len(fit)
    np.testing.assert_allclose(xs.data_min_,filled.loc[fit].min())
    np.testing.assert_allclose(xs.data_max_,filled.loc[fit].max())
    yfit=frame.loc[fit,SUPPORTED_TARGETS[target]].dropna().to_frame("y_true")
    ys=MinMaxScaler().fit(yfit)
    publish(dest/"target_scaler.joblib",lambda path:joblib.dump(ys,path))
    evals=all_labels.loc[:block[-1]]
    ids=[np.flatnonzero(evals.index.isin(hours)) for hours in (fit,val,block)]
    if smoke: ids=[i[:n] for i,n in zip(ids,[64,32,48])]
    evals=evals.iloc[np.concatenate(ids)].copy()
    train,internal,predict_ids=[torch.from_numpy(np.flatnonzero(evals.index.isin(hours))) for hours in (fit,val,block)]
    pos=evals.target_position.to_numpy()
    marks=calendar(filled.index).to_numpy(np.float32)
    marks[:,4]/=settings["calendar_month_divisor"]
    arrays=tuple(torch.from_numpy(a) for a in (windows(xs.transform(filled).astype(np.float32),pos),windows(marks,pos),marks[pos],ys.transform(evals[["y_true"]]).astype(np.float32)[:,:,None]))
    assert (filled.index[pos-24]==evals.window_start).all() and (filled.index[pos-1]==evals.forecast_origin).all()
    np.testing.assert_allclose(ys.inverse_transform(arrays[-1].numpy().reshape(-1,1)).ravel(),evals.y_true,rtol=2e-6,atol=1e-5)
    proof=base.preflight(InformerConfig(**settings["model"]),arrays,train,42)
    meta=dict(target_pollutant=target,imputation_id=v,task=task,fit_start=str(fit[0]),fit_end=str(fit[-1]),internal_val_start=str(val[0]),internal_val_end=str(val[-1]),prediction_start=str(block[0]),prediction_end=str(block[-1]),n_train=len(train),n_val=len(internal),n_prediction=len(predict_ids),preprocessor_source=rel(src),target_scaler_count=len(yfit),target_min=float(ys.data_min_[0]),target_max=float(ys.data_max_[0]),target_channel=channels.index(SUPPORTED_TARGETS[target]),model=settings["model"],preflight=proof)
    save_json(dest/"settings.json",meta)
    model,summary=train_net(settings,arrays,train,internal,dest,key([frozen["id"],target,v,task]))
    outputs=[]
    timing={}
    for split,ids_ in ([("validation",internal),("test",predict_ids)] if task=="base" else [("oof",predict_ids)]):
        start=perf_counter()
        pred=hybrid.original_scale(model,arrays,ids_,ys,42)
        timing[split]=perf_counter()-start
        f=forecast(evals.iloc[ids_.numpy()],pred,tags(target,v,"A1",frozen)).assign(split=split,fold_id=None if task=="base" else int(task[-1]))
        outputs.append(f)
    f=pd.concat(outputs)
    pq(dest/"predictions.parquet",f.reset_index())
    tree=tree_features(filled,frame.loc[filled.index,channels].notna(),evals.loc[f.index])
    x=residual_inputs(tree,f.y_pred_base_raw,channels,target)
    pq(dest/"residual_inputs.parquet",x,index=True)
    return dict(**summary,inference_sec=timing,n_train=len(train),n_val=len(internal),unit=UNITS[target])
def residual(out,target,v,frozen):
    dest=taskdir(out,target,v,"a3")
    def load(task,name):
        return pd.read_parquet(taskdir(out,target,v,task)/name)
    folds=["fold1","fold2","fold3"]
    oof=pd.concat([load(f,"predictions.parquet") for f in folds]).set_index("timestamp")
    x=pd.concat([load(f,"residual_inputs.parquet") for f in folds])
    assert x.index.equals(oof.index) and x.index.is_unique
    np.testing.assert_array_equal(x.y_pred_base_raw,oof.y_pred_base_raw)
    np.testing.assert_array_equal(oof.y_true-oof.y_pred_base_raw,oof.residual_true)
    require((oof.y_true==raw().loc[oof.index,SUPPORTED_TARGETS[target]]).all(),"OOF truth")
    curves={}
    reg=lightgbm.LGBMRegressor(**FROZEN["residual_params"],verbosity=-1)
    tick=perf_counter()
    reg.fit(x,oof.residual_true,eval_set=[(x,oof.residual_true)],eval_names=["oof_train"],eval_metric="l1",callbacks=[lightgbm.record_evaluation(curves)])
    secs=perf_counter()-tick
    publish(dest/"residual.joblib",lambda p:joblib.dump(reg,p))
    pq(dest/"residual_training.parquet",x.assign(residual_true=oof.residual_true,residual_pred_train=reg.predict(x,validate_features=True),fold_id=oof.fold_id),index=True)
    loss=curves["oof_train"]["l1"]
    csv(dest/"tree_history.csv",pd.DataFrame(dict(iteration=np.arange(1,len(loss)+1),train_l1=loss)))
    csv(dest/"tree_importance.csv",pd.concat([pd.DataFrame(dict(feature_name=x.columns,importance_type=k,importance_value=reg.booster_.feature_importance(k))) for k in ["gain","split"]]))
    f=load("base","predictions.parquet").set_index("timestamp")
    features=load("base","residual_inputs.parquet")
    require(features.index.equals(f.index) and list(x)==list(features),"A3 aligned features")
    output=[]
    infer={}
    for split,g in f.groupby("split"):
        tick=perf_counter()
        delta=reg.predict(features.loc[g.index],validate_features=True)
        infer[split]=perf_counter()-tick
        output.append(forecast(g,g.y_pred_raw,tags(target,v,"A3",frozen),delta))
    merged=pd.concat(output).sort_index()
    pq(dest/"predictions.parquet",merged.reset_index())
    save_json(dest/"settings.json",dict(features=list(x),parameters=FROZEN["residual_params"],fit_target="OOF observed target minus unclipped base"))
    return dict(train_sec=secs,inference_sec=infer,n_train=len(oof),iterations=len(loss),unit=UNITS[target])

