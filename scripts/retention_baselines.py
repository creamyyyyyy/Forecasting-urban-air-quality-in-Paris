"""Read-only extraction from stage-four smoke predictions and saved estimators."""
import numpy as np
import pandas as pd
from stage2 import joblib
from stage4_runtime import torch
from src.evaluation.retention import scores


def baseline_tables(a):
    root=a.root/"outputs/baselines/smoke"
    feat=a.root/"outputs/features/smoke"
    cfg=a.json(root/"run_config.json")
    samples=pd.read_parquet(feat/"samples.parquet")
    data_config=a.json("outputs/imputation/smoke/run_config.json")
    target=a.frame.loc[data_config["fit_first"]:data_config["fit_last"],"y_true"].dropna()
    cut=target.quantile([.25,.5,.75,.90,.95])
    metrics=pd.read_csv(root/"model_metrics.csv")
    collect={name:[] for name in ["epochs","runs","history","bounds","oof","fold_metrics","importance",
                                   "forests","pred","metrics","groups","peaks"]}
    def add(category, rows, tags):
        collect[category].append(pd.DataFrame(rows).assign(**tags))
    for version,seed in cfg["versions"].items():
        dest=root/version
        stamp=a.json(dest/"manifest.json")
        common=dict(imputation_method="Mean" if seed is None else "MICE",imputation_id=version,
                    imputation_seed=seed,seed=42,config_id=stamp["key"],mode="smoke",run_id="stage4_smoke")
        df=pd.read_csv(dest/"predictions.csv",parse_dates=["forecast_origin","timestamp"])
        tree=pd.read_parquet(feat/version/"tree.parquet")
        valid=samples[samples.split=="validation"]
        base=df.pivot(index="timestamp",columns="model_name",values="y_pred_raw")[["RF","GBM"]]
        oof=pd.read_csv(dest/"stack_oof.csv",parse_dates=["timestamp","fit_last"])
        ck=torch.load(dest/"lstm.pt",weights_only=True,map_location="cpu")
        log=pd.read_csv(dest/"lstm_epochs.csv")
        improved=log.validation_mse_scaled.eq(log.validation_mse_scaled.cummin()) & (
            log.validation_mse_scaled.lt(log.validation_mse_scaled.cummin().shift(fill_value=np.inf)))
        best=log.epoch.where(improved).ffill().astype(int)
        assert best.iloc[-1]==ck["best_epoch"]==stamp["best_epoch"]
        def tags(model, **extra):
            return {**common,"model_name":model,"experiment_id":f"smoke_{version}_{model.replace(' ','_')}",**extra}
        epochs=log.rename(columns={"train_mse_scaled":"train_loss","validation_mse_scaled":"val_loss","elapsed_seconds":"epoch_time_sec"})
        add("epochs",epochs.assign(loss_name="MSE",loss_scale="target_train_MinMax",learning_rate=.001,
              is_best=improved,best_epoch_so_far=best,early_stop_counter=log.epoch-best,n_train=stamp["fit_samples"],
              n_val=stamp["val_samples"]),tags("LSTM",split="validation"))
        for model,g in df.groupby("model_name"):
            key=tags(model,split="validation")
            g=g.set_index("timestamp")
            assert g.index.equals(valid.index) and g.is_observed.all()
            assert (g.forecast_origin==g.index-pd.Timedelta(hours=1)).all()
            np.testing.assert_allclose(g.y_true,a.frame.loc[g.index,"y_true"])
            np.testing.assert_allclose(g.y_pred,g.y_pred_raw.clip(lower=0))
            np.testing.assert_allclose(g.error,g.y_true-g.y_pred)
            calc=scores(g.y_true,g.y_pred)
            m=metrics[(metrics.imputation_id==version)&(metrics.model_name==model)].iloc[0]
            np.testing.assert_allclose([m.n_samples,m.mae,m.rmse,m.r2],[calc[n] for n in ("n","mae","rmse","r2")])
            add("metrics",[dict(m,unit="µg/m³")],key)
            add("pred",g.reset_index().assign(squared_error=g.error.to_numpy()**2),key)
            file={"RF":"RF.joblib","GBM":"GBM.joblib","LightGBM":"LightGBM.joblib","Stacking":"stack_meta.joblib","LSTM":"lstm.pt"}.get(model)
            add("runs",[dict(stage="final",train_start=None,train_end=None,epochs=len(log) if model=="LSTM" else None,
                best_epoch=ck["best_epoch"] if model=="LSTM" else None,stop_reason=("patience" if len(log)-ck["best_epoch"]>=5 else "epoch_cap") if model=="LSTM" else None,
                train_first=data_config["fit_first"],train_last=data_config["fit_last"],val_first=data_config["validation_first"],
                val_last=data_config["validation_last"],n_train=stamp["fit_samples"] if file else None,n_val=len(g),
                train_sec=m.train_time_sec,inference_sec=m.inference_time_sec,parameters=sum(t.numel() for t in ck["state_dict"].values()) if model=="LSTM" else None,
                model_file=(dest/file).relative_to(a.root).as_posix() if file else None,config_file="outputs/baselines/smoke/run_config.json",
                hardware="CPU",threads=4,timing_scope="includes fold preprocessing and shared bases" if model=="Stacking" else "excludes preprocessing")],key)
            previous=a.frame.y_true.shift().reindex(g.index)
            change=np.sign(g.y_true-previous).map({-1:"down",0:"flat",1:"up"}).fillna("unknown")
            bins=pd.cut(g.y_true,[-np.inf,*np.unique(cut.loc[[.25,.5,.75]]),np.inf]).astype(str)
            has_missing=a.frame[a.cols].isna().any(axis=1).rolling(24,min_periods=24).max().shift().reindex(g.index)
            for kind,labels in [("hour",g.index.hour),("weekday",g.index.day_of_week),("month",g.index.month),
                                ("train_quartile",bins),("change_direction",change),("missing_history24",has_missing)]:
                for value,part in g.groupby(labels):
                    add("groups",[dict(group_type=kind,group_value=str(value),small_group=len(part)<30,
                                      **scores(part.y_true,part.y_pred))],key)
            for q in [.9,.95]:
                part=g[g.y_true>=cut[q]]
                add("peaks",[dict(quantile=q,threshold=cut[q],underestimate_fraction=(part.error>0).mean(),
                                  **scores(part.y_true,part.y_pred))],key)
        for fd in sorted(dest.glob("fold_*")):
            fold=int(fd.name[5:])
            meta=a.json(fd/"manifest.json")
            part=oof[oof.fold==fold]
            assert len(part)==meta["predictions"] and (part.fit_last<part.timestamp).all()
            assert part.timestamp.between(meta["block_first"],meta["block_last"]).all() and part.timestamp.is_unique
            np.testing.assert_allclose(part.y_true,a.frame.loc[part.timestamp,"y_true"])
            add("bounds",[dict(fit_start=meta["fit_first"],fit_end=meta["fit_last"],internal_val_start=None,
                internal_val_end=None,prediction_start=meta["block_first"],prediction_end=meta["block_last"],
                n_train=meta["fit_samples"],n_oof_valid=len(part),best_epoch=None,preprocessor_fit_cutoff=meta["fit_last"])],
                tags("Stacking",fold_id=fold,config_id=meta["key"],split="train"))
            for model in ["RF","GBM"]:
                keys=tags(model,fold_id=fold,config_id=meta["key"],split="train",stage="stacking_oof")
                add("oof",part[["timestamp","y_true"]].assign(forecast_origin=part.timestamp-pd.Timedelta(hours=1),
                    y_pred_base_raw=part[model],residual_true=part.y_true-part[model],is_observed=True),keys)
                add("fold_metrics",[scores(part.y_true,part[model])],keys)
                add("runs",[dict(stage="oof",train_start=None,train_end=None,n_train=meta["fit_samples"],n_oof=len(part),
                    train_first=meta["fit_first"],train_last=meta["fit_last"],model_file=(fd/(model+".joblib")).relative_to(a.root).as_posix(),
                    config_file=(fd/"manifest.json").relative_to(a.root).as_posix(),hardware="CPU",threads=4)],{k:v for k,v in keys.items() if k!="stage"})
        for file in sorted(dest.rglob("*.joblib")):
            if file.stem=="imputer": continue
            est=joblib.load(file)
            model="Stacking" if file.stem=="stack_meta" else file.stem
            fold=None if file.parent==dest else int(file.parent.name[5:])
            keys=tags(model,fold_id=fold,stage="final" if fold is None else "stacking_oof",
                      config_id=a.json(file.parent/"manifest.json")["key"],split="train")
            names=list(est.feature_names_in_)
            types=({"gain":est.booster_.feature_importance("gain"),"split":est.booster_.feature_importance("split")}
                   if hasattr(est,"booster_") else {"impurity_decrease":est.feature_importances_})
            for typ,imp in types.items():
                ranked=pd.DataFrame(dict(feature_name=names,importance_type=typ,importance_value=imp))
                add("importance",ranked.assign(rank=ranked.importance_value.rank(ascending=False,method="min").astype(int)),keys)
            if model=="RF":
                depths=[t.tree_.max_depth for t in est.estimators_]
                add("forests",[dict(trees=len(depths),depth_min=min(depths),depth_mean=np.mean(depths),depth_max=max(depths))],keys)
                continue
            if model=="GBM":
                train_values=est.train_score_
                val_values=np.full(len(train_values),np.nan)
                if fold is None:
                    val_values=[np.mean((valid.y_true-v)**2) for v in est.staged_predict(tree.loc[valid.index])]
                    np.testing.assert_allclose(val_values[-1],np.mean((valid.y_true-base.GBM)**2))
                else:
                    block=oof[oof.fold==fold]
                    val_values[-1]=np.mean((block.y_true-block.GBM)**2)
                source="stored train_score; staged validation inference" if fold is None else "stored train_score; terminal OOF only"
            else:
                if model=="Stacking":
                    tx,ty=oof[names],oof.y_true
                    vx=base[names]
                else:
                    tr=samples[samples.split=="train"]
                    tx,ty=tree.loc[tr.index],tr.y_true
                    vx=tree.loc[valid.index]
                both=pd.concat([tx,vx])
                running=np.zeros(len(both)); train_values=[]; val_values=[]
                for i in range(est.booster_.num_trees()):
                    running+=est.booster_.predict(both,start_iteration=i,num_iteration=1,raw_score=True,num_threads=2)
                    train_values.append(np.mean((ty-running[:len(tx)])**2))
                    val_values.append(np.mean((valid.y_true-running[len(tx):])**2))
                expected=df[df.model_name==model].set_index("timestamp").loc[valid.index,"y_pred_raw"]
                np.testing.assert_allclose(running[len(tx):],expected,atol=1e-8)
                source="staged checkpoint inference"
            add("history",pd.DataFrame(dict(iteration=np.arange(1,len(train_values)+1),train_metric=train_values,
                 val_metric=val_values,metric_name="MSE",scale="(µg/m³)^2",source=source)),keys)
    outputs=[("epochs","training/epoch_history.csv","imputation_id epoch"),("runs","training/run_summary.csv","imputation_id model_name fold_id"),
             ("history","training/tree_history.csv","imputation_id model_name fold_id iteration"),
             ("forests","training/rf_summary.csv","imputation_id fold_id"),("bounds","oof/fold_boundaries.csv","imputation_id fold_id"),
             ("oof","oof/predictions.parquet","imputation_id model_name timestamp"),("fold_metrics","oof/fold_metrics.csv","imputation_id model_name fold_id"),
             ("importance","interpretability/tree_importance.csv","imputation_id model_name fold_id importance_type feature_name"),
             ("pred","evaluation/all_predictions.parquet","experiment_id timestamp"),("metrics","evaluation/model_metrics.csv","experiment_id"),
             ("groups","evaluation/error_groups.csv","experiment_id group_type group_value"),("peaks","evaluation/peak_diagnostics.csv","experiment_id quantile")]
    for section,path,pk in outputs:
        a.write(path,pd.concat(collect[section],ignore_index=True),pk)
    rows=[]
    for model,group in metrics.groupby("model_name"):
        m=group.set_index("imputation_id"); before,after=m.loc["mean"],m.loc["mice_01"]
        rows.append(dict(mode="smoke",model_name=model,split="validation",comparison="Mean to MICE_01",n=int(before.n_samples),
                    mae_decline=(before.mae-after.mae)/before.mae if before.mae else None,
                    rmse_decline=(before.rmse-after.rmse)/before.rmse if before.rmse else None,r2_difference=after.r2-before.r2))
    a.write("evaluation/comparison_deltas.csv",rows,"model_name comparison")
    a.write("evaluation/group_thresholds.csv",[dict(split="train",quantile=q,threshold=v,mode="smoke",
              fit_start=data_config["fit_first"],fit_end=data_config["fit_last"]) for q,v in cut.items()],"quantile")
