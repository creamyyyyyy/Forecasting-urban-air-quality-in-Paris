"""Independent on-disk readback of the formal output and checkpoints."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

def read_predictions(path):
    return pd.read_csv(path,parse_dates=["timestamp","forecast_origin"],float_precision="round_trip").set_index("timestamp")

def check():
    begin=perf_counter()
    assert read(out/"configs/frozen.json")["config_id"]==config_id
    metrics=pd.read_csv(out/"results/model_metrics.csv",float_precision="round_trip").set_index(["model_name","imputation_id","split"],verify_integrity=True)
    ids_expected=list(versions) if args.smoke else [*versions,"ensemble"]
    assert len(metrics)==len(ids_expected)*7*len(splits) and set(metrics.index)=={(m,n,s) for m in model_names for n in ids_expected for s in splits}
    idx=sample[sample.split.isin(splits)].index
    allp=pd.read_parquet(out/"visualization_data/evaluation/all_predictions.parquet").set_index(["experiment_id","timestamp"],verify_integrity=True)
    assert len(allp)==len(idx)*7*len(ids_expected)
    checked=[]; folds_checked=[]; values={}
    for n in versions:
        ids=sample.index.isin(idx)
        bundle=tab/n
        tree=pd.read_parquet(bundle/"tree.parquet").loc[idx]
        imfile="mean_imputed.parquet" if n=="mean" else n.replace("mice_","mice_imputed_")+".parquet"
        ys=pd.read_parquet(im/imfile)[target]
        base={}
        for model in ("Persistence","Seasonal Persistence","RF","GBM","LightGBM","LSTM","Stacking"):
            folder=out/"checkpoints"/n/model.replace(" ","_")
            if model in ("Persistence","Seasonal Persistence"):
                lag=read(folder/"rule.json")["lag_hours"]
                assert lag==(1 if model=="Persistence" else 168)
                raw=ys.loc[idx-pd.Timedelta(hours=lag)].to_numpy()
            elif model=="LSTM":
                ck=torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
                net=models.LSTMRegressor(ck["channels"]); net.load_state_dict(ck["state_dict"])
                h=pd.read_csv(folder/"epochs.csv",float_precision="round_trip")
                assert ck["best_epoch"]==h.loc[h.val_loss.idxmin(),"epoch"]==read(folder/"complete.json")["best_epoch"]
                with np.load(bundle/"sequence.npz") as seq,np.load(tab/"sequence_context.npz") as ctx:
                    x=models.sequence_input(seq["x"][ids],ctx["history_calendar"][ids],ctx["history_missing"][ids])
                    ys_scaled=seq["y_scaled"][ids]
                pred=models.predict_lstm(net,x)
                vv=sample.loc[idx,"split"].eq("validation").to_numpy()
                np.testing.assert_allclose(np.mean((pred[vv]-ys_scaled[vv])**2),h.val_loss.min(),atol=1e-8,rtol=1e-5)
                raw=joblib.load(bundle/"target_scaler.joblib").inverse_transform(pred).ravel()
            else:
                est=joblib.load(folder/"model.joblib")
                raw=est.predict(pd.DataFrame(base,index=idx) if model=="Stacking" else tree)
                if model in ("RF","GBM"): base[model]=raw
            p=read_predictions(out/"predictions"/(exp_id(n,model)+".csv"))
            assert p.index.is_unique and p.index.equals(idx) and p.forecast_origin.eq(idx-pd.Timedelta(hours=1)).all()
            assert p.y_true.equals(obs.loc[idx,"y_true"]) and p.is_observed.all() and p.seed.eq(42).all()
            np.testing.assert_allclose(raw,p.y_pred_raw,rtol=1e-6,atol=2e-6)
            np.testing.assert_array_equal(p.y_pred_raw.clip(lower=0),p.y_pred)
            checked.append(dict(model_name=model,imputation_id=n,rows=len(p),max_abs_raw_replay_diff=float(np.max(abs(raw-p.y_pred_raw)))))
            values[n,model]=p
        targets=sample[(sample.split=="train") & (sample.target_position>=ic["fit_rows"]//2)]
        timeline=obs[ic["columns"]].loc[ic["fit_first"]:ic["fit_last"]]
        for i,block in enumerate(np.array_split(np.arange(ic["fit_rows"]//2,ic["fit_rows"]),3),1):
            folder=out/"checkpoints"/n/f"fold_{i}"; prep=folder/"preprocess"
            m=read(prep/"complete.json")
            imp=joblib.load(prep/"imputer.joblib"); left,right=int(block[0]),int(block[-1])+1
            assert imp.fit_end==timeline.index[left-1] and imp.fit_start==timeline.index[0] and imp.seed==versions[n]
            np.testing.assert_allclose(imp.means,timeline.iloc[:left].mean())
            cut=timeline.iloc[:right]; sub=targets[targets.target_position.isin(block)]
            assert imp.fit_end<sub.index[0] and m["n_oof_valid"]==len(sub)
            filled=imp.transform(cut).drop(columns=imp.empty)
            xt=tree_features(filled,cut[filled.columns].notna(),sub)
            np.testing.assert_allclose(xt,pd.read_parquet(prep/"tree.parquet").loc[sub.index])
            for base_name in ("RF","GBM"):
                records=pd.read_parquet(folder/base_name/"oof.parquet")
                assert records.index.equals(sub.index) and records.y_true.equals(sub.y_true)
                pred=joblib.load(folder/base_name/"model.joblib").predict(xt)
                np.testing.assert_allclose(pred,records.y_pred_base_raw,rtol=1e-9,atol=1e-9)
                np.testing.assert_allclose(records.residual_true,sub.y_true-pred,rtol=1e-9,atol=1e-9)
            folds_checked.append(dict(imputation_id=n,fold_id=i,count=len(sub),fit_end=str(imp.fit_end),first_oof=str(sub.index.min())))
    for model in model_names:
        if not args.smoke:
            e=read_predictions(out/"predictions"/(exp_id("ensemble",model)+".csv"))
            for col in ("y_pred_raw","y_pred"):
                wide=pd.concat([values[n,model][col] for n in versions if n!="mean"],axis=1,join="outer")
                assert wide.shape==(len(idx),5) and wide.index.equals(e.index) and not wide.isna().any().any()
                np.testing.assert_allclose(wide.mean(axis=1),e[col],atol=1e-12,rtol=1e-12)
            values["ensemble",model]=e
        for n in ids_expected:
            p=values[n,model]
            assert p.y_true.equals(sample.loc[idx,"y_true"]) and p.index.equals(idx)
            master=allp.loc[exp_id(n,model)]
            assert master.index.equals(p.index)
            for col in ("y_pred_raw","y_pred","y_true","error","abs_error","squared_error"):
                np.testing.assert_array_equal(p[col],master[col])
            for split,g in p.groupby("split"):
                y=g.y_true.to_numpy(); yhat=g.y_pred.to_numpy(); err=y-yhat
                np.testing.assert_array_equal(g.error,err)
                np.testing.assert_array_equal(g.abs_error,abs(err))
                np.testing.assert_allclose(g.squared_error,err**2)
                assert g.index.equals(sample[sample.split==split].index)
                rec=metrics.loc[(model,n,split)]
                np.testing.assert_allclose([rec.n_samples,rec.mae,rec.rmse,rec.r2],
                    [len(y),np.abs(err).mean(),np.sqrt(np.mean(err*err)),1-np.dot(err,err)/np.sum((y-y.mean())**2)],rtol=1e-12,atol=1e-12)
    input_snapshot()
    json_out(out/"logs/verification.json",dict(status="passed",config_id=config_id,checked_utc=now(),direct_configurations=checked,
        fold_checks=folds_checked,ensemble_configurations=0 if args.smoke else 7,metrics_recomputed=len(metrics),point_predictions=len(allp),
        elapsed_sec=perf_counter()-begin))
    log("verification_complete",direct_models=len(checked),folds=len(folds_checked),metrics=len(metrics))

if __name__=="__main__":
    with threadpool_limits(limits=4): check()
