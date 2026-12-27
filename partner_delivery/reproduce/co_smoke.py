"""CO-only supplement. Keep the original smoke validation and sample the three full OOF blocks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import train as pipeline
from common import *

def evenly(frame,n):
    return frame.iloc[np.linspace(0,len(frame)-1,min(n,len(frame)),dtype=int)]

def main():
    assert args.smoke and target=="CO"
    input_snapshot()
    dest=out.parent/"supplemental_smoke"
    folder=Path(__file__).resolve().parents[2]/"e2_baselines/checkpoints"
    full=obs.loc[obs.split=="train",ic["columns"]]
    pos=np.arange(len(full))
    eligible=pd.DataFrame(dict(target_position=pos,y_true=full.CO),index=full.index).loc[(pos>=24)&full.CO.notna()]
    checks=[]; folds=[]; metrics=[]; timestamps=[]
    val=sample.loc[valid]; idx=val.index
    for name in versions:
        oof=[]
        for i,block in enumerate(np.array_split(pos[len(pos)//2:],3),1):
            tr=evenly(eligible[eligible.target_position<block[0]],240)
            te=evenly(eligible[eligible.target_position.isin(block)],80)
            assert len(tr)==240 and len(te)==80 and tr.index.max()<te.index.min()
            prep=folder/name/f"fold_{i}"/"preprocess"; imp=joblib.load(prep/"imputer.joblib")
            assert read(prep/"complete.json")["files"]["imputer.joblib"]==sha(prep/"imputer.joblib")
            assert imp.fit_end==full.index[block[0]-1] and imp.seed==versions[name]
            raw=full.iloc[:block[-1]+1]; filled=imp.transform(raw)
            ft=tree_features(filled,raw.notna(),pd.concat([tr,te]))
            f=te[["y_true"]].copy()
            for b in ("RF","GBM"):
                model,_=pipeline.fit_tree(b,ft.loc[tr.index],tr.y_true)
                path=dest/name/f"fold_{i}"/(b+".joblib");dump(path,model)
                f[b]=model.predict(ft.loc[te.index])
                np.testing.assert_allclose(joblib.load(path).predict(ft.loc[te.index]),f[b])
            oof.append(f)
            folds.append(dict(version=name,fold=i,cutoff=str(imp.fit_end),start=str(full.index[block[0]]),
                         end=str(full.index[block[-1]]),train=len(tr),oof=len(te)))
            for part,s in [("train",tr),("oof",te)]:
                timestamps.append(s.assign(version=name,fold=i,role=part).reset_index())
            pq_out(dest/name/f"fold_{i}"/"oof.parquet",f)
        oo=pd.concat(oof);assert oo.index.is_unique and oo.index.max()<idx.min()
        tree=pd.read_parquet(tab/name/"tree.parquet").loc[idx]
        base={}
        for label in ("Persistence","Seasonal Persistence","RF","GBM","LightGBM","LSTM","Stacking"):
            d=pipeline.version_folder(name,label)
            if label!="Stacking":
                pipeline.run_final(name,label)
                old=pd.read_parquet(d/"predictions.parquet")
                assert old.index.equals(idx) and old.y_true.equals(val.y_true)
            if label in ("RF","GBM","LightGBM"):
                raw=joblib.load(d/"model.joblib").predict(tree)
                if label in ("RF","GBM"):base[label]=raw
            elif label=="Stacking":
                model,_=pipeline.fit_tree(label,oo[["RF","GBM"]],oo.y_true)
                path=dest/name/"Stacking.joblib";dump(path,model)
                raw=joblib.load(path).predict(pd.DataFrame(base,index=idx))
                np.testing.assert_allclose(raw,model.predict(pd.DataFrame(base,index=idx)))
            elif label=="LSTM":
                ck=torch.load(d/"model.pt",map_location="cpu",weights_only=True)
                net=models.LSTMRegressor(ck["channels"]);net.load_state_dict(ck["state_dict"])
                with np.load(tab/name/"sequence.npz") as seq,np.load(tab/"sequence_context.npz") as ctx:
                    x=models.sequence_input(seq["x"][valid],ctx["history_calendar"][valid],ctx["history_missing"][valid])
                raw=joblib.load(tab/name/"target_scaler.joblib").inverse_transform(models.predict_lstm(net,x)).ravel()
            else:
                file="mean_imputed" if name=="mean" else "mice_imputed_01"
                lag=1 if label=="Persistence" else 168
                raw=pd.read_parquet(im/(file+".parquet"),columns=["CO"]).CO.loc[idx-pd.Timedelta(hours=lag)].to_numpy()
            if label!="Stacking":np.testing.assert_allclose(raw,old.y_pred_raw,rtol=1e-6,atol=2e-6)
            p=val[["forecast_origin","y_true"]].assign(y_pred_raw=raw,y_pred=np.maximum(raw,0),model_name=label,imputation_id=name)
            pq_out(dest/name/(label.replace(" ","_")+".parquet"),p)
            m=scores(p.y_true,p.y_pred)
            assert np.isfinite([m["mae"],m["rmse"],m["r2"]]).all()
            metrics.append(dict(target=target,model_name=label,imputation_id=name,split="validation",unit=unit,**m))
            checks.append(dict(model=label,version=name,points=len(p)))
    csv_out(dest/"sample_selection.csv",pd.concat(timestamps));csv_out(dest/"metrics.csv",pd.DataFrame(metrics))
    assert len(checks)==14 and len(folds)==6
    json_out(dest/"logs/verification.json",dict(status="passed",metrics_recomputed=14,direct_configurations=checks,fold_checks=folds,
             completed_utc=now(),code_sha256=sha(Path(__file__)),mode="CO supplemental smoke",original_smoke_config_id=config_id))

if __name__=="__main__":
    with threadpool_limits(limits=4):main()
