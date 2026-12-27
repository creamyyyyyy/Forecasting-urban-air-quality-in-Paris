"""Read-only, independent replay of saved E5 PM2.5 Mean smoke models."""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="4"

from e5_preflight import (AUD, OUT, ROOT, FROZEN, a3, base_prediction, baselines, calendar,
                          digest, fold_source, frame, joblib, np, official, pd, read, require,
                          sample, torch, treefile, windows)
from src.data.features import tree_features
from src.training.hybrid import residual_features


def verify():
    torch.set_num_threads(4)
    t,v="PM2.5","mean"
    run=OUT/"smoke/PM25/mean"
    freeze=read(OUT/"freeze.json")
    require(read(AUD/"preflight_audit.json")["freeze_sha256"]==digest(OUT/"freeze.json"),"Freeze changed")
    for p,h in freeze["inputs"].items():
        require(digest(ROOT/p)==h,p)
    channels=FROZEN["settings"][v]["channels"]
    tree=joblib.load(run/"residual/residual.joblib")
    cfg=read(a3(t,v,"a3")/"settings.json")
    require(list(tree.feature_name_)==cfg["features"],"Feature schema")
    require(all(tree.get_params()[k]==val for k,val in cfg["parameters"].items()),"Residual parameters")
    training=pd.read_parquet(run/"residual/residual_training.parquet")
    parts=[]
    for i in (1,2,3):
        dest=run/f"fold{i}"
        meta,prep,_=fold_source(t,v,i)
        imp,xs,_=joblib.load(prep)
        sx,sy=joblib.load(dest/"scalers.joblib")
        np.testing.assert_array_equal(sx.scale_,xs.scale_)
        raw=frame().loc[:meta["prediction_end"],channels]
        filled=imp.transform(raw)
        rows=sample(t).loc[meta["prediction_start"]:meta["prediction_end"]]
        oof=pd.read_parquet(dest/"oof.parquet")
        require(oof.index.equals(rows.index),"OOF coverage")
        positions=rows.target_position.to_numpy()
        x=baselines.sequence_input(windows(xs.transform(filled).astype(np.float32),positions),
                  windows(calendar(raw.index).to_numpy(np.float32),positions),windows(raw.isna(),positions))
        state=torch.load(dest/"best.pt",weights_only=True,map_location="cpu")
        log=pd.read_csv(dest/"epoch_history.csv")
        require(state["best_epoch"]==log.loc[log.validation_mse_scaled.idxmin(),"epoch"],"Early-stop weights")
        model=baselines.LSTMRegressor(state["channels"])
        model.load_state_dict(state["state_dict"])
        replay=sy.inverse_transform(baselines.predict_lstm(model,x)).ravel()
        np.testing.assert_array_equal(replay,oof.base_pred_raw)
        np.testing.assert_array_equal(rows.y_true-replay,oof.residual_true)
        rebuilt=residual_features(tree_features(filled,raw.notna(),rows),oof.base_pred_raw,channels)
        np.testing.assert_allclose(rebuilt,training.loc[rows.index,cfg["features"]],rtol=0,atol=1e-12)
        parts.append(oof)
    joined=pd.concat(parts,verify_integrity=True)
    require(training.index.equals(joined.index),"Residual label coverage")
    np.testing.assert_array_equal(joined.residual_true,training.residual_true)
    base=base_prediction(t,v)
    features=residual_features(pd.read_parquet(treefile(t,v)).loc[base.index],base.y_pred_raw,channels)
    final=pd.read_parquet(run/"residual/predictions.parquet")
    require(base.index.equals(final.index),"Final coverage")
    np.testing.assert_array_equal(tree.predict(features,validate_features=True),final.residual_pred)
    np.testing.assert_array_equal(np.maximum(base.y_pred_raw+final.residual_pred,0),final.y_pred)
    metrics=pd.read_csv(run/"residual/metrics.csv").set_index("split")
    persistence=official(t,v,"Persistence")
    for split,rows in final.groupby("split"):
        err=rows.y_true-rows.y_pred
        mse=np.mean(err**2)
        ref=np.sqrt(np.mean((rows.y_true-persistence.loc[rows.index,"y_pred"])**2))
        values=[len(rows),abs(err).mean(),mse,np.sqrt(mse),1-mse/rows.y_true.var(ddof=0),1-np.sqrt(mse)/ref]
        np.testing.assert_allclose(values,metrics.loc[split,["n","mae","mse","rmse","r2","skill_score"]])
    print(f"Read-only model replay passed: {len(training)} OOF, {len(final)} validation/test predictions.")


if __name__=="__main__":
    verify()

