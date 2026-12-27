"""Adapt previously audited features to each pollutant's observed target hours."""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from src.data.features import calendar, samples, tree_features, windows

def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def adapt(shared,im,obs,target,out,ic):
    dest=out/"features"
    src=pd.read_parquet(shared/"samples.parquet")
    mask=pd.read_parquet(im/"observed_mask.parquet")
    frame=obs.loc[mask.index]
    assert mask[target].equals(frame[target].notna())
    m,counts=samples(frame)
    extra=m.loc[m.index.difference(src.index)]
    key=digest(shared/"summary.json")+":"+target+":"+digest(Path(__file__))
    stamp=dest/"summary.json"
    if stamp.exists():
        old=json.loads(stamp.read_bytes())
        assert old["key"]==key and all(digest(dest/k)==v for k,v in old["files"].items())
        return dest,m
    dest.mkdir(exist_ok=True,parents=True)
    m.to_parquet(dest/"samples.parquet")
    pos=m.target_position.to_numpy()
    marks=calendar(frame.index).to_numpy(np.float32)
    np.savez_compressed(dest/"sequence_context.npz",history_calendar=windows(marks,pos),target_calendar=marks[pos],
                        history_missing=~windows(mask,pos))
    fit=frame.loc[frame.split=="train","y_true"].dropna().to_frame()
    ys=MinMaxScaler().fit(fit)
    assert ys.n_samples_seen_==len(fit)
    for n in ic["seeds"]:
        d=dest/n; d.mkdir(exist_ok=True)
        src_d=shared/n
        meta=json.loads((src_d/"manifest.json").read_bytes())
        data_file=im/(("mean_imputed" if n=="mean" else n.replace("mice_","mice_imputed_"))+".parquet")
        assert digest(data_file)==meta["provenance"]["imputed_sha256"]
        assert all(digest(src_d/k)==v for k,v in meta["outputs"].items())
        values=pd.read_parquet(data_file)
        tr=pd.read_parquet(src_d/"tree.parquet")
        if len(extra): tr=pd.concat([tr,tree_features(values,mask,extra)])
        tr=tr.loc[m.index]; assert np.isfinite(tr.to_numpy()).all()
        tr.to_parquet(d/"tree.parquet")
        xs=joblib.load(src_d/"input_scaler.joblib")
        with np.load(src_d/"sequence.npz") as original:
            old=original["x"]; x=np.empty((len(m),*old.shape[1:]),np.float32)
            idx=src.index.get_indexer(m.index); x[idx>=0]=old[idx[idx>=0]]
        if (idx<0).any(): x[idx<0]=windows(xs.transform(values).astype("float32"),pos[idx<0])
        y=ys.transform(m[["y_true"]]).astype("float32")
        np.testing.assert_allclose(ys.inverse_transform(y).ravel(),m.y_true,atol=1e-5)
        np.savez_compressed(d/"sequence.npz",x=x,y_scaled=y);joblib.dump(ys,d/"target_scaler.joblib")
        (d/"manifest.json").write_text(json.dumps(dict(target=target,source=meta["provenance"],input_scaler=str(src_d/"input_scaler.joblib"),
            reused_rows=int((idx>=0).sum()),additional_rows=int((idx<0).sum()),fit_targets=len(fit))),encoding="utf-8")
    files={p.relative_to(dest).as_posix():digest(p) for p in dest.rglob("*") if p.is_file()}
    stamp.write_text(json.dumps(dict(key=key,counts=counts,files=files),indent=2),encoding="utf-8")
    return dest,m
