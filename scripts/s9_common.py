"""Read-only inputs and common definitions for the five-pollutant analysis."""
from e4_final_io import *
from datetime import datetime,timezone
from scipy import stats

OLD=Path("outputs/stage9_analysis")
DEST=OLD/"five_pollutants"
MAIN=["mean","ensemble"]
COLS=["wind_direction","wind_speed","visibility","temperature","sea_level_pressure","CO","PM10","PM2_5","NO","NO2"]
GROUP=["target_pollutant","model_name","imputation_id","split"]
CONFIG=dict(seed=42,bootstrap_replicates=5000,block_hours=[24,12,48,72],alpha=.05,shap_max=512,atol=TOL,threads=4)
def now(): return datetime.now(timezone.utc).isoformat()
def col(t): return t.replace("PM2.5","PM2_5")
@cache
def raw():
    f=pd.read_csv("data/processed/hourly_cleaned.csv",parse_dates=["timestamp"],index_col="timestamp")
    require(f.index.equals(pd.date_range("2023-01-01",periods=8760,freq="h")),"hour grid")
    mask=pd.read_csv("data/processed/observed_mask.csv",index_col=0,parse_dates=True)
    require((f[COLS].notna()==mask[COLS]).all().all(),"observation mask")
    return f
def points(t,main=False):
    filters=[("target_pollutant","=",t)]
    if main: filters.append(("imputation_id","in",MAIN))
    return pd.read_parquet(OUT/"all_pollutants_predictions.parquet",filters=filters)
def save(module,name,rows):
    path=DEST/module/name
    path.parent.mkdir(parents=True,exist_ok=True)
    f=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    tmp=path.with_suffix(".tmp")
    if path.suffix==".parquet": f.to_parquet(tmp,index=False,compression="zstd")
    else: f.to_csv(tmp,index=False)
    tmp.replace(path)
def read(p):
    return pd.read_parquet(p) if p.suffix==".parquet" else pd.read_csv(p)
def legacy(mod,name): return read(OLD/mod/name)
def ratio(x,y): return x/y if np.isfinite(y) and abs(y)>1e-14 else np.nan
def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p);e=y-p
    if not len(e): return dict(n=0,**dict.fromkeys(["mae","mse","rmse","r2","bias","under","over","median_ae","p90_ae","p95_ae"],np.nan))
    ae=np.abs(e); mse=np.mean(e**2)
    return dict(n=len(e),mae=ae.mean(),mse=mse,rmse=np.sqrt(mse),r2=1-ratio(mse,np.var(y)),bias=e.mean(),under=np.mean(e>0),over=np.mean(e<0),median_ae=np.median(ae),p90_ae=np.quantile(ae,.9),p95_ae=np.quantile(ae,.95))
def descr(s):
    s=pd.Series(s).dropna()
    return dict(n=len(s),mean=s.mean(),std=s.std(),min=s.min(),max=s.max(),**{f"p{v}":s.quantile(v/100) for v in [5,25,50,75,80,90,95,99]})
@cache
def thresholds(t):
    x=raw().query("split=='train'")[col(t)]
    q={f"P{i}":x.quantile(i/100) for i in [50,80,90,95,99]}
    frozen=obj(OLD/"peak_analysis/concentration_thresholds.json" if t=="PM2.5" else partner(t)/"visualization_data/evaluation/grouping_rules.json")["thresholds"]
    for k,v in frozen.items():
        key=k.replace("Q","P")
        if key in q: np.testing.assert_allclose(q[key],v,atol=TOL,rtol=0)
    return q,x.diff().abs().quantile([.5,.9]).tolist()
def labels(t,f):
    q,(lo,hi)=thresholds(t)
    f=f.copy()
    prev=raw()[col(t)].shift(1).reindex(pd.DatetimeIndex(f.timestamp)).to_numpy()
    d=f.y_true-prev
    f["delta"]=d
    f["concentration_group"]=np.select([f.y_true<q["P50"],f.y_true<q["P80"],f.y_true<q["P95"]],["low","ordinary","elevated"],default="high")
    f["change_group"]=np.select([d.isna(),(d.abs()>=hi)&(d>0),(d.abs()>=hi)&(d<0),d.abs()>=hi,d.abs()<=lo],["missing_predecessor","rapid_up","rapid_down","rapid_zero","stable"],default="ordinary")
    return f
def snapshot():
    expected={}
    for base in [PM,CORE,OUT,OLD]:
        for p,h in obj(base/"delivery.json")["files"].items():
            if base==OLD and p.startswith("scripts/"): continue
            expected[p]=h
        expected[(base/"delivery.json").as_posix()]=digest(base/"delivery.json")
    for r in pd.read_csv(OUT/"manifest.csv").itertuples():
        expected[r.relative_path]=r.sha256
    digest.cache_clear()
    bad=[p for p,h in expected.items() if not Path(p).is_file() or digest(Path(p))!=h]
    require(not bad,bad)
    return expected
def prepare():
    h=snapshot()
    snapshot_path=DEST/"frozen_inputs.json"
    if snapshot_path.exists(): require(h==obj(snapshot_path),"frozen inputs changed")
    dump(snapshot_path,h)
    dump(DEST/"analysis_config.json",CONFIG)
    print("verified",len(h),flush=True)
if __name__=="__main__": prepare()

