"""Paired moving blocks on the complete 1752-hour source-clock test grid."""
from s9_common import *

LENGTH=1752
def draw_starts(hours):
    rng=np.random.default_rng(42)
    return rng.integers(0,LENGTH-hours+1,size=(5000,int(np.ceil(LENGTH/hours))))

def block_sums(x,starts,block):
    prefix=np.vstack([np.zeros(x.shape[1]),np.cumsum(x,axis=0)])
    widths=np.full(starts.shape[1],block)
    widths[-1]=LENGTH-block*(len(widths)-1)
    return (prefix[starts+widths]-prefix[starts]).sum(axis=1)

def differences(s):
    n,sy,sy2,abs_c,sq_c,abs_r,sq_r=s.T
    mse_c=sq_c/n;mse_r=sq_r/n
    rc=np.sqrt(mse_c);rr=np.sqrt(mse_r)
    den=sy2/n-(sy/n)**2
    return np.column_stack((rc-rr,(abs_c-abs_r)/n,mse_c-mse_r,np.divide(mse_r-mse_c,den,out=np.full_like(den,np.nan),where=den>0),100*np.divide(rc-rr,rr,out=np.full_like(rr,np.nan),where=rr>0)))

def registry(t):
    hybrid="Informer-LightGBM"; rf="Random Forest"; gb="Gradient Boosting"
    for m in MODELS: yield "A",m,"ensemble",m,"mean"
    for v in MAIN: yield "B",hybrid,v,"Informer",v
    if t=="PM2.5":
        yield "C","A2","ensemble","Informer","ensemble"
        yield "C",hybrid,"ensemble","A2","ensemble"
    for c,r in [(rf,"Persistence"),("LightGBM","Persistence"),(hybrid,"Persistence"),(hybrid,"LightGBM")]:yield "D",c,"ensemble",r,"ensemble"
    if t in ["NO","CO"]:
        for r in [rf,gb,"simple_average"]:yield "E","Stacking","ensemble",r,"ensemble"

def statistical_tests():
    mod="statistical_tests"; reg=[]; result=[]; acfs=[]
    fingerprint=digest(Path(__file__))+digest(DEST/"frozen_inputs.json")+digest(DEST/"analysis_config.json")+digest(Path(__file__).with_name("s9_common.py"))
    code=hashlib.sha256(fingerprint.encode()).hexdigest()
    grid=pd.date_range("2023-10-20",periods=LENGTH,freq="h")
    starts={b:draw_starts(b) for b in CONFIG["block_hours"]}
    scores=pd.read_csv(OUT/"all_pollutants_all_metrics.csv").query("split=='test'").set_index(["target_pollutant","model_name","imputation_id"])
    for t in TARGETS:
        p=points(t,True).query("split=='test'")
        wide=p.pivot(index="timestamp",columns=["model_name","imputation_id"],values="y_pred")
        y=raw()[col(t)].reindex(grid)
        require(wide.index.equals(y.dropna().index),"bootstrap valid hourly mask")
        if t=="PM2.5":
            a=pd.read_parquet(PM/"predictions.parquet",filters=[("model_variant","=","A2"),("imputation_id","=","ensemble"),("split","=","test")]).set_index("timestamp")
            wide["A2","ensemble"]=a.y_pred
        wide["simple_average","ensemble"]=(wide["Random Forest","ensemble"]+wide["Gradient Boosting","ensemble"])/2
        for grp,c,v,r,w in registry(t):
            cid=f"{grp}_{t}_{c}_{v}_vs_{r}_{w}"
            key=dict(comparison_id=cid,comparison_group=grp,target_pollutant=t,candidate=c,candidate_version=v,reference=r,reference_version=w)
            reg.append(key)
            ec=y-wide[c,v].reindex(grid); er=y-wide[r,w].reindex(grid)
            require(ec.notna().equals(y.notna()) and er.notna().equals(y.notna()),cid)
            terms=np.nan_to_num(np.column_stack([y.notna(),y,y*y,ec.abs(),ec*ec,er.abs(),er*er]))
            original=differences(terms.sum(axis=0,keepdims=True))[0]
            def ref_rmse(model,version):
                if model=="simple_average":return np.sqrt(np.nanmean((y-wide[model,version])**2))
                if model=="A2":return pd.read_csv(PM/"e3_ablation.csv").query("model_variant=='A2' and split=='test' and imputation_id=='ensemble'").rmse.item()
                return scores.loc[(t,model,version),"rmse"]
            require(abs(original[0]-(ref_rmse(c,v)-ref_rmse(r,w)))<=TOL,cid+" formal delta")
            loss=ec**2-er**2
            for lag in range(1,169):
                old=loss.shift(lag)
                acfs.append(dict(**key,lag=lag,n_pairs=(loss.notna()&old.notna()).sum(),correlation=loss.corr(old)))
            cache_path=DEST/"bootstrap_cache"/(cid+".json")
            if cache_path.is_file() and obj(cache_path)["fingerprint"]==code:
                result.extend(obj(cache_path)["rows"]);continue
            records=[]
            for block in ([24,12,48,72] if grp in ["B","D"] else [24]):
                draws=np.vstack([differences(block_sums(terms,part,block)) for part in np.array_split(starts[block],50)])
                for i,metric in enumerate(["delta_rmse","delta_mae","delta_mse","delta_r2","relative_rmse_pct"]):
                    d=draws[:,i];require(np.isfinite(d).all(),cid)
                    low,high=np.quantile(d,[.025,.975])
                    records.append(dict(**key,metric=metric,block_hours=block,observed=float(original[i]),bootstrap_mean=d.mean(),se=d.std(ddof=1),ci_low=low,ci_high=high,direction="below_zero" if high<0 else "above_zero" if low>0 else "includes_zero",valid_replicates=len(d),valid_hours=int(y.count()),grid_hours=LENGTH))
            dump(cache_path,dict(fingerprint=code,rows=records));result.extend(records)
    f=pd.DataFrame(result)
    require(len(reg)==83 and len(f)==(83+90)*5,"bootstrap scope")
    save(mod,"bootstrap_comparison_registry.csv",reg);save(mod,"bootstrap_results.csv",f.query("block_hours==24"));save(mod,"bootstrap_block_sensitivity.csv",f.query("comparison_group in ['B','D']"));save(mod,"loss_difference_acf.csv",acfs)
    dump(DEST/mod/"bootstrap_validation.json",dict(comparisons=83,main_block=24,sensitivity_comparisons=30,sensitivity_lengths=[12,48,72],replicates=5000,seed=42,grid_hours=LENGTH,method="noncircular overlapping starts, final sampled block truncated to 1752 hours, paired observed mask",ci="pointwise percentile 95%",status="passed"))

