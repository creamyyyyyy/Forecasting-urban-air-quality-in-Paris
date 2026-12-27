"""Consolidate frozen E5 predictions and compute the prespecified paired analyses."""
import argparse
import hashlib
import json
import warnings
from pathlib import Path
from collections import defaultdict
from importlib import import_module

runner = import_module("16_e5_lstm_lightgbm")
from e5_publish_target import MODEL, make_tables
import s9_common as s9
from s9_bootstrap import draw_starts, block_sums, differences, LENGTH
from s9_training import feature_group
from e5_preflight import OUT, ROOT, TARGETS, VERSIONS, FINAL, a3, csv, digest, np, pd, read, require, save_json
from e4_models import pq
from stage2 import publish

REPORT = ROOT/"docs/stage9_5_e5_lstm_lightgbm_report.md"
OLD = ROOT/s9.DEST
INTEGRATED = "integrated/"
RES = "results/"
RA = "analysis/residual_analysis/"
EA = "analysis/ensemble_analysis/"
FA = "analysis/feature_importance/"
PA = "analysis/peak_analysis/"
ST = "analysis/statistical_tests/"
INDEX = ["target_pollutant","imputation_id","split"]
MAIN = ["mean","ensemble"]
INFORMER = "Informer-LightGBM"
REFS = ["LSTM", INFORMER, "LightGBM", "Persistence", "Random Forest"]
files = {}
sources = {}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def source(path):
    sources[path.relative_to(ROOT).as_posix()] = sha(path)
    return path


def hashed(paths):
    for k,v in paths.items():
        require(sha(ROOT/k)==v,f"Digest mismatch {k}")


def put(name, rows):
    path = OUT/name
    path.parent.mkdir(exist_ok=True,parents=True)
    table = pd.DataFrame(rows)
    require(not table.empty, f"Empty table {name}")
    if path.suffix==".parquet":
        pq(path,table)
    else:
        csv(path,table)
    files[name]=len(table)
    return table


def old(mod,name):
    return pd.read_csv(source(OLD/mod/(name+".csv")),float_precision="round_trip")


def ids(t):
    return "PM25" if t=="PM2.5" else t


def collect(name):
    tables=[]
    for t in TARGETS:
        p=OUT/RES/ids(t)/name
        tables.append(pd.read_csv(source(p),float_precision="round_trip"))
    return pd.concat(tables,ignore_index=True)


def integrate():
    rankings=collect("e5_model_rankings.csv")
    main_cols=pd.read_csv(FINAL.parent/"all_pollutants_summary.csv",nrows=0).columns
    def append_old(name,new):
        path=source(FINAL.parent/("all_pollutants_"+name+".csv"))
        prior=pd.read_csv(path,float_precision="round_trip")
        table=pd.concat([prior,new[prior.columns]],ignore_index=True)
        require(not table.duplicated(INDEX+["model_name"]).any(),"Repeated comparison")
        put(INTEGRATED+"all_pollutants_"+name+"_v2.csv",table)
        return table
    main=append_old("summary",rankings[rankings.model_name==MODEL][main_cols])
    single=append_old("single",collect("e5_single.csv"))
    require(len(main)==200 and len(single)==600,"Five-target coverage")
    keys=INDEX+["model_name"]
    pd.testing.assert_frame_equal(main.set_index(keys).sort_index(),rankings[main_cols].set_index(keys).sort_index())
    put(INTEGRATED+"model_rankings_v2.csv",rankings)
    put(INTEGRATED+"skill_scores_v2.csv",rankings[keys+["n","rmse","persistence_rmse","rmse_skill"]])
    put(INTEGRATED+"all_experiment_matrix_v2.csv",main.drop(columns=["split","n","mae","mse","rmse","r2"]).drop_duplicates())
    put(INTEGRATED+"cross_pollutant_average_rank_v2.csv",rankings.groupby(["model_name","imputation_id","split"])[["rmse_rank","mae_rank","r2_rank"]].mean().reset_index())
    wide=main.pivot(index=INDEX,columns="model_name",values="rmse")
    base=wide[["Informer","LSTM"]].rename(columns={"Informer":"informer_rmse","LSTM":"lstm_rmse"})
    base["lstm_rmse_reduction"]=base.informer_rmse-base.lstm_rmse
    base["lstm_improvement_pct"]=100*base.lstm_rmse_reduction/base.informer_rmse
    put(RES+"e5_base_model_comparison.csv",base.reset_index())
    benefits=[]
    for b,h in [("Informer",INFORMER),("LSTM",MODEL)]:
        d=wide[[b,h]].set_axis(["base_rmse","hybrid_rmse"],axis=1).assign(base_model=b,hybrid_model=h)
        d["rmse_reduction"]=d.base_rmse-d.hybrid_rmse
        d["improvement_pct"]=100*d.rmse_reduction/d.base_rmse
        benefits.append(d.reset_index())
    put(RES+"e5_residual_benefit.csv",pd.concat(benefits))
    timing=collect("e5_model_timing.csv").assign(model_name=MODEL,timing_scope="E5 incremental fit")
    inventory=pd.read_csv(source(OUT/"preflight/lstm_asset_inventory.csv"))
    previous=[]
    for asset in inventory.itertuples():
        t,v=asset.target,asset.version
        runs=[("LSTM","final",ROOT/asset.final_weight)]
        runs += [(INFORMER,task,a3(t,v,task)/"done.json") for task in ("base","fold1","fold2","fold3","a3")]
        for model,task,path in runs:
            path=path.with_name("complete.json") if model=="LSTM" else path
            meta=read(source(path))
            sec=meta["train_time_sec"] if model=="LSTM" else meta["train_sec"]
            previous.append(dict(target_pollutant=t,imputation_id=v,model_name=model,task=task,train_sec=sec,
                                 source_path=path.relative_to(ROOT).as_posix(),timing_scope="historical fit; reused LSTM final counted once"))
    put(RES+"e5_model_timing.csv",pd.concat([timing,pd.DataFrame(previous)],ignore_index=True))
    return rankings


def bootstrap(t, p, prior, starts):
    result=[]
    grid=s9.raw().query("split=='test'").index
    require(len(grid)==LENGTH,"Test grid")
    truth=s9.raw().loc[grid,s9.col(t)]
    for v in MAIN:
        g=p[(p.imputation_id==v)&(p.split=="test")].set_index("timestamp").sort_index()
        require(g.index.equals(truth.dropna().index),"Observed mask")
        np.testing.assert_array_equal(g.y_true,truth.dropna())
        ec=truth-g.y_pred.reindex(grid)
        for group,ref in zip("ABCDE",REFS):
            other=prior[(prior.imputation_id==v)&(prior.model_name==ref)&(prior.split=="test")].set_index("timestamp").sort_index()
            require(other.index.equals(g.index),"Paired grid")
            er=truth-other.y_pred.reindex(grid)
            terms=np.nan_to_num(np.column_stack([truth.notna(),truth,truth**2,ec.abs(),ec**2,er.abs(),er**2]))
            observed=differences(terms.sum(axis=0,keepdims=True))[0]
            for block in ([24,12,48,72] if group in "AB" else [24]):
                draws=np.vstack([differences(block_sums(terms,part,block)) for part in np.array_split(starts[block],25)])
                require(np.isfinite(draws).all() and len(draws)==5000,"Bootstrap validity")
                for j,metric in enumerate(["delta_rmse","delta_mae","delta_mse","delta_r2","relative_rmse_pct"]):
                    d=draws[:,j]
                    lo,hi=np.quantile(d,[.025,.975])
                    result.append(dict(comparison_id=f"{group}_{t}_{v}",comparison_group=group,target_pollutant=t,
                        candidate=MODEL,candidate_version=v,reference=ref,reference_version=v,metric=metric,
                        block_hours=block,observed=observed[j],bootstrap_mean=d.mean(),se=d.std(ddof=1),
                        ci_low=lo,ci_high=hi,direction="below_zero" if hi<0 else "above_zero" if lo>0 else "includes_zero",
                        valid_replicates=len(d),grid_hours=len(grid),valid_hours=len(g),seed=42))
    return result


def analyze_target(t,p,prior,bag):
    root=OUT/"tasks"/ids(t)
    q=s9.thresholds(t)[0]
    peak="peak_analysis"
    frozen=old(peak,"concentration_thresholds").set_index("target_pollutant").loc[t]
    for k,val in q.items(): np.testing.assert_allclose(val,frozen[k])
    cut=old(peak,"rapid_change_thresholds").set_index("target_pollutant").loc[t]
    np.testing.assert_allclose(s9.thresholds(t)[1],cut[["abs_delta_P50","abs_delta_P90"]].astype(float))
    high_cases=old(peak,"peak_case_catalog")
    events=old(peak,"high_concentration_events")
    inputs={}
    for v in VERSIONS:
        rp=root/v/"residual"
        train=pd.read_parquet(source(rp/"residual_training.parquet"))
        inputs[v]=train[["y_true","y_pred_base_raw","residual_true"]].copy()
        for model,folder in [(MODEL,rp),(INFORMER,a3(t,v,"a3"))]:
            imp=pd.read_csv(source(folder/"tree_importance.csv"))
            for kind,g in imp.groupby("importance_type"):
                tmp=g.assign(share=g.importance_value/g.importance_value.sum(),
                             feature_group=g.feature_name.map(lambda f:feature_group(f,t)))
                grouped=tmp.groupby("feature_group").share.agg(group_share="sum",average="mean",features="size")
                np.testing.assert_allclose(grouped.group_share.sum(),1)
                bag["importance"].extend(grouped.reset_index().assign(target_pollutant=t,model_name=model,
                        imputation_id=v,importance_type=kind).to_dict("records"))
    members=pd.concat([inputs[v].assign(scored=inputs[v].y_pred_base_raw.clip(lower=0)) for v in VERSIONS[1:]])
    mg=members.groupby(level=0)
    require(mg.size().eq(5).all(),"OOF ensemble coverage")
    inputs["ensemble"]=mg.mean()
    metrics_by_version={}
    labeled=s9.labels(t,p)
    for (v,split),g in labeled.groupby(["imputation_id","split"]):
        ids_=dict(target_pollutant=t,imputation_id=v,split=split,model_name=MODEL)
        metrics_by_version[v,split]=s9.metrics(g.y_true,g.y_pred)
        bag["quality"].append(dict(**ids_,**s9.metrics(g.residual_true,g.residual_pred),pearson=g.residual_true.corr(g.residual_pred)))
        hist=inputs[v]
        scored=hist.scored if v=="ensemble" else hist.y_pred_base_raw.clip(lower=0)
        limits=(hist.y_true-scored).abs().quantile([.5,.9]).to_numpy()
        g=g.assign(base_error=g.y_true-g.base_pred)
        g=g.assign(delta_ae=g.base_error.abs()-g.error.abs(),delta_se=g.base_error**2-g.error**2,
                   base_error_group=np.select([g.base_error.abs()<limits[0],g.base_error.abs()<limits[1]],["below_oof_P50","middle"],default="at_or_above_oof_P90"))
        if v not in MAIN: continue
        bag["changes"].append(g)
        for dim in ["overall","concentration_group","change_group","base_error_group"]:
            for cat,z in ([("all",g)] if dim=="overall" else g.groupby(dim)):
                a,b=np.sqrt((z.base_error**2).mean()),np.sqrt((z.error**2).mean())
                bag["contribution"].append(dict(**ids_,dimension=dim,group=cat,n=len(z),improved=(z.delta_ae>s9.TOL).mean(),
                    delta_se_sum=z.delta_se.sum(),delta_mse=z.delta_se.mean(),positive_se=z.delta_se.clip(lower=0).sum(),
                    negative_se=z.delta_se.clip(upper=0).sum(),base_rmse=a,hybrid_rmse=b,rmse_reduction=a-b))
        for dim,name in [("concentration_group","strata"),("change_group","rapid")]:
            for cat,z in g.groupby(dim):
                extra={}
                if name=="rapid":
                    extra["direction_accuracy"]=(np.sign(z.y_pred-z.y_true+z.delta)==np.sign(z.delta)).mean() if cat!="missing_predecessor" else np.nan
                bag[name].append(dict(**ids_,**{dim:cat},**s9.metrics(z.y_true,z.y_pred),**extra))
        for level in ["P80","P90","P95","P99"]:
            z=g[g.y_true>=q[level]]
            bag["high"].append(dict(**ids_,threshold=level,**s9.metrics(z.y_true,z.y_pred)))
        yes=g.y_true>=q["P95"]; pred=g.y_pred>=q["P95"]
        tp=(yes&pred).sum(); fp=(~yes&pred).sum(); fn=(yes&~pred).sum()
        bag["detect"].append(dict(**ids_,tp=tp,fp=fp,fn=fn,tn=(~yes&~pred).sum(),precision=s9.ratio(tp,tp+fp),
                                 recall=s9.ratio(tp,tp+fn),f1=s9.ratio(2*tp,2*tp+fp+fn)))
        for e in events[(events.target_pollutant==t)&(events.split==split)].itertuples():
            z=g[g.timestamp.between(pd.Timestamp(e.start),pd.Timestamp(e.end))].set_index("timestamp")
            peak_time=z.y_pred.idxmax()
            bag["events"].append(dict(**ids_,event_id=e.event_id,pred_peak=z.y_pred.max(),pred_peak_time=peak_time,
                amplitude_error=z.y_pred.max()-e.true_peak,timing_error_hours=(peak_time-pd.Timestamp(e.true_peak_time))/pd.Timedelta(hours=1),
                **s9.metrics(z.y_true,z.y_pred)))
        if split=="test":
            for c in high_cases[high_cases.target_pollutant==t].itertuples():
                z=g[g.timestamp.between(pd.Timestamp(c.start),pd.Timestamp(c.end))]
                bag["cases"].append(z[["timestamp","model_name","target_pollutant","imputation_id","split","y_true","y_pred","error"]].assign(case_id=c.case_id))
    for v,hist in inputs.items():
        for split,z in [("OOF",hist),*list(p[p.imputation_id==v].set_index("timestamp").groupby("split"))]:
            r=z.residual_true.sort_index()
            k=dict(target_pollutant=t,imputation_id=v,split=split,base_model="LSTM")
            bag["distribution"].append(dict(**k,**s9.descr(r)))
            hourly=r.asfreq("h")
            for lag in [1,3,6,12,24,48,168]:
                bag["acf"].append(dict(**k,lag=lag,n_pairs=(hourly.notna()&hourly.shift(lag).notna()).sum(),correlation=hourly.autocorr(lag)))
    for split,g in p.groupby("split"):
        wide=g.pivot(index="timestamp",columns="imputation_id",values="y_pred")
        dispersion=wide[VERSIONS[1:]].var(axis=1,ddof=0).mean()
        for metric in ["rmse","mse","mae","r2"]:
            sign=-1 if metric=="r2" else 1
            a=metrics_by_version["mean",split][metric]
            vals=[metrics_by_version[v,split][metric] for v in VERSIONS[1:]]
            b=np.mean(vals); c=metrics_by_version["ensemble",split][metric]
            if metric=="mse": np.testing.assert_allclose(b-c,dispersion,atol=1e-10)
            bag["decomp"].append(dict(target_pollutant=t,model_name=MODEL,split=split,metric=metric,M0=a,M1=b,M2=c,
                    G_member=sign*(a-b),G_ensemble=sign*(b-c),G_total=sign*(a-c),mean_member_variance=dispersion))


def analyses(rankings):
    bag=defaultdict(list)
    boot=[]
    starts={b:draw_starts(b) for b in [12,24,48,72]}
    for t in TARGETS:
        p=pd.read_parquet(source(OUT/RES/ids(t)/"e5_predictions.parquet"))
        prior=s9.points(t,True)
        analyze_target(t,p,prior,bag)
        boot.extend(bootstrap(t,p,prior,starts))
        print("Analyzed",t,flush=True)
    b=pd.DataFrame(boot)
    main=b.query("block_hours==24")
    require(main.comparison_id.nunique()==50 and len(b)==550,"Bootstrap registry")
    put(ST+"bootstrap_results.csv",main)
    put(ST+"bootstrap_block_sensitivity.csv",b.query("comparison_group in ['A','B']"))
    put(ST+"bootstrap_comparison_registry.csv",main.iloc[:,:7].drop_duplicates())
    old_res="residual_analysis"
    for k,name,folder in [("quality","residual_prediction_metrics",RA),("contribution","residual_error_contribution",RA),
                          ("strata","concentration_strata_metrics",PA),("rapid","rapid_change_metrics",PA),("high","high_concentration_metrics",PA),
                          ("detect","high_concentration_detection",PA),("decomp","ensemble_benefit_decomposition",EA),
                          ("acf","residual_acf",RA),("distribution","residual_distribution_summary",RA)]:
        mod={RA:old_res,EA:"ensemble_analysis",PA:"peak_analysis"}[folder]
        prior=old(mod,name)
        if k in ["quality","contribution"]: prior["model_name"]=INFORMER
        if k in ["acf","distribution"]: prior["base_model"]="Informer"
        fresh=pd.DataFrame(bag[k])
        if k=="distribution": fresh["fold_id"]="all"
        if k=="decomp":
            for gain,pc in [("G_total","total_pct"),("G_member","member_pct"),("G_ensemble","ensemble_pct")]:
                fresh[pc]=100*fresh[gain]/fresh.M0.abs()
        if k=="rapid":
            cols=INDEX+["change_group"]
            fresh=fresh.merge(prior[prior.model_name=="Informer"][cols+["rmse"]].rename(columns={"rmse":"informer_rmse"}),on=cols,validate="one_to_one")
            fresh["rmse_reduction_vs_informer"]=fresh.informer_rmse-fresh.rmse
        put(folder+name+".csv",pd.concat([prior,fresh],ignore_index=True))
    put(FA+"feature_group_importance.csv",bag["importance"])
    put(RA+"residual_error_changes.parquet",pd.concat(bag["changes"]))
    put(PA+"peak_case_series.parquet",pd.concat(bag["cases"]))
    put(PA+"event_level_model_metrics.csv",bag["events"])
    for row in main.query("metric=='delta_rmse'").itertuples():
        paired=rankings[(rankings.target_pollutant==row.target_pollutant)&(rankings.split=="test")&(rankings.imputation_id==row.candidate_version)].set_index("model_name")
        np.testing.assert_allclose(row.observed,paired.at[MODEL,"rmse"]-paired.at[row.reference,"rmse"],atol=1e-10)


def build():
    identity=runner.check_freeze()
    for t in TARGETS:
        path=OUT/RES/ids(t)
        receipt=read(source(path/"audit.json"))
        require(receipt["freeze_sha256"]==identity,"Target configuration")
        hashed(receipt["sources"])
        for name,h in receipt["files"].items():
            require(sha(path/name)==h,name)
        tables,inputs=make_tables(t,identity)
        require(inputs==receipt["sources"],"Validated sources")
        pd.testing.assert_frame_equal(tables["e5_predictions.parquet"],pd.read_parquet(path/"e5_predictions.parquet"))
    rankings=integrate()
    analyses(rankings)
    historical=read(OLD/"delivery.json")["files"]
    for p,h in sources.items():
        if p in historical: require(h==historical[p],p)
    save_json(OUT/"analysis/analysis_receipt.json",dict(freeze_sha256=identity,sources=sources,
             outputs={p:dict(rows=n,sha256=sha(OUT/p)) for p,n in files.items()}))


if __name__=="__main__":
    with runner.writer(OUT/"analysis"):
        build()
