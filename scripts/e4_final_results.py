"""Combine verified partitions and calculate descriptive paired comparisons."""
from e4_final_io import *

def collect(file, targets=TARGETS):
    return pd.concat([pd.read_csv(OUT/"validated"/t/file) for t in targets],ignore_index=True)

def write(name,df):
    csv(OUT/(name+".csv"),df)

def merge():
    require(pd.read_csv(AUD/"validation_errors.csv").empty,"validation errors")
    metrics=collect("metrics.csv")
    write("all_pollutants_all_metrics",metrics)
    for prefix,targets,matrix in [("e4",E4,"e4_experiment_matrix"),("all_pollutants",TARGETS,"all_experiment_matrix")]:
        f=metrics[metrics.target_pollutant.isin(targets)]
        require(len(f)==126*len(targets) and not f.duplicated(KEY).any(),"metrics matrix")
        write(prefix+"_single",f[f.imputation_id!="ensemble"])
        write(prefix+"_summary",f[f.imputation_id.isin(["mean","ensemble"])])
        write(matrix,f.drop(columns=["n","mae","mse","rmse","r2","split"]).drop_duplicates())
        dest=OUT/(prefix+"_predictions.parquet")
        tmp=dest.with_suffix(".partial")
        writer=None
        try:
            for t in targets:
                table=pq.read_table(OUT/"validated"/t/"predictions.parquet")
                if writer is None:
                    writer=pq.ParquetWriter(tmp,table.schema,compression="zstd")
                writer.write_table(table.cast(writer.schema))
        finally:
            if writer:
                writer.close()
        tmp.replace(dest)
    for src,dest in [("samples","pollutant_sample_counts"),("timestamps","evaluation_timestamps")]:
        write(dest,collect(src+".csv"))
    for name in ["ensemble_reconciliation","metric_reconciliation","stacking_oof_validation","residual_oof_validation"]:
        csv(AUD/(name+".csv"),collect(name+".csv",E4 if "oof" in name else TARGETS))
    write("e4_mice_metric_spread",metrics[metrics.target_pollutant.isin(E4)&metrics.imputation_id.isin(MICE)].groupby(["target_pollutant","split","model_name"])[["mae","mse","rmse","r2"]].agg(["min","max","mean","std"]).pipe(lambda d:d.set_axis(["_".join(c) for c in d.columns],axis=1)).reset_index())
    timings=[pd.read_csv(CORE/"results/model_timing.csv").assign(source_side="local",source_path=(CORE/"results/model_timing.csv").as_posix())]
    for t in E4:
        p=partner(t)/"visualization_data/training/run_summary.csv"
        timings.append(pd.read_csv(p).rename(columns={"target":"target_pollutant"}).assign(source_side="partner",source_path=p.as_posix()))
        p=partner(t)/"results/model_metrics.csv"
        cost=pd.read_csv(p)[["target","model_name","imputation_id","split","train_time_sec","inference_time_sec"]]
        cost=cost.rename(columns={"target":"target_pollutant"})
        cost["timing_scope"]="reported inclusive configuration cost; training repeated by evaluation split"
        timings.append(cost.assign(source_side="partner",source_path=p.as_posix()))
    write("e4_model_timing",pd.concat(timings,ignore_index=True))
    paths=OUT/"all_pollutants_predictions.parquet"
    mapping=pd.read_parquet(paths,columns=["original_model_name","model_variant","model_name","source_side"]).drop_duplicates()
    write("model_name_mapping",mapping)
    count=metrics.groupby(["target_pollutant","source_side"]).agg(actual_rows=("n","sum"),metric_rows=("n","size"),configurations=("experiment_id","nunique")).reset_index()
    samples=collect("samples.csv").query("split!='train'").groupby("target_pollutant").n.sum()
    count["expected_rows"]=count.target_pollutant.map(samples)*count.source_side.map({"local":14,"partner":49})
    count["passed"]=count.actual_rows==count.expected_rows
    require(count.passed.all(),"prediction counts")
    csv(AUD/"prediction_count_validation.csv",count)
    csv(AUD/"timestamp_mismatch_details.csv",pd.DataFrame(columns=[*KEY,"timestamp","issue"]))
    write("unit_mapping",[dict(target_pollutant=t,source_field=t.replace("PM2.5","PM2_5"),unit=unit(t),conversion_factor=1) for t in TARGETS])

GROUP=["target_pollutant","imputation_id","split"]

def rank(f):
    f=f.copy()
    per=f.groupby(GROUP)
    for k in ["mae","rmse","r2"]:
        f[k+"_rank"]=per[k].rank(method="min",ascending=k!="r2")
    base=f[f.model_name=="Persistence"][GROUP+["rmse"]].rename(columns={"rmse":"persistence_rmse"})
    f=f.merge(base,on=GROUP,validate="many_to_one")
    f["rmse_skill"]=1-f.rmse/f.persistence_rmse.replace(0,np.nan)
    return f

def analyze():
    main=rank(pd.read_csv(OUT/"all_pollutants_summary.csv",float_precision="round_trip"))
    rankdiff=main.pivot(index=["target_pollutant","model_name","split"],columns="imputation_id",values="rmse_rank")
    rankdiff["rank_improvement"]=rankdiff["mean"]-rankdiff.ensemble
    main=main.merge(rankdiff[["rank_improvement"]],on=["target_pollutant","model_name","split"])
    write("model_rankings",main)
    write("skill_scores",main[KEY+["n","rmse","persistence_rmse","rmse_skill"]])
    across=["model_name","imputation_id","split"]
    g=main.assign(win=main.rmse_rank==1,positive_skill=main.rmse_skill>0).groupby(across)
    write("model_win_counts",g.win.sum().reset_index(name="wins"))
    write("cross_pollutant_average_rank",g[["mae_rank","rmse_rank","r2_rank"]].mean().reset_index())
    write("cross_pollutant_model_comparison",g.agg(mean_rank=("rmse_rank","mean"),mean_skill=("rmse_skill","mean"),median_skill=("rmse_skill","median"),positive_skill_count=("positive_skill","sum")).reset_index())
    def paired(key,a,b):
        shared=[i for i in KEY if i!=key]
        cols=shared+["mae","rmse","r2","rmse_rank"]
        return main[main[key]==a][cols].merge(main[main[key]==b][cols],on=shared,suffixes=("_before","_after"),validate="one_to_one")
    def benefit(d):
        for k in ["mae","rmse"]:
            d[k+"_reduction"]=d[k+"_before"]-d[k+"_after"]
            d[k+"_reduction_pct"]=100*d[k+"_reduction"]/d[k+"_before"].replace(0,np.nan)
        d["r2_change"]=d.r2_after-d.r2_before
        return d
    mice=benefit(paired("imputation_id","mean","ensemble"))
    for dim in ["target_pollutant","model_name"]:
        gg=mice.groupby([dim,"split"]).rmse_reduction_pct
        mice[dim+"_improved_count"]=gg.transform(lambda x:(x>0).sum())
        for k in ["min","median","max"]:
            mice[dim+"_pct_"+k]=gg.transform(k)
    write("mice_benefit_by_pollutant",mice)
    residual=benefit(paired("model_name","Informer","Informer-LightGBM"))
    compare=benefit(paired("model_name","Stacking","Informer-LightGBM"))
    compare["rank_improvement"]=compare.rmse_rank_before-compare.rmse_rank_after
    for model in ["Random Forest","Gradient Boosting","LightGBM","Informer"]:
        compare=compare.merge(main[main.model_name==model][GROUP+["rmse","rmse_rank"]].rename(columns={k:model+"_"+k for k in ["rmse","rmse_rank"]}),on=GROUP)
    write("hybrid_model_comparison",compare)
    times=collect("timestamps.csv")
    common=times.groupby(["split","timestamp"]).target_pollutant.nunique()
    common=pd.to_datetime(common[common==len(TARGETS)].index.get_level_values("timestamp"))
    supplemental=[]; changes=[]
    for t in TARGETS:
        p=pd.read_parquet(OUT/"validated"/t/"predictions.parquet",filters=[("imputation_id","in",["mean","ensemble"])])
        for (v,split),sub in p.groupby(["imputation_id","split"]):
            diff=sub[sub.model_name.isin(MODELS[-2:])].pivot(index="timestamp",columns="model_name",values="error").abs()
            change=diff.Informer-diff["Informer-LightGBM"]
            counters={}
            for name,mask in [("improved",change>0),("worsened",change<0),("unchanged",change==0)]:
                counters[name+"_n"]=mask.sum()
                counters[name+"_fraction"]=mask.mean()
            changes.append(dict(target_pollutant=t,imputation_id=v,split=split,**counters))
        for key,sub in p[p.timestamp.isin(common)].groupby(KEY):
            supplemental.append(dict(zip(KEY,key),**score(sub)))
    write("residual_benefit_by_pollutant",residual.merge(pd.DataFrame(changes),on=GROUP))
    s=rank(pd.DataFrame(supplemental)).merge(main[KEY+["n","mae","rmse","r2","rmse_skill","rmse_rank"]],on=KEY,suffixes=("","_formal"))
    for k in ["mae","rmse","r2","rmse_skill","rmse_rank"]:
        s[k+"_difference"]=s[k]-s[k+"_formal"]
    write("common_timestamp_metrics",s)
    write("common_timestamp_coverage",s[["target_pollutant","split","n","n_formal"]].drop_duplicates().assign(coverage=lambda x:x.n/x.n_formal))

