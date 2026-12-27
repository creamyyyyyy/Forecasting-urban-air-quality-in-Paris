from s9_common import *
from scipy.signal import correlate

def data_analysis():
    mod="data_analysis"; data=raw()
    records={k:[] for k in ["data_distribution_summary","monthly_statistics","hourly_statistics","weekday_statistics","acf_by_lag","pacf_by_lag","change_distribution","persistence_error_decomposition","lagged_feature_correlation"]}
    changes=[]
    for t in TARGETS:
        for split,g in data.groupby("split"):
            x=g[col(t)]; key=dict(target_pollutant=t,split=split,unit=unit(t))
            for name,by in [("monthly_statistics",x.index.month),("hourly_statistics",x.index.hour),("weekday_statistics",np.where(x.index.dayofweek<5,"weekday","weekend"))]:
                for bucket,s in x.groupby(by): records[name].append(dict(**key,bucket=bucket,**descr(s)))
            records["data_distribution_summary"].append(dict(**key,**descr(x),missing=x.isna().sum(),missing_rate=x.isna().mean(),skew=x.skew(),kurtosis=x.kurt(),iqr=x.quantile(.75)-x.quantile(.25),cv=ratio(x.std(),x.mean())))
            for lag in range(1,169):
                past=x.shift(lag)
                records["acf_by_lag"].append(dict(**key,imputation_id="observed",lag=lag,n=(x.notna()&past.notna()).sum(),acf=x.corr(past),method="pairwise Pearson on exact source hours"))
            for lag in [1,3,6]:
                d=x.diff(lag).dropna()
                changes.append(d.rename("delta").reset_index().assign(**key,lag=lag))
                records["change_distribution"].append(dict(**key,lag=lag,**descr(d),ma_change=d.abs().mean(),abs_p50=d.abs().median(),abs_p90=d.abs().quantile(.9),abs_p95=d.abs().quantile(.95),positive=(d>0).mean(),negative=(d<0).mean(),std_ratio=ratio(d.std(),x.std())))
            for v in VERSIONS[:-1]:
                path=Path("outputs/imputation")/("mean_imputed.parquet" if v=="mean" else f"mice_imputed_{v[-2:]}.parquet")
                y=pd.read_parquet(path,columns=[col(t)]).loc[x.index].iloc[:,0].to_numpy()
                y=y-y.mean()
                ac=correlate(y,y,method="fft")[len(y)-1:len(y)+168]/np.dot(y,y)
                coef=np.empty(0); variance=1.
                for lag in range(1,169):
                    reflection=(ac[lag]-np.dot(coef,ac[1:lag][::-1]))/variance
                    coef=np.r_[coef-reflection*coef[::-1],reflection]; variance*=1-reflection**2
                    rec=dict(**key,imputation_id=v,lag=lag,n=len(y)-lag)
                    records["acf_by_lag"].append(dict(**rec,acf=ac[lag],method="complete biased autocovariance / variance"))
                    records["pacf_by_lag"].append(dict(**rec,pacf=reflection,method="Levinson-Durbin"))
        f=points(t); f=f[f.model_name=="Persistence"].copy()
        f["history_observed"]=raw()[col(t)].shift().reindex(f.timestamp).notna().to_numpy()
        for (v,s,h),g in f.groupby(["imputation_id","split","history_observed"]):
            records["persistence_error_decomposition"].append(dict(target_pollutant=t,imputation_id=v,split=s,history_observed=h,**metrics(g.y_true,g.y_pred)))
        train=data.query("split=='train'")
        for var in COLS:
            for lag in [1,3,6,12,24]:
                h=train[var].shift(lag); x=train[col(t)]
                records["lagged_feature_correlation"].append(dict(target_pollutant=t,variable=var,lag=lag,n=(h.notna()&x.notna()).sum(),pearson=x.corr(h),spearman=x.corr(h,method="spearman")))
    for k,v in records.items(): save(mod,k+".csv",v)
    f=pd.DataFrame(records["data_distribution_summary"])
    f=f.merge(f.query("split=='train'")[["target_pollutant","mean","p95"]],on="target_pollutant",suffixes=("","_train"))
    save(mod,"split_distribution_comparison.csv",f.assign(mean_shift=f["mean"]-f.mean_train,p95_shift=f.p95-f.p95_train))
    save(mod,"concentration_changes.parquet",pd.concat(changes))
    for method in ["pearson","spearman"]:
        save(mod,method+"_correlation.csv",train[COLS].corr(method).rename_axis(index="variable",columns="other").stack().rename(method).reset_index())

def imputation_analysis():
    mod="imputation_analysis"; x=raw()
    summaries=[];time=[];runs=[]
    for var in COLS:
        s=x[var].isna()
        for label,g in [("all",s),*list(s.groupby(x.split))]:
            summaries.append(dict(variable=var,split=label,n=len(g),missing_count=g.sum(),missing_rate=g.mean()))
        for dim,group in [("month",x.index.month),("hour",x.index.hour)]:
            for val,g in s.groupby(group): time.append(dict(variable=var,dimension=dim,value=val,n=len(g),missing_count=g.sum(),missing_rate=g.mean()))
        for _,g in x.loc[s].groupby(s.ne(s.shift()).cumsum()[s]):
            runs.append(dict(variable=var,start=g.index[0],end=g.index[-1],hours=len(g),start_split=g.split.iloc[0],end_split=g.split.iloc[-1]))
    for name,f in [("missingness_summary",summaries),("missingness_by_time",time),("missing_runs",runs)]:save(mod,name+".csv",f)
    co=legacy(mod,"co_missing_matrix.csv")
    save(mod,"co_missingness.csv",co.assign(joint_missing_rate=co.both_missing/len(x)))
    for src,dst in [("imputation_metrics_extended","imputation_metrics_extended"),("imputation_relative_improvement","imputation_relative_improvement"),("imputation_error_by_availability","imputation_error_by_availability"),("block_position_error","imputation_error_by_block_position")]:
        f=legacy(mod,src+".csv");save(mod,dst+".csv",f)
    avail=legacy(mod,"imputation_information_availability.parquet")
    # Mask all artificially hidden cells in the scenario before inspecting lags.
    for scenario,subset in avail.groupby("scenario"):
        mask=x[COLS].notna().copy()
        for var,g in subset.groupby("variable"): mask.loc[pd.to_datetime(g.timestamp),var]=False
        for var,g in subset.groupby("variable"):
            for lag in [1,3,6,12,24]:
                avail.loc[g.index,f"observed_lag{lag}"]=mask[var].shift(lag).reindex(pd.to_datetime(g.timestamp)).to_numpy()
    save(mod,"auxiliary_information_availability.csv",avail)
    save(mod,"imputation_case_series.parquet",legacy(mod,"imputation_case_series.parquet"))

def ensemble_analysis():
    mod="ensemble_analysis"
    dec=[];spread=[];versus=[];ids=[];corr=[];series=[]
    metrics_table=pd.read_csv(OUT/"all_pollutants_all_metrics.csv")
    for t in TARGETS:
        pts=points(t)
        for (m,s),g in pts.groupby(["model_name","split"]):
            key=dict(target_pollutant=t,model_name=m,split=s)
            p=g.pivot(index="timestamp",columns="imputation_id",values="y_pred")
            members=p[MICE]; y=g.drop_duplicates("timestamp").set_index("timestamp").y_true.reindex(p.index)
            np.testing.assert_allclose(members.mean(axis=1),p.ensemble,atol=TOL,rtol=0)
            err=members.sub(y,axis=0)
            cor=err.corr().rename_axis(index="member",columns="other").stack().rename("correlation").reset_index()
            corr.append(cor.assign(**key))
            z=metrics_table.query("target_pollutant==@t and model_name==@m and split==@s").set_index("imputation_id")
            diversity=members.var(axis=1,ddof=0)
            delta=z.loc[MICE,"mse"].mean()-z.at["ensemble","mse"]-diversity.mean()
            require(abs(delta)<=TOL,"MSE identity")
            ids.append(dict(**key,average_member_mse=z.loc[MICE,"mse"].mean(),ensemble_mse=z.at["ensemble","mse"],diversity=diversity.mean(),identity_error=delta))
            series.append(pd.DataFrame(dict(member_mean=members.mean(axis=1),member_std=members.std(axis=1),member_min=members.min(axis=1),member_max=members.max(axis=1))).reset_index().assign(**key))
            for metric in ["mae","rmse","r2","mse"]:
                vals=z.loc[MICE,metric]; a=z.at["mean",metric]; b=vals.mean(); c=z.at["ensemble",metric]; sign=-1 if metric=="r2" else 1
                total=sign*(a-c); member=sign*(a-b); ens=sign*(b-c)
                dec.append(dict(**key,metric=metric,M0=a,M1=b,M2=c,G_total=total,G_member=member,G_ensemble=ens,total_pct=100*ratio(total,abs(a)),member_pct=100*ratio(member,abs(a)),ensemble_pct=100*ratio(ens,abs(a))))
                spread.append(dict(**key,metric=metric,member_mean=b,member_std=vals.std(),min=vals.min(),max=vals.max(),member_range=vals.max()-vals.min(),cv=ratio(vals.std(),abs(b)) if metric!="r2" else None,ensemble=c,better_members=(sign*(a-vals)>0).sum()))
                for v,val in vals.items(): versus.append(dict(**key,metric=metric,imputation_id=v,member_value=val,mean_value=a,improvement=sign*(a-val)))
    for name,rows in [("ensemble_benefit_decomposition.csv",dec),("member_metric_spread.csv",spread),("member_vs_mean_comparison.csv",versus),("mse_ensemble_identity.csv",ids),("member_error_correlation.csv",pd.concat(corr)),("member_prediction_spread.parquet",pd.concat(series))]: save(mod,name,rows)

