from s9_common import *

def feature_frames(t):
    key=col(t)
    fields=["y_pred_base_raw","predicted_change",key+"_lag1",key+"_change1",key+"_mean3",key+"_std24","temperature_mean3","wind_speed_mean3"]
    if t=="PM2.5":
        allf=legacy("residual_analysis","residual_feature_relationships.parquet")
        return allf[allf.imputation_id.isin(VERSIONS[:-1])][["timestamp","split","imputation_id","fold_id","residual_true",*fields]].copy(),fields
    frames=[]
    for v in VERSIONS[:-1]:
        a=CORE/t/"tasks"/v
        o=pd.read_parquet(a/"a3/residual_training.parquet",columns=fields+["fold_id","residual_true"]).reset_index().assign(split="OOF")
        ev=pd.read_parquet(a/"base/residual_inputs.parquet",columns=fields)
        truth=raw().loc[ev.index];ev=ev.assign(split=truth.split,residual_true=truth[key]-ev.y_pred_base_raw,fold_id=0).reset_index()
        frames.append(pd.concat([o,ev]).assign(imputation_id=v))
    return pd.concat(frames),fields

def residual_analysis():
    mod="residual_analysis"; dist=[];acf=[];relationships=[];shift=[];score=[];diag=[];changes=[];contrib=[];case=[];ablation=[]
    for t in TARGETS:
        hist,fields=feature_frames(t)
        hist.timestamp=pd.to_datetime(hist.timestamp)
        members=hist[hist.imputation_id.isin(MICE)]
        eg=members.groupby(["split","timestamp"])
        require(eg.size().eq(5).all(),"residual member timestamps")
        ens=eg[fields+["residual_true"]].mean().join(eg.fold_id.first()).reset_index().assign(imputation_id="ensemble")
        hist=pd.concat([hist,ens],ignore_index=True)
        for (v,s),g in hist.groupby(["imputation_id","split"]):
            k=dict(target_pollutant=t,imputation_id=v,split=s)
            dist.append(dict(**k,fold_id="all",**descr(g.residual_true)))
            if s=="OOF":
                for fold,part in g.groupby("fold_id"):
                    dist.append(dict(**k,fold_id=fold,**descr(part.residual_true)))
            rs=g.set_index("timestamp").residual_true.sort_index().asfreq("h")
            for lag in [1,3,6,12,24,48,168]:
                old=rs.shift(lag);acf.append(dict(**k,lag=lag,n_pairs=(rs.notna()&old.notna()).sum(),correlation=rs.corr(old)))
            for field in fields:
                relationships.append(dict(**k,feature_name=field,n=len(g),pearson=g[field].corr(g.residual_true),spearman=g[field].corr(g.residual_true,method="spearman")))
            if t in ["PM2.5","NO"] and s!="OOF":
                o=hist[(hist.imputation_id==v)&(hist.split=="OOF")]
                for field in [*fields,"residual_true"]:
                    for fold,b in [("all",o),*list(o.groupby("fold_id"))]:
                        x=b[field];y=g[field]
                        shift.append(dict(**k,fold_id=fold,feature_name=field,n_oof=len(x),n_evaluation=len(y),oof_mean=x.mean(),evaluation_mean=y.mean(),std_shift=y.std()-x.std(),mean_shift=y.mean()-x.mean(),p05_shift=y.quantile(.05)-x.quantile(.05),p50_shift=y.median()-x.median(),p95_shift=y.quantile(.95)-x.quantile(.95),wasserstein=stats.wasserstein_distance(x,y),ks_statistic=stats.ks_2samp(x,y,method="asymp").statistic))
        pts=points(t)
        for (v,s),g in pts[pts.model_name=="Informer-LightGBM"].groupby(["imputation_id","split"]):
            g=labels(t,g.sort_values("timestamp")); k=dict(target_pollutant=t,imputation_id=v,split=s)
            base=pts[(pts.model_name=="Informer")&(pts.split==s)&(pts.imputation_id==v)].set_index("timestamp").loc[g.timestamp]
            np.testing.assert_allclose(g.y_pred_raw,g.y_pred_base_raw+g.residual_pred,rtol=0,atol=TOL)
            np.testing.assert_allclose(g.y_true-g.y_pred_base_raw,g.residual_true,rtol=0,atol=TOL)
            be=base.error.to_numpy();he=g.error
            g["base_scored"]=base.y_pred.to_numpy();g["base_error"]=be
            g["delta_se"]=be**2-he**2;g["delta_ae"]=abs(be)-he.abs()
            o=hist[(hist.imputation_id==v)&(hist.split=="OOF")]
            # Build ensemble scored OOF errors from the clipped member predictions.
            if v=="ensemble":
                oo=members[members.split=="OOF"].copy()
                oo["scored"]=oo.y_pred_base_raw.clip(lower=0)
                values=oo.groupby("timestamp").scored.mean()
                oe=(raw().loc[values.index,col(t)]-values).abs()
            else:
                oe=(raw().loc[o.timestamp,col(t)].to_numpy()-o.y_pred_base_raw.clip(lower=0)).abs()
            a,b=oe.quantile([.5,.9]);g["base_error_group"]=np.select([abs(be)<a,abs(be)<b],["below_oof_P50","middle"],default="at_or_above_oof_P90")
            quality=metrics(g.residual_true,g.residual_pred)
            score.append(dict(**k,**quality,pearson=g.residual_true.corr(g.residual_pred)))
            nz=g.residual_true.abs()>TOL
            same=np.sign(g.residual_true)==np.sign(g.residual_pred)
            diag.append(dict(**k,n=len(g),direction_eligible=nz.sum(),direction_correct=(same[nz]&(g.loc[nz,"residual_pred"].abs()>TOL)).mean(),overshoot=(same&(g.residual_pred.abs()>g.residual_true.abs()+TOL)).mean(),improved=(g.delta_ae>TOL).mean(),worsened=(g.delta_ae < -TOL).mean(),unchanged=(g.delta_ae.abs()<=TOL).mean(),correction_abs_p50=g.residual_pred.abs().median(),correction_abs_p95=g.residual_pred.abs().quantile(.95),clipping_changed=((g.y_pred-g.y_pred_raw).abs()>TOL).mean(),clipping_mae_change=he.abs().mean()-(g.y_true-g.y_pred_raw).abs().mean(),oof_ae_p50=a,oof_ae_p90=b))
            if v not in MAIN:continue
            changes.append(g[["timestamp","y_true","y_pred_base_raw","base_scored","y_pred_raw","y_pred","residual_true","residual_pred","base_error","error","delta_ae","delta_se","concentration_group","change_group","base_error_group"]].assign(**k))
            for dim in ["overall","concentration_group","change_group","base_error_group"]:
                for val,z in ([("all",g)] if dim=="overall" else g.groupby(dim)):
                    contrib.append(dict(**k,dimension=dim,group=val,n=len(z),improved=(z.delta_ae>TOL).mean(),delta_se_sum=z.delta_se.sum(),delta_mse=z.delta_se.mean(),positive_se=z.delta_se.clip(lower=0).sum(),negative_se=z.delta_se.clip(upper=0).sum(),base_rmse=np.sqrt(np.mean(z.base_error**2)),hybrid_rmse=np.sqrt(np.mean(z.error**2)),rmse_reduction=np.sqrt(np.mean(z.base_error**2))-np.sqrt(np.mean(z.error**2))))
        if t in ["PM2.5","NO"]:
            cases=read(DEST/"peak_analysis/peak_case_catalog.csv")
            for r in cases[cases.target_pollutant.eq(t)&cases.selection.str.startswith("max_")].itertuples():
                v=r.selection.split("_")[-1]
                g=pts[(pts.model_name=="Informer-LightGBM")&(pts.imputation_id==v)&pts.timestamp.between(pd.Timestamp(r.start),pd.Timestamp(r.end))]
                case.append(g.assign(case_id=r.case_id))
    a=pd.read_parquet(PM/"predictions.parquet",filters=[("model_variant","in",["A1","A2","A3"])])
    a=a[a.imputation_id.isin([*MICE,"ensemble"])].copy()
    a=labels("PM2.5",a)
    for (v,s),g in a.groupby(["imputation_id","split"]):
        base=g[g.model_variant=="A1"].set_index("timestamp")
        for variant,z in g.groupby("model_variant"):
            for group,block in [("all",z),*list(z.groupby("concentration_group"))]:
                e=base.loc[block.timestamp].error.to_numpy()
                ablation.append(dict(target_pollutant="PM2.5",imputation_id=v,split=s,model_variant=variant,concentration_group=group,**metrics(block.y_true,block.y_pred),improved=(np.abs(e)>block.error.abs()+TOL).mean(),mean_delta_ae=(np.abs(e)-block.error.abs()).mean(),residual_rmse=np.sqrt(np.mean((block.residual_true-block.residual_pred)**2)) if variant!="A1" else None))
    frame=pd.DataFrame(contrib)
    for name,data in [("residual_distribution_summary",dist),("residual_acf",acf),("residual_feature_correlation",relationships),("residual_distribution_shift",shift),("residual_prediction_metrics",score),("residual_direction_diagnostics",diag),("residual_error_contribution",frame),("pm25_ablation_analysis",ablation)]:save(mod,name+".csv",data)
    for field,dim in [("concentration","concentration_group"),("change","change_group"),("base_error","base_error_group")]:save(mod,"residual_error_by_"+field+".csv",frame[frame.dimension==dim])
    save(mod,"residual_error_changes.parquet",pd.concat(changes));save(mod,"residual_case_series.parquet",pd.concat(case))


