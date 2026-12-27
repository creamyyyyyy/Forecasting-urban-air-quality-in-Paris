from s9_common import *

def stacking_analysis():
    mod="stacking_analysis";comp=[];simple=[];shifts=[];covers=[];contrib=[];bands=[];cases=[]
    import joblib
    sys.path.insert(0,str(ROOT/".stage4-deps"))
    rf,gb="Random Forest","Gradient Boosting"
    for t in TARGETS:
        root=partner(t) if t in E4 else next(PARTNER.glob("*/outputs/e2_baselines"))
        pts=points(t);pts=pts[pts.model_name.isin([rf,gb,"Stacking"])]
        oof=read(root/"visualization_data/oof/predictions.parquet")
        o=oof.pivot(index=["imputation_id","timestamp"],columns="base_model",values="y_pred_base_raw").reset_index()
        o["y_true"]=raw().loc[o.timestamp,col(t)].to_numpy()
        for name in ["RF","GBM"]:
            o[name+"_scored"]=o[name].clip(lower=0)
        if t in ["NO","CO"]:
            for v,g in o.groupby("imputation_id"):
                model=joblib.load(root/"checkpoints"/v/"Stacking/model.joblib")
                o.loc[g.index,"Stacking"]=model.predict(g[["RF","GBM"]],num_threads=4)
        om=o[o.imputation_id.isin(MICE)].groupby("timestamp").mean(numeric_only=True).reset_index().assign(imputation_id="ensemble")
        o=pd.concat([o,om])
        means={}
        for (v,s),g in pts.groupby(["imputation_id","split"]):
            key=dict(target_pollutant=t,imputation_id=v,split=s)
            w=g.pivot(index="timestamp",columns="model_name",values="y_pred")
            rawp=g.pivot(index="timestamp",columns="model_name",values="y_pred_raw")
            w["simple_average"]=(w[rf]+w[gb])/2;means[v,s]=w.simple_average
            y=raw().loc[w.index,col(t)];oa=o[o.imputation_id==v].copy()
            w["y_true"]=y;w=labels(t,w.reset_index()).set_index("timestamp")
            e=y-w[rf];d=y-w[gb];diff=w[rf]-w[gb]
            q1=(oa.y_true-oa.RF_scored).abs().quantile(.9);q2=(oa.y_true-oa.GBM_scored).abs().quantile(.9)
            comp.append(dict(**key,n=len(w),prediction_corr=w[rf].corr(w[gb]),error_corr=e.corr(d),joint_large_error=((e.abs()>=q1)&(d.abs()>=q2)).mean(),oof_rf_p90=q1,oof_gbm_p90=q2,rf_better=(e.abs()<d.abs()).mean(),gbm_better=(e.abs()>d.abs()).mean(),diff_mean=diff.mean(),diff_std=diff.std(),diff_p05=diff.quantile(.05),diff_p95=diff.quantile(.95)))
            for m in [rf,gb,"simple_average","Stacking"]:simple.append(dict(**key,model_name=m,scope="posthoc" if m=="simple_average" else "formal",**metrics(y,w[m])))
            if t not in ["NO","CO"]:continue
            rawp=rawp.rename(columns={rf:"RF",gb:"GBM"}).assign(y_true=y)
            rawp["RF_minus_GBM"]=rawp.RF-rawp.GBM;oa["RF_minus_GBM"]=oa.RF-oa.GBM
            for field in ["RF","GBM","RF_minus_GBM","y_true","Stacking"]:
                ref=oa[field];val=rawp[field]
                shifts.append(dict(**key,field=field,oof_mean=ref.mean(),oof_std=ref.std(),oof_p05=ref.quantile(.05),oof_p50=ref.median(),oof_p95=ref.quantile(.95),evaluation_mean=val.mean(),evaluation_std=val.std(),evaluation_p05=val.quantile(.05),evaluation_p50=val.median(),evaluation_p95=val.quantile(.95),wasserstein=stats.wasserstein_distance(ref,val)))
                covers.append(dict(**key,field=field,n=len(val),oof_min=ref.min(),oof_max=ref.max(),below=(val<ref.min()).mean(),above=(val>ref.max()).mean()))
            for m in [rf,gb,"simple_average"]:
                se=(y-w.Stacking)**2-(y-w[m])**2;ae=(y-w.Stacking).abs()-(y-w[m]).abs()
                high=(w[rf]-y).abs()>=q1
                for name,mask in [("all",np.ones(len(y),dtype=bool)),("RF_above_OOF_P90",high),("other",~high)]:
                    contrib.append(dict(**key,reference=m,subset=name,n=mask.sum(),excess_se=se[mask].sum(),excess_ae=ae[mask].sum(),positive_se=se[mask].clip(lower=0).sum(),negative_se=se[mask].clip(upper=0).sum()))
                w["excess_se_vs_"+m]=se;w["excess_ae_vs_"+m]=ae
            for level,part in w.groupby("concentration_group"):
                for m in [rf,gb,"Stacking","simple_average"]:
                    bands.append(dict(**key,concentration_group=level,model_name=m,mean_prediction=part[m].mean(),mean_truth=part.y_true.mean(),**metrics(part.y_true,part[m])))
            cases.append(w.reset_index().assign(**key))
        for s in ["validation","test"]:
            np.testing.assert_allclose(means["ensemble",s],np.mean([means[v,s] for v in MICE],axis=0),atol=TOL,rtol=0)
    for name,rows in [("base_model_complementarity",comp),("simple_average_diagnostics",simple),("stacking_input_distribution_shift",shifts),("stacking_input_range_coverage",covers),("stacking_error_contribution",contrib),("stacking_error_by_concentration",bands)]:save(mod,name+".csv",rows)
    save(mod,"stacking_case_series.parquet",pd.concat(cases))

