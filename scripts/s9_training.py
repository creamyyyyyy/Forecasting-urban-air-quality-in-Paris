from s9_common import *
import re

def training_analysis():
    mod="training_analysis"
    names=["training_curves.parquet","tree_training_curves.csv","training_summary.csv","model_complexity.csv","runtime_summary.csv"]
    curves,trees,summaries,complexity,runtime=[[legacy(mod,n).assign(target_pollutant="PM2.5")] for n in names]
    timing=pd.read_csv(OUT/"e4_model_timing.csv")
    runtime.append(timing)
    def record_curve(g,t,m,v,fold,stop,path):
        best=int(g.loc[g.val_loss.idxmin(),"epoch"])
        curves.append(g.assign(target_pollutant=t,model_name=m,imputation_id=v,fold_id=fold,source_path=path.as_posix(),stop_reason=stop))
        summaries.append(pd.DataFrame([dict(target_pollutant=t,model_name=m,imputation_id=v,fold_id=fold,epochs=int(g.epoch.max()),best_epoch=best,stop_reason=stop,at_cap=g.epoch.max()==30,best_val_loss=g.val_loss.min(),last_val_loss=g.val_loss.iloc[-1],last_minus_best=g.val_loss.iloc[-1]-g.val_loss.min(),last_val_minus_train=g.val_loss.iloc[-1]-g.train_loss.iloc[-1],train_slope_last5=np.polyfit(g.epoch.tail(5),g.train_loss.tail(5),1)[0],val_slope_last5=np.polyfit(g.epoch.tail(5),g.val_loss.tail(5),1)[0],source_path=path.as_posix())]))
    for t in E4:
        base=partner(t)/"visualization_data/training"
        p=base/"epoch_history.csv"; lstm=read(p)
        runs=read(base/"run_summary.csv"); final=runs[runs.stage=="final"]
        complexity.append(runs[["model_name","imputation_id","stage","actual_trees","n_parameters","fold_id","model_file"]].rename(columns={"n_parameters":"parameters"}).assign(target_pollutant=t))
        for v,g in lstm.groupby("imputation_id"):
            s=final[(final.imputation_id==v)&(final.model_name=="LSTM")].stop_reason
            record_curve(g.sort_values("epoch"),t,"LSTM",v,0,s.iloc[0],p)
        trees.append(read(base/"tree_history.csv").assign(target_pollutant=t,source_path=(base/"tree_history.csv").as_posix()))
        for p in sorted((CORE/t/"tasks").glob("*/*/epoch_history.csv")):
            meta=obj(p.parent/"done.json"); task=p.parent.name
            record_curve(read(p),t,"Informer",p.parent.parent.name,0 if task=="base" else int(task[-1]),meta["stop_reason"],p)
            previous=Path("outputs/core_formal/tasks")/p.parent.parent.name/"fold1/settings.json"
            if previous.exists() and obj(previous).get("model")==obj(p.parent/"settings.json")["model"]:
                sizes=complexity[0].query("model_name=='Informer'").parameters.dropna().unique()
                require(len(sizes)==1,"shared architecture parameter count")
                complexity.append(pd.DataFrame([dict(target_pollutant=t,model_name="Informer",imputation_id=p.parent.parent.name,task=task,parameters=sizes[0],model_bytes=(p.parent/"best.pt").stat().st_size,parameter_source="same frozen architecture as counted PM2.5 checkpoint")]))
        for p in (CORE/t/"tasks").glob("*/a3/tree_history.csv"):
            g=read(p);v=p.parent.parent.name
            trees.append(g.rename(columns={"train_l1":"train_metric"}).assign(target_pollutant=t,model_name="Informer-LightGBM",imputation_id=v,metric_name="train_l1",source_path=p.as_posix()))
            n=len(obj(p.parent/"settings.json")["features"])
            complexity.append(pd.DataFrame([dict(target_pollutant=t,model_name="Informer-LightGBM",imputation_id=v,actual_trees=len(g),input_features_or_channels=n,model_bytes=(p.parent/"residual.joblib").stat().st_size)]))
        prep=partner(t)/"visualization_data/imputation/fold_fit_log.csv"
        runtime.append(read(prep).assign(target_pollutant=t,source_path=prep.as_posix(),stage="fold preprocessing"))
    for n,rows in zip(names,[curves,trees,summaries,complexity,runtime]):
        df=pd.concat(rows,ignore_index=True)
        # Fold identifiers from original stage 8 include textual fold names.
        if "fold_id" in df: df["fold_id"]=df.fold_id.astype("string")
        save(mod,n,df)
    diagnostics=pd.concat(summaries,ignore_index=True)
    save(mod,"convergence_diagnostics.csv",diagnostics.assign(epochs_after_best=diagnostics.epochs-diagnostics.best_epoch))

def feature_group(feature,t):
    f=feature.lower()
    if f=="y_pred_base_raw":return "基础模型预测"
    if f=="predicted_change":return "预测变化"
    if "missing" in f:return "缺失状态"
    if "change" in f or "diff" in f:return "浓度变化"
    if re.search(r"_(mean|std|min|max)\d",f):return "滚动统计"
    if any(x in f for x in ["hour","weekday","month","weekend","calendar"]):return "时间日历"
    if f.startswith(col(t).lower()+"_"):return "目标历史"
    if any(f.startswith(s.lower()+"_") for s in COLS[5:]):return "其他污染物历史"
    if any(f.startswith(s+"_") for s in COLS[:5]):return "气象"
    return "其他"

def feature_importance():
    mod="feature_importance"
    frames=[legacy(mod,"feature_importance_raw.csv").assign(target_pollutant="PM2.5")]
    for t in E4:
        p=partner(t)/"visualization_data/interpretability/tree_importance.csv"
        f=read(p)
        f["model_key"]=f.model_name.replace(ALIASES)+"/"+f.stage+"/"+f.base_model.fillna("")+"/"+f.fold_id.fillna(0).astype(str)
        frames.append(f.assign(target_pollutant=t,source_path=p.as_posix()))
        for p in (CORE/t/"tasks").glob("*/a3/tree_importance.csv"):
            frames.append(read(p).assign(target_pollutant=t,imputation_id=p.parent.parent.name,model_name="Informer-LightGBM",model_key="Informer-LightGBM/final",source_path=p.as_posix()))
    f=pd.concat(frames,ignore_index=True)
    keys=["target_pollutant","model_key","importance_type","imputation_id"]
    groups=f.groupby(keys)
    f["normalized"]=f.importance_value/groups.importance_value.transform("sum").replace(0,np.nan)
    f["rank"]=groups.importance_value.rank(method="min",ascending=False)
    f["feature_group"]=[feature_group(k,t) for k,t in zip(f.feature_name,f.target_pollutant)]
    save(mod,"feature_importance_normalized.csv",f)
    save(mod,"feature_group_mapping.csv",f[["target_pollutant","feature_name","feature_group"]].drop_duplicates())
    save(mod,"feature_group_importance.csv",f.groupby(keys+["feature_group"]).normalized.agg(group_share="sum",average="mean",features="size").reset_index())
    save(mod,"member_importance_stability.csv",f[f.imputation_id.isin(MICE)].groupby(keys[:3]+["feature_name"]).agg(mean_rank=("rank","mean"),sd_rank=("rank","std"),min_rank=("rank","min"),max_rank=("rank","max"),sd_share=("normalized","std")).reset_index())
    # Reuse signed contributions, re-check model order, replay and additivity.
    import joblib
    sys.path.insert(0,str(ROOT/".stage4-deps"))
    config=obj(OLD/mod/"shap_analysis_config.json")
    shap=legacy(mod,"shap_values.parquet"); inputs=legacy(mod,"shap_feature_values.parquet")
    pred=points("PM2.5"); checks=[]
    for entry in config["checks"]:
        m,v=entry["model_name"],entry["imputation_id"]
        if v not in MICE:continue
        model=joblib.load(entry["model_file"]); model=getattr(model,"booster_",model)
        names=model.feature_name()
        def subset(f):return f[(f.model_name==m)&(f.imputation_id==v)].set_index("timestamp").sort_index()
        a=subset(shap); x=subset(inputs); actual=subset(pred).loc[a.index]
        require(a.index.equals(x.index) and list(a.index)==list(pd.to_datetime(config["timestamps"])) and actual.split.eq("test").all(),"SHAP index")
        X=x[names]; reconstructed=model.predict(X,num_threads=4)
        expected=actual.y_pred_raw if m=="LightGBM" else actual.residual_pred
        delta=np.max(np.abs(reconstructed-expected))
        additive=np.max(np.abs(a[names].sum(axis=1)+a.expected_value-reconstructed))
        require(delta<=TOL and additive<=TOL and X.notna().all().all(),"SHAP replay")
        checks.append(dict(model_name=m,imputation_id=v,model_path=entry["model_file"],rows=len(a),max_additivity_delta=additive,max_replay_delta=delta))
    require(len(checks)==10,"SHAP models")
    values=shap[shap.imputation_id.isin(MICE)].assign(target_pollutant="PM2.5")
    summary=legacy(mod,"shap_global_importance.csv").query("imputation_id in @MICE").copy()
    summary["feature_group"]=[feature_group(f,"PM2.5") for f in summary.feature_name]
    members=summary.groupby(["model_name","feature_name"]).mean_abs_shap
    summary["member_mean_abs_contribution"]=members.transform("mean")
    summary["member_sd_abs_contribution"]=members.transform("std")
    grouped=[]
    for (m,v,group),f in summary.groupby(["model_name","imputation_id","feature_group"]):
        s=values[(values.model_name==m)&(values.imputation_id==v)][f.feature_name].sum(axis=1)
        grouped.append(dict(target_pollutant="PM2.5",model_name=m,imputation_id=v,feature_group=group,mean_signed_net_shap=s.mean(),mean_abs_net_shap=s.abs().mean(),sum_mean_abs_shap=f.mean_abs_shap.sum(),n_features=len(f)))
    save(mod,"shap_values.parquet",values)
    save(mod,"shap_summary.csv",summary.assign(target_pollutant="PM2.5"))
    save(mod,"shap_group_summary.csv",grouped)
    dump(DEST/mod/"shap_validation.json",dict(status="passed",method=config["method"],seed=config["seed"],checks=checks))

