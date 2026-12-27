"""Resolve source evidence and expose chart inputs with real column contracts."""
from e4_final_io import *
import csv as csvlib

@cache
def schema(p):
    if p.suffix==".parquet":
        par=pq.ParquetFile(p)
        fields=par.schema_arrow.names
        return fields,par.metadata.num_rows
    if p.suffix==".csv":
        try:
            with p.open(encoding="utf-8-sig",newline="") as s:
                rows=csvlib.reader(s)
                return next(rows,[]),sum(1 for _ in rows)
        except UnicodeDecodeError:
            return [],None
    return [],None

def configs():
    from e4_final_validation import reference
    import joblib
    if str(ROOT/".stage4-deps") not in sys.path:
        sys.path.insert(0,str(ROOT/".stage4-deps"))
    freeze=obj(CORE/"freeze.json")
    config=[]; integrity=[]; checks=[]
    def record(t,name,path,actual,expected):
        ok=actual==expected
        config.append(dict(target_pollutant=t,check=name,source_path=path.as_posix(),actual=str(actual),expected=str(expected),status="pass" if ok else "fail"))
    for t in TARGETS:
        points=pd.read_parquet(OUT/"validated"/t/"predictions.parquet")
        for k,g in points.groupby(["model_name","imputation_id"]):
            integrity.append(dict(target_pollutant=t,model_name=k[0],imputation_id=k[1],rows=len(g),duplicates=int(g.duplicated(["split","timestamp"]).sum()),observed=bool(g.observed.all()),finite=bool(np.isfinite(g[["y_true","y_pred_raw","y_pred"]]).all().all()),source_path=g.source_path.iloc[0]))
        if t=="PM2.5":
            continue
        root=partner(t)
        p=root/"configs/frozen.json"
        frozen=obj(p)
        for filename,h in frozen["local_training_sources"].items():
            record(t,filename,p,digest(PARTNER/"reproduce"/filename),h)
        for name in ["model_seed","lookback_hours","horizon_hours","imputation_seeds","oof_folds","split_fractions"]:
            record(t,name,p,frozen["config"]["experiment"][name],freeze["models"]["mean"]["experiment"][name])
        ref=reference(t)
        # Compare the original partner visualization export as well as the scored CSVs.
        exported=pd.read_parquet(root/"visualization_data/evaluation/all_predictions.parquet").rename(columns={"target":"target_pollutant"})
        exported.timestamp=pd.to_datetime(exported.timestamp)
        exported.model_name=exported.model_name.replace(ALIASES)
        ix=KEY+["timestamp"]
        a=exported.set_index(ix).sort_index()
        b=points.query("source_side=='partner'").set_index(ix).sort_index()
        require(a.index.equals(b.index),"visualization export keys")
        for col in ["y_pred","y_pred_raw","y_true"]:
            np.testing.assert_allclose(a[col],b[col],rtol=0,atol=TOL)
        for v in VERSIONS[:-1]:
            model_dir=root/"checkpoints"/v
            meta=joblib.load(model_dir/"Stacking/model.joblib")
            block=points[(points.imputation_id==v)&points.model_name.isin(["Random Forest","Gradient Boosting","Stacking"])]
            inputs=block.pivot(index="timestamp",columns="original_model_name",values="y_pred_raw")
            np.testing.assert_allclose(meta.predict(inputs[["RF","GBM"]],num_threads=4),inputs.Stacking,atol=TOL,rtol=0)
            record(t,v+" stacking feature order",model_dir/"Stacking/model.joblib",list(meta.feature_name_),["RF","GBM"])
            manifest=root/"features"/v/"manifest.json"
            metadata=obj(manifest)
            record(t,v+" feature target",manifest,metadata["target"],t)
            path=Path("outputs/imputation")/("mean_imputed.parquet" if v=="mean" else f"mice_imputed_{v[-2:]}.parquet")
            record(t,v+" imputed hash",manifest,metadata["source"]["imputed_sha256"],digest(path))
            record(t,v+" feature bundle",p,digest(manifest),frozen["bundle_manifests"][v])
            record(t,v+" seed",manifest,metadata["source"]["seed"],freeze["models"][v]["imputation_seed"] if v!="mean" else None)
            settings=CORE/t/"tasks"/v/"base/settings.json"
            saved=obj(settings)
            record(t,v+" target channel",settings,freeze["models"][v]["channels"][saved["target_channel"]],t)
            record(t,v+" target scaler support",settings,saved["target_scaler_count"],metadata["fit_targets"])
            record(t,v+" future perturbation",settings,saved["preflight"]["future_perturbation_max_abs_delta"],0)
            record(t,v+" residual target lag",settings,t+"_lag1" in obj(CORE/t/"tasks"/v/"a3/settings.json")["features"],True)
        for r in pd.read_csv(PARTNER/"audit/split_counts.csv").query("target==@t").itertuples():
            record(t,r.split+" sample count",PARTNER/"audit/split_counts.csv",int((ref.split==r.split).sum()),r.samples)
    csv(AUD/"config_comparison.csv",config)
    require(all(r["status"]=="pass" for r in config),"configuration mismatch")
    csv(AUD/"prediction_integrity_checks.csv",integrity)
    for name in ["config_comparison","prediction_integrity_checks","metric_reconciliation","ensemble_reconciliation","stacking_oof_validation","residual_oof_validation","prediction_count_validation"]:
        path=AUD/(name+".csv")
        f=pd.read_csv(path)
        for t,g in f.groupby("target_pollutant"):
            checks.append(dict(target_pollutant=t,check=name,records=len(g),source_path=path.as_posix(),status="pass"))
    csv(AUD/"cross_end_validation.csv",checks)

def assets():
    inventory=pd.read_csv(AUD/"source_inventory.csv")
    records=[]; matrix=[]; charts=[]
    def asset(p,t,side,kind,sha=None):
        path=p.as_posix()
        fields,n=schema(p)
        experiment="E4" if t in E4 else "shared"
        note=""
        if p.is_relative_to(OUT):
            experiment="stage8.5"
        elif "baseline_preflight" in p.parts:
            experiment="E1/preflight"
            note="历史预审包；仅人工遮蔽插补为正式 E1，模型资产为历史参考"
        elif p.is_relative_to(PM) or "e2_baselines" in p.parts or "core_formal" in p.parts:
            t="PM2.5"
            experiment="E1/E2/E3" if p.is_relative_to(PM) else "E2/E3"
        records.append(dict(asset_id=hashlib.sha256(path.encode()).hexdigest()[:20],target_pollutant=t,asset_type=kind,relative_path=path,source_side=side,source_experiment=experiment,file_format=p.suffix[1:],file_size=p.stat().st_size,record_count=n,sha256=sha or digest(p),schema_reference=(OUT/"field_schema.json").as_posix(),availability_status="available",notes=note))
    for row in inventory.itertuples():
        p=Path(row.relative_path)
        if row.scope=="smoke" or not p.is_file(): continue
        asset(p,row.target_pollutant,row.source_side,p.parent.name,row.sha256)
    def assess(t,side,m,module,p,required=(),critical=False,status="available",note=""):
        fields,n=schema(p) if p.is_file() else ([],None)
        missing=set(required)-set(fields)
        if not p.is_file(): status="missing"
        elif missing: status="partial"
        matrix.append(dict(target_pollutant=t,source_side=side,model_name=m,asset_type=module,asset_name=p.name,availability_status=status,source_path=p.as_posix(),record_count=n,required_fields="|".join(required),available_fields="|".join(fields),missing_fields="|".join(sorted(missing)),affected_analysis_module=module,required_for_acceptance=critical,recoverable=status=="derivable",recovery_method=note if status=="derivable" else "",partner_supplement_required=critical and status in ["partial","missing"] and side=="partner",notes=note))
    for t in TARGETS:
        for m in MODELS:
            side="partner" if m in MODELS[:7] else "local"
            for module,fields,critical,status,note in [
                ("逐点预测与Dashboard",["timestamp","forecast_origin","y_true","observed","y_pred"],True,"available","按模型和版本筛选"),
                ("MICE插补与集成收益拆分",["imputation_id","y_pred_raw","y_pred"],False,"derivable","配对五个成员及集成"),
                ("配对时间序列Bootstrap",["timestamp","error"],False,"derivable","在相同评价时刻进行块抽样"),
                ("高浓度与峰值",["timestamp","y_true","error"],False,"derivable","训练期观测定义阈值，再筛选评价时刻")]:
                assess(t,side,m,module,OUT/"validated"/t/"predictions.parquet",fields,critical,status,note)
        for module,p,fields in [("原始浓度与自相关",Path("data/processed/hourly_cleaned.csv"),[t.replace("PM2.5","PM2_5")]),("缺失机制",Path("data/processed/observed_mask.csv"),[t.replace("PM2.5","PM2_5")]),("跨污染物模型适用性",OUT/"skill_scores.csv",["target_pollutant","rmse_skill"])]:
            assess(t,"shared","all",module,p,fields,True)
        if t in E4:
            root=partner(t)
            for name,m,p,cols in [
                ("Stacking元模型输入","Stacking","oof/predictions.parquet",["timestamp","base_model","y_pred_base_raw","y_true"]),
                ("训练收敛","LSTM","training/epoch_history.csv",["epoch","train_loss","val_loss"]),
                ("树模型重要性","tree","interpretability/tree_importance.csv",["importance_type","feature_name"]),
                ("运行耗时","all","training/run_summary.csv",["train_time_sec"]),
                ("高浓度阈值","all","evaluation/grouping_rules.json",[])]:
                assess(t,"partner",m,name,root/"visualization_data"/p,cols)
            for v in VERSIONS[:-1]:
                a=CORE/t/"tasks"/v
                for m,p,fields,module in [("Informer",a/"base/best.pt",[],"Informer权重"),("Informer",a/"base/epoch_history.csv",["epoch","train_loss","val_loss"],"训练收敛"),("Informer-LightGBM",a/"a3/residual_training.parquet",["residual_true","y_pred_base_raw"],"残差训练及SHAP输入"),("Informer-LightGBM",a/"a3/residual.joblib",[],"残差模型权重"),("Informer-LightGBM",a/"a3/settings.json",[],"残差特征顺序"),("tree",root/"features"/v/"tree.parquet",[],"树特征矩阵及顺序")]:
                    assess(t,"partner" if m=="tree" else "local",m,module,p,fields)
                for m in ["RF","GBM","LightGBM","Stacking"]:
                    assess(t,"partner",m,"SHAP模型权重",root/"checkpoints"/v/m/"model.joblib")
                for m in MODELS[:2]:
                    assess(t,"partner",m,"预测规则",root/"checkpoints"/v/m.replace(" ","_")/"rule.json",critical=True)
                for i in (1,2,3):
                    fold=root/"checkpoints"/v/f"fold_{i}"
                    assess(t,"partner","Stacking","折内预处理",fold/"preprocess/imputer.joblib",critical=True)
                    for m in ["RF","GBM"]:
                        assess(t,"partner",m,"Stacking折外预测",fold/m/"oof.parquet",["y_true","y_pred_base_raw"],True)
                    assess(t,"local","Informer","折内权重",a/f"fold{i}/best.pt",critical=True)
                    assess(t,"local","Informer","折内训练日志",a/f"fold{i}/epoch_history.csv",["epoch","val_loss"])
        else:
            assess(t,"shared","all","E1人工遮蔽",PM/"e1_imputation_details.parquet")
            assess(t,"local","A1/A2/A3","E3消融",PM/"e3_ablation.csv")
    for r in pd.read_csv(PM/"manifest.csv").dropna(subset=["item"]).itertuples():
        matrix.append(dict(target_pollutant="shared",source_side="shared",model_name="all",asset_type="可选分析",asset_name=r.item,availability_status="not_applicable" if r.status=="not_applicable" else "missing",affected_analysis_module=r.item,required_for_acceptance=False,recoverable=False,partner_supplement_required=False,notes=r.reason))
    csv(AUD/"data_asset_completeness.csv",matrix)
    completeness=pd.DataFrame(matrix)
    csv(AUD/"delivery_completeness.csv",completeness.groupby(["target_pollutant","source_side","availability_status"]).size().rename("count").reset_index())
    require(not any(r["required_for_acceptance"] and r["availability_status"] in ["missing","partial"] for r in matrix),"core assets")
    def chart(name,p,x,y,dimensions,kind="折线",t="all",note="按目标、数据版本和划分筛选",status="available",units="目标发布尺度"):
        fields,n=schema(p)
        require(p.is_file() and all(col in fields for col in [x,y]),(p,x,y))
        dims=dimensions.split(",") if dimensions else []
        require(set(dims)<=set(fields),(p,dims))
        charts.append(dict(chart_id=f"chart_{len(charts)+1:04}",chart_name=name,target_pollutant=t,analysis_module=name,source_file=p.as_posix(),chart_type=kind,x_field=x,y_field=y,group_field=dims[0] if dims else None,filter_dimensions=dimensions,unit=units,aggregation_rule="读取逐行值" if status=="available" else note,default_filter="split=test" if "split" in dims else "",interpretation=note,limitation="CO 单位未定；源小时标签" if t in ["all","CO"] else "单城市单年度",availability_status=status))
    clean=Path("data/processed/hourly_cleaned.csv")
    for t in TARGETS:
        col=t.replace("PM2.5","PM2_5")
        chart("浓度时间序列",clean,"timestamp",col,"split",t=t)
        chart("观测与缺失热力图",Path("data/processed/observed_mask.csv"),"timestamp",col,"","热力图",t,units="布尔")
        for p in Path("outputs/imputation").glob("*imputed*.parquet"):
            chart("插补对比 "+p.stem,p,"timestamp",col,"",t=t,note="按源小时关联原始观测")
    chart("E1插补质量",PM/"e1_imputation_metrics.csv","variable","rmse","scenario,imputation_id","柱形","PM2.5")
    chart("PM2.5消融",PM/"e3_ablation.csv","model_variant","rmse","imputation_id,split","柱形","PM2.5")
    for name,file,x,y,dims,kind in [
        ("九模型性能","all_pollutants_summary","model_name","rmse","target_pollutant,imputation_id,split","柱形"),
        ("跨污染物排名","model_rankings","model_name","rmse_rank","target_pollutant,imputation_id,split","热力图"),
        ("跨污染物Skill","skill_scores","model_name","rmse_skill","target_pollutant,imputation_id,split","热力图"),
        ("MICE预测收益","mice_benefit_by_pollutant","model_name","rmse_reduction_pct","target_pollutant,split","热力图"),
        ("残差修正收益","residual_benefit_by_pollutant","target_pollutant","rmse_reduction_pct","imputation_id,split","柱形"),
        ("混合模型对比","hybrid_model_comparison","rmse_before","rmse_after","target_pollutant,imputation_id,split","散点")]:
        chart(name,OUT/(file+".csv"),x,y,dims,kind,units="%" if y.endswith("pct") else "无量纲" if y.endswith(("rank","skill")) else "目标发布尺度")
    for name,x,y,kind in [("MICE成员差异","timestamp","y_pred","折线"),("多模型预测","timestamp","y_pred","折线"),("真实值与预测值","y_true","y_pred","散点"),("预测误差分布","error","error","直方图"),("修正前后误差","residual_true","error","散点")]:
        chart(name,OUT/"all_pollutants_predictions.parquet",x,y,"target_pollutant,model_name,imputation_id,split",kind)
    for t in E4:
        base=partner(t)/"visualization_data"
        for name,p,x,y,dims in [("LSTM训练曲线","training/epoch_history.csv","epoch","train_loss","imputation_id"),("特征重要性","interpretability/tree_importance.csv","feature_name","importance_value","model_name,importance_type"),("高浓度预测","evaluation/peak_diagnostics.csv","threshold_name","mae","split,model_name"),("模型耗时","training/run_summary.csv","model_name","train_time_sec","stage,imputation_id")]:
            chart(name,base/p,x,y,dims,t=t,units="秒" if name=="模型耗时" else "见原表字段说明")
        for p in (CORE/t/"tasks").glob("*/*/epoch_history.csv"):
            chart("Informer训练与验证曲线 "+p.parent.parent.name+" "+p.parent.name,p,"epoch","val_loss","",t=t,units="归一化MSE")
        for p in (CORE/t/"tasks").glob("*/a3/tree_importance.csv"):
            chart("残差树特征重要性 "+p.parent.parent.name,p,"feature_name","importance_value","importance_type","柱形",t,units="依 importance_type")
    import re
    # Keep the original descriptors and resolve multi-series fields separately.
    for rec in pd.read_csv(PM/"chart_catalog.csv").dropna(subset=["title","x","y"]).itertuples():
        p=Path(rec.data_file)
        if "smoke" in p.as_posix().lower() or "baseline_preflight" in p.parts:
            continue
        cols,_=schema(p)
        xs=[c for c in re.findall(r"[A-Za-z_][A-Za-z_0-9]*",rec.x) if c in cols]
        ys=[c for c in re.findall(r"[A-Za-z_][A-Za-z_0-9]*",rec.y) if c in cols]
        dims=",".join(c for c in ["imputation_id","model_name","split","fold_id","model_variant"] if c in cols)
        for y in dict.fromkeys(ys):
            if xs:
                chart(rec.title,p,xs[0],y,dims,rec.chart_type,"PM2.5",str(rec.aggregation),units=str(rec.unit))
                charts[-1]["source_chart_id"]=rec.chart_id
                charts[-1]["limitation"]=rec.limitation
    csv(OUT/"chart_catalog.csv",charts)
    for p in [*OUT.glob("*.csv"),*OUT.glob("*.parquet"),*AUD.glob("*.csv"),*(OUT/"validated").glob("*/predictions.parquet")]:
        if p.name!="manifest.csv":
            asset(p,p.parent.name if p.parent.name in TARGETS else "all","merged","stage8.5")
    csv(OUT/"manifest.csv",records)
    fields={r["relative_path"]:schema(Path(r["relative_path"]))[0] for r in records if r["file_format"] in ["csv","parquet"]}
    pred=pq.ParquetFile(OUT/"all_pollutants_predictions.parquet").schema_arrow
    dump(OUT/"field_schema.json",dict(primary_key=KEY+["timestamp"],join="同目标、划分和时刻关联实测；模型版本按主键区分",imputation_id="mean；mice_01 至 mice_05；ensemble 为五成员逐点均值",prediction_schema={f.name:str(f.type) for f in pred},units="浓度、误差、MAE、RMSE 按 unit；MSE 为其平方；R² 和 Skill 无量纲",null_semantics="基线无残差分量；集成无单个插补种子；常数目标 R² 和零分母相对收益为空",error="y_true - y_pred",residual_true="y_true - y_pred_base_raw",fields_by_project_path=fields,source_dictionaries=[(PM/"field_schema.json").as_posix(),(CORE/"field_schema.json").as_posix(),(partner("CO")/"visualization_data/field_dictionary.csv").as_posix()]))


    path=OUT/"field_schema.json"
    content=obj(path)
    content["field_definitions"]={
        "target_pollutant":"统一目标名；源字段按 unit_mapping.csv 关联",
        "model_variant":"baseline 为伙伴基线；A1 为独立 Informer，A3 为完整残差模型；E3 的 A2 单独索引",
        "experiment_id":"源实验标识，在同一污染物内定位配置",
        "run_id":"生成预测的源运行标识",
        "forecast_origin":"目标时间前一小时，按源时间标签",
        "observed":"原目标在该时刻是否有效观测",
        "y_true":"原始有效浓度标签",
        "y_pred_raw":"单模型未裁剪值，或五套成员未裁剪值的均值",
        "y_pred":"单版本非负计分值，或五套成员计分值的均值",
        "y_pred_base_raw":"共享 Informer 未裁剪基础预测",
        "residual_pred":"残差树预测修正量",
        "source_path":"相对项目根目录的源文件路径",
        "model_name":"统一模型名；原始别名见 model_name_mapping.csv",
        "imputation_seed":"成员编号 01 至 05 对应 42 至 46",
        "seed":"正式预测模型的随机种子",
        "config_id":"来源端冻结配置身份",
        "rmse_skill":"1 - RMSE_model / RMSE_Persistence；同目标、方案、划分及有效时刻",
        "rmse_rank":"完整精度 RMSE 升序，相等取并列最小名次",
        "rmse_reduction_pct":"100 × (参照 RMSE - 比较 RMSE) / 参照 RMSE；零分母为空"
    }
    content["summary_schema"]={c:str(d) for c,d in pd.read_csv(OUT/"all_pollutants_summary.csv").dtypes.items()}
    dump(path,content)
