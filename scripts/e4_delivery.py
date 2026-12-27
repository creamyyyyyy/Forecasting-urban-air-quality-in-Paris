"""Independent acceptance and visualization handoff for the 120 E4 tasks."""
import math
from e4_models import *
import pyarrow.parquet as arrowpq

KEY=["target_pollutant","unit","model_name","model_variant","imputation_method","imputation_id","split","experiment_id"]
def measure(f):
    y=f.y_true.to_numpy(dtype=float)
    e=y-f.y_pred.to_numpy(dtype=float)
    sse=math.fsum(e*e)
    mu=math.fsum(y)/len(y)
    sst=math.fsum((y-mu)**2)
    return dict(n=len(y),mae=math.fsum(abs(e))/len(e),rmse=math.sqrt(sse/len(e)),r2=1-sse/sst if sst else np.nan)
def assert_close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)
def verify_network(dest,t,v,task,cfg):
    info=read(dest/"settings.json")
    history=pd.read_csv(dest/"epoch_history.csv")
    best=torch.load(dest/"best.pt",map_location="cpu",weights_only=True)
    state=torch.load(dest/"last.pt",map_location="cpu",weights_only=True)
    assert best["config_id"]==state["config_id"]==key([cfg["id"],t,v,task])
    assert list(history.epoch)==list(range(1,len(history)+1)) and 1<=len(history)<=30
    assert best["epoch"]==state["best_epoch"]==history.loc[history.val_loss.idxmin(),"epoch"]
    frame=raw()
    fit=frame.loc[info["fit_start"]:info["fit_end"]]
    valid=fit[t].dropna()
    ys=joblib.load(dest/"target_scaler.joblib")
    assert ys.n_samples_seen_==len(valid)
    assert_close([ys.data_min_[0],ys.data_max_[0]],[valid.min(),valid.max()])
    assert info["preflight"]["future_perturbation_max_abs_delta"]==0
    assert info["target_channel"]==FROZEN["settings"][v]["channels"].index(t)
    pred=pd.read_parquet(dest/"predictions.parquet").set_index("timestamp")
    truth=frame.loc[pred.index,t]
    np.testing.assert_array_equal(pred.y_true,truth)
    x=pd.read_parquet(dest/"residual_inputs.parquet")
    assert x.index.equals(pred.index)
    assert f"{t}_lag1" in x and f"{t}_change1" in x and "PM2_5_change1" not in x
    assert_close(x.predicted_change,x.y_pred_base_raw-x[f"{t}_lag1"])
    # Independently reconstruct the input history, including fold-fit imputation, and replay best weights.
    channels=FROZEN["settings"][v]["channels"]
    if task=="base":
        filled=pd.read_parquet(imputed_file(v))
        xs=joblib.load(FEAT/v/"input_scaler.joblib")
    else:
        imp,xs,_=joblib.load(foldprep(v,task))
        assert imp.fit_end==pd.Timestamp(info["fit_end"])<pd.Timestamp(info["internal_val_start"])
        filled=imp.transform(frame.loc[:info["prediction_end"],channels])
    pos=filled.index.get_indexer(pred.index)
    marks=calendar(filled.index).to_numpy(np.float32)
    marks[:,4]/=12
    arrays=tuple(torch.from_numpy(a) for a in [windows(xs.transform(filled).astype(np.float32),pos),windows(marks,pos),marks[pos]])
    net=Informer(InformerConfig(**best["model_config"]))
    net.load_state_dict(best["model"])
    max_delta=0.
    for split,g in pred.groupby("split"):
        ids=torch.from_numpy(pred.index.get_indexer(g.index))
        replay=hybrid.original_scale(net,arrays,ids,ys,42)
        max_delta=max(max_delta,float(abs(replay-g.y_pred_base_raw).max()))
        np.testing.assert_array_equal(replay,g.y_pred_base_raw)
    fresh=tree_features(filled,frame.loc[filled.index,channels].notna(),pd.DataFrame(dict(target_position=pos),index=pred.index))
    expected=residual_inputs(fresh,pred.y_pred_base_raw,channels,t)
    np.testing.assert_array_equal(x.to_numpy(),expected.to_numpy())
    return dict(max_replay_delta=max_delta,actual_epochs=len(history),best_epoch=best["epoch"])
def compare(tables):
    rows=[]
    def difference(a,b,group):
        row=dict(target_pollutant=a.target_pollutant,unit=a.unit,split=a.split,candidate=a.experiment_id,reference=b.experiment_id,comparison=group)
        for m in ["mae","rmse","r2"]:
            row[m+"_delta"]=a[m]-b[m]
            if m!="r2": row[m+"_change_pct"]=100*row[m+"_delta"]/b[m] if b[m] else np.nan
        rows.append(row)
    for _,g in tables.groupby(["target_pollutant","split","model_name"]):
        s=g.set_index("imputation_id")
        difference(s.loc["ensemble"],s.loc["mean"],"MICE vs Mean")
    for _,g in tables.groupby(["target_pollutant","split","imputation_id"]):
        s=g.set_index("model_variant")
        difference(s.loc["A3"],s.loc["A1"],"hybrid vs Informer")
    return pd.DataFrame(rows)
def markdown(frame):
    def fmt(x):
        return f"{x:.5f}" if isinstance(x,float) else str(x)
    rows=[frame.columns,["---"]*len(frame.columns),*frame.itertuples(index=False,name=None)]
    return "\n".join("| "+" | ".join(map(fmt,r))+" |" for r in rows)
def deliver(out,matrix,cfg):
    result=out/"results"
    require(cfg["mode"]=="full" and len(matrix)==120,"formal tasks only")
    hybrid.verify(read(ROOT/"outputs/stage8_core/handoff.json")["files"])
    hybrid.verify(read(ROOT/"outputs/stage8_final/delivery.json")["files"])
    predictions,ledger,timings,folds,replay,configs=[],[],[],[],[],[]
    for row in matrix:
        t,v,task=[row[k] for k in ["target_pollutant","imputation_id","task"]]
        dest=taskdir(out,t,v,task)
        stamp=read(dest/"done.json")
        assert all(stamp[k]==row[k] for k in row)
        hybrid.verify(stamp["files"])
        hybrid.verify(stamp.get("dependency_hashes",{}))
        pred=pd.read_parquet(dest/"predictions.parquet")
        old=pd.read_csv(dest/"metrics.csv").set_index("split")
        expected=labels(raw(),t)
        assert np.array_equal(expected.loc[pred.timestamp,"y_true"],pred.y_true)
        assert not pred.timestamp.duplicated().any()
        for split,g in pred.groupby("split"):
            for m,n in measure(g).items():
                delta=n-old.at[split,m]
                assert abs(delta)<1e-9
                ledger.append(dict(**row,split=split,metric=m,original=old.at[split,m],recomputed=n,delta=delta,source_path=rel(dest/"metrics.csv"),status="passed"))
        settings=read(dest/"settings.json")
        if task!="a3":
            proof=verify_network(dest,t,v,task,cfg)
            replay.append(dict(**row,**proof))
            if task!="base":
                folds.append(dict(**{k:y for k,y in settings.items() if k not in ["preflight","model"]},fold_id=int(task[-1]),best_epoch=stamp["best_epoch"],stop_reason=stamp["stop_reason"]))
        else:
            reg=joblib.load(dest/"residual.joblib")
            xf=pd.read_parquet(dest/"residual_training.parquet")
            fo=pd.concat([pd.read_parquet(taskdir(out,t,v,f)/"predictions.parquet") for f in TASKS[1:4]]).set_index("timestamp")
            assert xf.index.equals(fo.index)
            assert_close(xf.residual_true,fo.y_true-fo.y_pred_base_raw)
            assert_close(reg.predict(xf[settings["features"]],validate_features=True),xf.residual_pred_train)
            xb=pd.read_parquet(taskdir(out,t,v,"base")/"residual_inputs.parquet").loc[pred.timestamp]
            yb=pd.read_parquet(taskdir(out,t,v,"base")/"predictions.parquet").set_index("timestamp").loc[pred.timestamp]
            np.testing.assert_array_equal(pred.y_pred_base_raw,yb.y_pred_raw)
            delta=reg.predict(xb,validate_features=True)
            assert_close(pred.residual_pred,delta)
            assert_close(pred.y_pred,(pred.y_pred_base_raw+delta).clip(lower=0))
            replay.append(dict(**row,max_replay_delta=float(abs(delta-pred.residual_pred).max())))
        timings.append(dict(**row,train_sec=stamp["train_sec"],elapsed_sec=stamp["elapsed_sec"],n_train=stamp["n_train"],actual_epochs=stamp.get("actual_epochs"),best_epoch=stamp.get("best_epoch"),stop_reason=stamp.get("stop_reason"),iterations=stamp.get("iterations"),**{s+"_inference_sec":n for s,n in stamp["inference_sec"].items()}))
        configs.append(dict(**row,seed=42,imputation_seed=cfg["models"][v]["imputation_seed"],config_file=rel(dest/"settings.json"),model_file=rel(dest/("residual.joblib" if task=="a3" else "best.pt")),fit_scope="training OOF residuals" if task=="a3" else "fit interval only"))
        if task in ["base","a3"]:
            predictions.append(pred)
    d=pd.concat(predictions,ignore_index=True)
    spreads,ensembles=[],[]
    for (t,variant,split),g in d.groupby(["target_pollutant","model_variant","split"]):
        truth=labels(raw(),t).query("split==@split").y_true
        assert set(g.imputation_id)==set(VERSIONS)
        for _,single in g.groupby("imputation_id"):
            single=single.set_index("timestamp").sort_index()
            assert single.index.equals(truth.index)
            np.testing.assert_array_equal(single.y_true,truth)
            np.testing.assert_array_equal(single.y_pred,single.y_pred_raw.clip(lower=0))
        mice=g[g.imputation_id!="mean"]
        numerical=["y_pred","y_pred_raw","y_pred_base","y_pred_base_raw","residual_true","residual_pred"]
        e=mice.groupby("timestamp")[numerical].mean().assign(y_true=truth,split=split,forecast_origin=truth.index-pd.Timedelta(hours=1),observed=True,**tags(t,"ensemble",variant,cfg))
        e["error"]=e.y_true-e.y_pred
        e["abs_error"]=e.error.abs()
        e["squared_error"]=e.error**2
        e["abs_error_reduction"]=(truth-e.y_pred_base).abs()-e.abs_error
        aligned=mice.pivot(index="timestamp",columns="imputation_id",values="y_pred")[VERSIONS[1:]]
        means=aligned.mean(axis=1)
        assert_close(e.y_pred,means)
        spreads.append(pd.DataFrame(dict(timestamp=truth.index,target_pollutant=t,model_variant=variant,split=split,member_min=aligned.min(axis=1).values,member_max=aligned.max(axis=1).values,member_std=aligned.std(axis=1).values,ensemble=means.values)))
        ensembles.append(e.reset_index())
    allpred=pd.concat([d,*ensembles],ignore_index=True)
    require(not allpred.duplicated(["experiment_id","timestamp"]).any(),"duplicate forecast")
    table=pd.DataFrame([dict(zip(KEY,k),**measure(g)) for k,g in allpred.groupby(KEY)])
    single=table[table.imputation_id!="ensemble"]
    summary=table[table.imputation_id.isin(["mean","ensemble"])]
    require(len(summary)==32 and len(single)==96,"missing configurations")
    for k,g in allpred[allpred.imputation_id=="ensemble"].groupby(KEY):
        record=dict(zip(KEY,k))
        members=d[(d.target_pollutant==record["target_pollutant"])&(d.model_variant==record["model_variant"])&(d.split==record["split"])&(d.imputation_id!="mean")]
        w=members.pivot(index="timestamp",columns="imputation_id",values="y_pred")
        y=g.set_index("timestamp").sort_index().y_true
        original=scores(y,w.mean(axis=1))
        for m,n in measure(g).items():
            assert_close(n,original[m])
            ledger.append(dict(**record,task="ensemble",metric=m,original=original[m],recomputed=n,delta=n-original[m],source_path="five scored member series",status="passed"))
    pq(result/"e4_core_predictions.parquet",allpred)
    pq(result/"member_spread.parquet",pd.concat(spreads))
    deltas=compare(summary)
    for name,f in [("e4_core_summary",summary),("e4_core_single",single),("comparison_changes",deltas),("model_timing",pd.DataFrame(timings)),("experiment_configs",pd.DataFrame(configs)),("metric_reconciliation",pd.DataFrame(ledger)),("replay",pd.DataFrame(replay)),("oof_fold_boundaries",pd.DataFrame(folds))]:
        csv(result/(name+".csv"),f)
    reference=pd.read_csv(ROOT/"outputs/stage8_final/e2_summary.csv")
    pm=reference[reference.model_variant.isin(["A1","A3"])].assign(target_pollutant="PM2.5",unit="µg/m³")
    csv(result/"pm25_context.csv",pd.concat([summary,pm])[["target_pollutant","unit","model_variant","imputation_id","split","n","mae","rmse","r2"]])
    units=pd.read_csv(ROOT/"outputs/visualization_data/data/variable_summary.csv")
    assert UNITS=={t:units[units.variable==col].unit.iloc[0] for t,col in SUPPORTED_TARGETS.items()}
    write_handoff(out,cfg,summary,deltas,pd.DataFrame(timings),len(allpred),ledger)

def write_handoff(out,cfg,summary,deltas,timing,n_predictions,ledger):
    result=out/"results"
    tests=read(out/"preparation/regression.json")
    require(all(t["passed"] and t["run"] and not t["skipped"] for t in tests.values()),"regression tests")
    feature_dict=pd.read_csv(ROOT/"outputs/visualization_data/features/feature_dictionary.csv")
    channel_units=pd.read_csv(ROOT/"outputs/visualization_data/data/variable_summary.csv").drop_duplicates("variable").set_index("variable").unit
    dictionary=[]
    for t in TARGETS:
        path=taskdir(out,t,"mean","a3")/"settings.json"
        for name in read(path)["features"]:
            if name in ["y_pred_base_raw","predicted_change"]:
                description="未裁剪基础预测" if name=="y_pred_base_raw" else "未裁剪基础预测减目标前一小时插补浓度"
                unit=UNITS[t]
            else:
                description="共享特征字典中的 "+name
                field=next((c for c in channel_units.index if name.startswith(c+"_")),None)
                unit="count / indicator" if "missing" in name else channel_units[field] if field else "calendar"
            dictionary.append(dict(target_pollutant=t,feature_name=name,unit=unit,description=description,source_dictionary=rel(ROOT/"outputs/visualization_data/features/feature_dictionary.csv")))
    csv(result/"feature_dictionary.csv",pd.DataFrame(dictionary))
    texttable=markdown(summary.sort_values(["target_pollutant","imputation_id","split","model_variant"])[["target_pollutant","unit","imputation_id","model_variant","split","n","mae","rmse","r2"]])
    key_results="# E4 核心模型结果\n\n"+texttable+"\n\n全部成员、两种划分及同目标变化见同目录 CSV。CO 以发布尺度计。"
    (result/"key_results.md").write_text(key_results,encoding="utf-8")
    testbest=deltas.query("split=='test'")[["target_pollutant","comparison","candidate","reference","rmse_change_pct","r2_delta"]]
    duration=timing.groupby(["target_pollutant","task"],as_index=False).agg(tasks=("task","size"),train_seconds=("train_sec","sum"),informer_epochs=("actual_epochs","sum"))
    pm=pd.read_csv(result/"pm25_context.csv")
    report=["# 阶段 8.5 · E4 本端独立验收","**120 项训练任务通过。** 四个目标各有 6 次最终 Informer、18 次折内 Informer 和 6 次完整残差 LightGBM。验证和测试共 32 行汇总、96 行单版本指标。各模型共享同一目标的有效时刻。此次独立交付涵盖本端两种核心模型。",
    "## 目标参数化与共享数据","E4 入口将外部目标名称映射到清洗字段，按原观测掩码选择标签，按目标拟合 MinMaxScaler。十个输入通道保留 PM2.5 历史测量。完整 A3 中最近浓度、预测变化量及专属历史差分改用当前目标。公共滚动、极值、日历及缺失特征继续遵循原 A3 定义。PM2.5 特征接口通过逐列回归测试。网络结构、序列和树特征构造器、预测推理、时序折边界与原封板代码复用；新增任务入口写入独立目录。",
    "六套主插补与 input scaler 直接读取。每个 OOF 折复用原本端对应折的已拟合插补器及输入 scaler，仅在相同截止日期前拟合当前目标的 scaler；折外输入由保存的插补器变换。实际目标样本及残差特征按本目标的时间戳重建。CO 的 mg/m³ 或 µg/m³ 归属仍待上游确认，未做单位换算。",
    "## 样本与冻结配置",markdown(pd.read_csv(result/"sample_counts.csv")),"训练止于 08-22 13:00，验证至 10-19 23:00，测试至 12-31 23:00，均为 2023 年源小时。标签来自真实观测，窗口为过去 24 小时，decoder 的未来测量为零。沿用阶段七正式设置，label_len 12、d_model 32、4 头、2 层编码器、1 层解码器、d_ff 64、ProbSparse、distil、dropout 0.1。Adam 0.001，batch 32，MSE，上限 30 轮、patience 5，模型种子 42，插补种子 42–46，CPU 4 线程。残差模型为 300 轮 regression_l1，参数详见 freeze.json。未对污染物单独选参。",
    "## 预测结果与变化",texttable,"MAE、RMSE 保留各污染物单位，R² 无量纲。下表以同污染物、同划分的对照为分母，负 RMSE 变化表示误差下降。验证及负收益案例全部保留。",markdown(testbest),
    "## 训练、资源与复用",markdown(duration),"独立模型与混合模型共享同版基础预测和权重；独占任务训练耗时分开统计。每轮损失、最佳权重、早停原因、训练与推理耗时、三折拟合及早停边界均按任务索引。树模型无外部逐轮验证损失。五成员的集成以裁剪后的计分预测逐时平均。",
    "## 与既有 PM2.5 的描述性参照",markdown(pm.query("split=='test' and imputation_id=='ensemble'")[["target_pollutant","model_variant","n","r2"]]),"不同污染物的方差、缺测位置、标签尺度均有差异；跨目标只作背景描述。当前交付尚未包括伙伴端四个基线，不据此作全模型排名或 Skill Score。",
    "## 自动化验收与留存",f"独立核验 96 个最佳网络权重及 24 个残差模型的回放，核对原始标签、目标缩放器、OOF 训练特征、融合等式和成员裁剪集成，并完成 {len(ledger)} 项指标/样本数复算。冻结的 PM2.5 本端交付与阶段八整体结果摘要再次核验。NO smoke 与正式训练目录隔离。",markdown(pd.DataFrame(tests).T.reset_index()),
    "## 交付与恢复","伙伴端合并时按 target_pollutant、split、timestamp 核对 evaluation_timestamps.csv，再与 e4_core_predictions.parquet 对齐，核对 unit 和真实标签。manifest.csv、chart_catalog.csv 与 field_schema.json 提供路径、列及筛选维度。CO 单位不确定、单一城市年度、单模型种子限制外推。完整单成员指标及改善或恶化方向均已交付。",
    "从项目根运行：","""```powershell
$env:PM25_TORCH_SITE='D:\\torchvenv\\Lib\\site-packages'
python -B -u scripts/13_stage8_5_e4.py smoke
python -B -u scripts/13_stage8_5_e4.py run
python -B scripts/13_stage8_5_e4.py status
python -B scripts/13_stage8_5_e4.py validate
```""","恢复使用相同 run 命令；任务回执先验摘要，神经网络部分任务由 last.pt 保存优化器与 RNG 状态。进程号和运行入口见 process.json。"]
    report_path=ROOT/"docs/stage8_5_core_validation.md"
    report_path.write_text("\n\n".join(report)+"\n",encoding="utf-8")
    rows,charts,schemas=[],[],{}
    shared={ROOT/p for p in cfg["input_sha256"]}
    shared.add(ROOT/"outputs/visualization_data/features/feature_dictionary.csv")
    files=shared|{p for p in out.rglob("*") if p.is_file() and p.name not in ["manifest.csv","chart_catalog.csv","field_schema.json","audit.json","delivery.json",".writer.lock"]}
    chartdefs={"e4_core_predictions.parquet":("浓度与预测","timestamp","y_pred","µg/m³ 或 CO 发布尺度","折线"),"e4_core_summary.csv":("双模型比较","model_name","rmse","目标单位","分组柱状"),"member_spread.parquet":("逐时成员离散","timestamp","member_std","目标单位","范围带"),"epoch_history.csv":("训练曲线","epoch","val_loss","归一化目标 MSE","折线"),"tree_importance.csv":("特征重要性","feature_name","importance_value","按 gain/split","条形"),"residual_training.parquet":("训练内残差拟合","residual_true","residual_pred_train","目标单位","散点"),"oof_fold_boundaries.csv":("OOF 时段","prediction_start","n_prediction","小时/样本","时间区间"),"model_timing.csv":("独占任务耗时","task","train_sec","秒","条形"),"predictions.parquet":("逐点预测","timestamp","y_pred","目标单位","折线"),"tree_history.csv":("训练内树损失","iteration","train_l1","目标单位","折线")}
    for path in sorted(files):
        if path.suffix==".parquet":
            columns=arrowpq.ParquetFile(path).schema_arrow.names
        elif path.suffix==".csv" and path not in shared:
            columns=pd.read_csv(path,nrows=0).columns.tolist()
        else: columns=[]
        if columns: schemas[rel(path)]=columns
        parts=path.relative_to(out).parts if path.is_relative_to(out) else ()
        target=parts[0] if parts and parts[0] in TARGETS else None
        v,task=(parts[2],parts[3]) if target and len(parts)>3 and parts[1]=="tasks" else (None,None)
        rows.append(dict(file_path=rel(path),source="shared frozen" if path in shared else "E4 core",target_pollutant=target,imputation_id=v,task=task,sha256=digest(path),bytes=path.stat().st_size,config_id=cfg["id"],status="available"))
        if path.name in chartdefs:
            title,x,y,unit,kind=chartdefs[path.name]
            assert x in columns and y in columns
            charts.append(dict(chart_id=key(rel(path))[:16],title=title,data_file=rel(path),filters="target_pollutant,imputation_id,task from manifest; "+",".join(k for k in ["target_pollutant","split","model_variant","imputation_id","fold_id","timestamp","importance_type"] if k in columns),target_pollutant=target,imputation_id=v,task=task,x=x,y=y,unit=unit,aggregation="按配置、目标及划分分别展示",chart_type=kind,limitation="训练内拟合只描述训练过程；真实小时标签无已知 UTC 偏移",status="available"))
    csv(out/"manifest.csv",pd.DataFrame(rows))
    csv(out/"chart_catalog.csv",pd.DataFrame(charts))
    save_json(out/"field_schema.json",dict(columns_by_path=schemas,units=UNITS,error="y_true - scored prediction",ensemble="mean of five clipped member outputs; base_final is also averaged after clipping",train_scope="residual_pred_train is in-sample",filters_from_manifest=["target_pollutant","imputation_id","task"]))
    save_json(out/"audit.json",dict(status="passed",n_tasks=len(timing),n_final_informer=24,n_fold_informer=72,n_residual=24,n_summary_configs=16,n_single_configs=48,n_forecasts=n_predictions,metric_comparisons=len(ledger),max_metric_delta=max(abs(r["delta"]) for r in ledger),tests=tests,config_id=cfg["id"]))
    signed=[result/"e4_core_predictions.parquet",report_path,*[out/f for f in ["manifest.csv","field_schema.json","chart_catalog.csv","audit.json","freeze.json"]],*result.glob("*.csv"),result/"key_results.md",ROOT/"scripts/13_stage8_5_e4.py",ROOT/"scripts/e4_models.py",ROOT/"scripts/e4_delivery.py",ROOT/"tests/test_e4_core.py"]
    save_json(out/"delivery.json",dict(config_id=cfg["id"],path_base="project root",files=hybrid.hashes(signed)))
    hybrid.verify(read(out/"delivery.json")["files"])


