"""Publish the verified report, visualization catalog, provenance and checksums."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import csv
import importlib.metadata as pkg
import pyarrow.parquet as pq

def put_text(path,text):
    publish(path,lambda f:f.write_text(text,encoding="utf-8"))

vis=out/"visualization_data"
details={
    "training/epoch_history.csv":("LSTM 每轮损失、早停与耗时","学习曲线","epoch","train_loss / val_loss","目标 MinMax 平方","单个 LSTM 插补版本；标记 is_best","直接读取","训练过程","验证曲线用于原定早停"),
    "training/run_summary.csv":("各最终模型及各折的实测时长与样本范围","训练成本","model_name","inclusive_train_sec","秒","stage=final；指定插补版本","同一模型独立比较","运行成本","Stacking 包含复用成本"),
    "training/tree_history.csv":("GBM、LightGBM 及元模型提升过程","提升树训练曲线","iteration","train_metric / val_metric","(µg/m³)²","指定模型、插补版和阶段","每次迭代","训练过程","GBM 验证列为空；无额外早停"),
    "imputation/fold_fit_log.csv":("Stacking 折内插补器拟合及构造折特征的耗时","折内预处理耗时","fold_id","imputer_fit_sec","秒","单个 imputation_id","逐折","计算成本","每折仅拟合历史区间"),
    "oof/fold_boundaries.csv":("Stacking 时序折和截止时间","扩展窗口时间线","fit_start / prediction_end","fold_id","源时钟小时","单个 imputation_id","逐折","实验设计","树基础学习器无内部早停段"),
    "oof/predictions.parquet":("两种基础学习器的原始折外预测","OOF 轨迹","timestamp","y_true / y_pred_base_raw","µg/m³","单折、单版本、单 base_model","逐点","训练可信度","只含训练期"),
    "oof/fold_metrics.csv":("基础学习器各折误差","折外 RMSE","fold_id","rmse","µg/m³","单版本、单基础模型","按折评价","训练可信度","以原始折外预测计分"),
    "interpretability/tree_importance.csv":("按同一定义计算原生特征重要性","原生特征重要性","importance_value","feature_name","随重要性定义","单模型、阶段、版本、importance_type","按 rank 排序","模型解释","杂质、gain、split 各自展示"),
    "evaluation/model_metrics.csv":("七基线的单套及集成原尺度指标","测试集模型对比","model_name","rmse","µg/m³","split=test；imputation_id 为 mean 或 ensemble","同模型按方法并列","核心结果","同一幅图单独展示一个指标"),
    "evaluation/all_predictions.parquet":("逐点真值、原始与非负预测、有符号及平方误差","预测与实测","timestamp","y_true / y_pred","µg/m³","单个 experiment_id、split","逐点","预测结果","时区偏移未定"),
    "evaluation/comparison_deltas.csv":("同一模型的 Mean 到 MICE 指标变化","插补方式与预测差异","model_name","rmse_reduction_fraction","比例","指定 split","(Mean−MICE)/Mean","主比较","负值表示误差增加"),
    "evaluation/example_windows.csv":("预先规定的测试窗口和事后峰值窗口","逐小时预测窗口","timestamp","y_true / y_pred","µg/m³","指定 window、模型及插补版本","逐点","病例展示","最高真实浓度窗口是事后诊断"),
    "evaluation/error_groups.csv":("时段、浓度、变化方向和输入缺失等条件下的误差","分组误差","group_value","mae / rmse","µg/m³","指定 group_type、split、实验、指标","按有效样本分组","误差分析","small_group 表示 n<30"),
    "evaluation/peak_diagnostics.csv":("训练期 P90/P95 阈值下的误差和低估比例","高浓度误差","threshold_name","mae 或 underestimated_fraction","µg/m³ 或比例","指定 split、模型及指标","分阈值汇总","事后诊断","同一阈值用于两种插补"),
}
newdefs={
    "threshold_name":"训练集 PM2.5 分位点名称","threshold":"冻结的训练集真实浓度阈值（µg/m³）",
    "underestimated_fraction":"高浓度真实点中 y_pred<y_true 的比例","stage":"final 为最终模型，OOF 为 Stacking 折内基础学习器",
    "post_hoc_peak":"是否为按已观测测试集峰值定位的窗口","window":"first_24h、first_168h 或 highest_observed_target",
    "group_type":"小时、星期、月份、训练分位浓度、变化方向或历史输入缺失","group_value":"该分组轴上的具体取值",
    "small_group":"有效样本数小于 30","inclusive_train_sec":"包含所复用模型与折预处理成本的训练秒数",
    "train_time_sec":"指标表为完整模型训练秒数；run_summary 为本次拟合的直接秒数",
    "reused_training_sec":"Stacking 复用的折预处理、OOF 训练/推理及最终 RF/GBM 拟合秒数",
    "train_start":"拟合使用的首个监督标签小时；Stacking 元模型使用首个折外标签","train_end":"拟合最后监督标签小时",
    "actual_epochs":"训练实际执行轮数","validation_start":"外部验证集第一个有效目标小时","validation_end":"外部验证集最后有效目标小时",
    "test_inference_sec":"测试集推理秒数，Stacking 包含复用的基础模型推理","validation_inference_sec":"验证集推理秒数，口径同测试",
    "actual_trees":"实际拟合的树数或提升迭代数","mean_tree_depth":"RF 中各树最大深度的均值","rule_lag_hours":"持续性预测规则实际取数滞后",
    "hardware":"执行机处理器信息","imputer_fit_sec":"本折单独拟合插补器的墙钟秒数","fit_and_features_sec":"本折从插补器拟合至建好特征的墙钟秒数",
    "imputer_file":"本地折插补器相对路径","iterations":"MICE 插补迭代数；Mean 为空","reference_experiment_id":"配对的 Mean 基线运行",
    "mae_reduction_fraction":"(Mean MAE−MICE MAE)/Mean MAE","rmse_reduction_fraction":"(Mean RMSE−MICE RMSE)/Mean RMSE",
    "r2_change":"MICE R²−Mean R² 的绝对差值","mae_change":"MICE MAE−Mean MAE（µg/m³）","rmse_change":"MICE RMSE−Mean RMSE（µg/m³）",
    "train_started_at":"拟合开始墙钟时间，UTC","train_finished_at":"拟合结束墙钟时间，UTC","mode":"formal 为本端正式 E2",
    "n_train":"训练样本数；元模型使用有效 OOF 行数","run_id":"本端 E2 运行分区","stop_reason":"patience 或 max_epochs，非深度模型为空",
    "importance_value":"RF/GBM 为归一化杂质下降，LightGBM 为累计 gain 或 split 次数","base_model":"Stacking 折内基础模型 RF/GBM",
    "model":"计算原生重要性的实际学习器","unit":"MAE/RMSE 为 µg/m³、R² 无量纲","loss_scale":"LSTM 在各自目标 scaler 的 MinMax 空间计算 MSE",
    "config_id":"本端冻结配置、输入及代码的标识","fold_id":"Stacking 训练期时间折编号，其余为空",
    "imputation_seed":"MICE 单套随机种子 42–46；Mean、集成留空","n_oof_valid":"该折或该元学习器的有效折外标签数",
    "includes_preprocessing":"该行完整训练成本是否累计折预处理",
}

def main():
    verification=read(out/"logs/verification.json"); export=read(out/"logs/export_summary.json")
    assert verification["status"]=="passed" and verification["config_id"]==export.get("config_id",config_id)==config_id
    pre=Path(__file__).resolve().parents[2]/"baseline_preflight"
    inherited={}
    if (pre/"visualization_data/field_dictionary.csv").exists():
        old=pd.read_csv(pre/"visualization_data/field_dictionary.csv")
        inherited=dict(zip(old.field,old.definition))
    dictionary=[]; catalog=[]
    for i,(path,(desc,title,x,y,chart_unit,where,how,use,limit)) in enumerate(details.items(),1):
        p=vis/path
        cols=pq.read_schema(p).names if p.suffix==".parquet" else pd.read_csv(p,nrows=0).columns
        for col in cols:
            dictionary.append(dict(table=path,field=col,definition=newdefs.get(col,inherited.get(col,col)).replace("PM2.5",target).replace("µg/m³",unit),
                                   field_scope=desc))
        catalog.append(dict(chart_id=f"E2_{i:02}",title=title,data_file=path,filter=where,x=x,y=y,unit=chart_unit.replace("µg/m³",unit),
                            aggregation=how,ppt_use=use,priority="必做数据",limitations=limit))
    csv_out(vis/"field_dictionary.csv",pd.DataFrame(dictionary)); csv_out(vis/"chart_catalog.csv",pd.DataFrame(catalog))
    events=[json.loads(l) for l in (out/"logs/events.jsonl").read_text(encoding="utf-8").splitlines()]
    failures=[]
    failures += [dict(stage="实验执行",status="recovered",item="train",reason=e["detail"],resolution="全部检查点通过最终验证")
                 for e in events if e["action"]=="failed"]
    if target=="CO":
        supplement=read(out/"supplemental_smoke/logs/verification.json")
        assert supplement["status"]=="passed" and supplement["metrics_recomputed"]==14
        failures.append(dict(stage="原窗口轻量验证",status="resolved_by_supplement",item="Stacking fold 1",
            reason="原轻量首折的 80 个小时均无 CO 实测标签，原运行记录见 smoke/logs/train.log",
            resolution="经人工确认沿正式三折抽样补验，回放结果见 supplemental_smoke/logs/verification.json"))
    csv_out(out/"logs/failures.csv",pd.DataFrame(failures,columns=["stage","status","item","reason","resolution"]))
    env={d.metadata["Name"]:d.version for p in args.packages for d in pkg.distributions(path=[str(p.resolve())]) if d.metadata["Name"]}
    json_out(out/"configs/dependencies.json",dict(active_versions=environment,local_distributions=env,
        hardware=hardware,thread_control=["OMP","MKL","OpenBLAS","NUMEXPR","PyTorch","threadpoolctl"],python_executable_sha256=sha(Path(sys.executable))))
    metric=pd.read_csv(out/"results/main_comparison.csv",float_precision="round_trip")
    main_test=metric[metric.split=="test"]
    table=main_test.pivot(index="model_name",columns="imputation_id",values=["mae","rmse","r2"]).loc[model_names]
    rows=[]
    for m,r in table.iterrows():
        label={"RF":"Random Forest","GBM":"Gradient Boosting"}.get(m,m)
        rows.append("| "+label+" | "+" | ".join(f"{r[k,n]:.4f}" for k in ("mae","rmse","r2") for n in ("mean","ensemble"))+" |")
    best=main_test.loc[main_test.rmse.idxmin()]
    def evtime(name): return datetime.fromisoformat(next(e["utc"] for e in events if e["action"]==name))
    training_duration=(evtime("training_complete")-evtime("inputs_verified")).total_seconds()
    group=read(vis/"evaluation/grouping_rules.json")["thresholds"]
    max_diff=max(row["max_abs_raw_replay_diff"] for row in verification["direct_configurations"])
    report=f"""# 巴黎 {target} 基线正式实验 E2

七种模型已在 Mean 和五套 MICE 上完成。共 42 个单版本配置、7 个五套预测集成、98 行验证/测试指标、{verification['point_predictions']:,} 条预测。每个配置均使用相同的 {int(valid.sum()):,} 个验证和 {int(sample.split.eq("test").sum()):,} 个测试目标。模型参数在正式训练前冻结。本端输出存放在独立目录，原始数据、插补与全量特征按审计哈希复用。

## 测试集结果

MAE 和 RMSE 单位均为 {unit}；R² 无量纲。MICE 列表示按目标时刻对齐的五套最终预测均值。

| 模型 | Mean MAE | MICE MAE | Mean RMSE | MICE RMSE | Mean R² | MICE R² |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

在本端 14 个主比较配置中，测试 RMSE 最小的是 {best.model_name} / {best.imputation_method}，为 {best.rmse:.4f} {unit}。主比较也包含所有验证集结果；其余 35 个 MICE 单套配置及耗时在完整指标表中。固定一次时间划分和一个模型种子，仅作本项目设定下的比较。

## 协议与复核

时间按源数据无偏移小时标签处理。训练、验证、测试分别有 5,606、1,402、1,752 小时。训练实际使用 {int(train.sum()):,} 个真实有效标签。预测步长为 1 小时，窗口为 24 小时，周持续性取此前 168 小时；MICE 辅助 lag 可间接引用至目标前 48 小时。验证从 2023-08-22 14:00 开始，测试从 2023-10-20 00:00 开始。模型种子 42，五套插补种子 42–46。LSTM 按验证 MSE 选择最佳权重。

已还原 42 个单版模型或预测规则，验证预测与落盘原始值的最大绝对差为 {max_diff:.3g} {unit}。已核对 18 个折内插补器、36 次基础模型折外预测，以及各折训练截止早于预测区间。已从逐点 CSV 独立重算全部指标和 7 个 MICE 集成，并对照汇总 Parquet。集成 y_pred_raw 为五套原始预测均值，计分 y_pred 为五套各自非负裁剪后的预测均值。误差统一为真实减预测；R² 常数目标留空。

## 运行与留存

正式运行使用 Windows CPU、Python {environment['python']}、scikit-learn {environment['scikit-learn']}、LightGBM {environment['lightgbm']}、PyTorch {environment['torch']}、4 线程和 0 个 DataLoader worker。训练、折内预处理及期间预测和写盘的墙钟跨度为 {training_duration/60:.1f} 分钟。汇总与诊断耗时 {export['elapsed_sec']:.2f} 秒，独立复核耗时 {verification['elapsed_sec']:.2f} 秒。复用上次已对齐的 CPU 环境。正式任务均已通过最终复核。全部事件、原始输出及失败记录见 logs。

逐模型 CSV 在 predictions；完整指标和主比较在 results；规则、权重和折缓存按数据版存入 checkpoints。训练/推理时长只来自本次真实记录。Stacking 的完整成本含训练期三个折的预处理、基础学习器及最终 RF/GBM；跨模型加总会重复计算。集成训练成本为五条模型链合计，推理成本含五套推理及按时刻平均。深度模型所有训练曲线仅监控训练和验证。

可视化目录提供学习曲线、训练开销、树重要性、全部 OOF、预测和诊断数据。浓度分组来自训练有效观测的四分位点；高浓度阈值为 P90={group['P90']:g} 和 P95={group['P95']:g} {unit}；固定窗口及峰值标识均见 grouping_rules.json。另一协作端的模型、混合残差和消融列为本端不适用。

运行命令见上级 REPRODUCE.md，文件、数据和配置哈希见 delivery_files.csv、configs/source_files_sha256.csv 和 configs/frozen.json。独立复核的逐版最大误差和各折范围见 logs/verification.json。
"""
    put_text(out/"REPORT.md",report)
    manifest=[]
    for path in sorted(out.rglob("*")):
        if not path.is_file() or path.name in ("delivery_files.csv","manifest.csv","training.lock") or path.suffix==".tmp":continue
        pathrel=rel(path); relative=path.relative_to(vis).as_posix() if vis in path.parents else None
        purpose=details[relative][0] if relative in details else (
            "模型、折预处理器、缓存及完成标记" if pathrel.startswith("checkpoints/") else
            "正式逐小时预测" if pathrel.startswith("predictions/") else "运行代码、配置、指标、日志或交付说明")
        rows=None
        if path.suffix==".csv":
            with path.open(encoding="utf-8",newline="") as f: rows=sum(1 for _ in csv.reader(f))-1
        elif path.suffix==".parquet": rows=pq.read_metadata(path).num_rows
        gen="reproduce/train.py" if pathrel.startswith("checkpoints/") else "reproduce/export.py" if relative in details or pathrel.startswith(("results/","predictions/")) else "见复现说明与运行日志"
        manifest.append(dict(path=pathrel,purpose=purpose,fields="visualization_data/field_dictionary.csv",row_count=rows,
                    generator=gen,experiment="E2",data_version="Zenodo v1",config_id=config_id,status="completed",reason="",sha256=sha(path)))
    for name in ("Informer","Informer-LightGBM 及混合残差","E3 核心消融"):
        manifest.append(dict(path=None,purpose=name,experiment="协作端范围",status="not_applicable",reason="本端负责七种基线"))
    master=pd.DataFrame(manifest)
    csv_out(vis/"manifest.csv",master)
    delivered=[dict(path=rel(f),bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(out.rglob("*"))
               if f.is_file() and f.name not in ("delivery_files.csv","training.lock") and f.suffix!=".tmp"]
    csv_out(out/"delivery_files.csv",pd.DataFrame(delivered))
    print(f"Delivered {len(delivered)} hashed files; winning fixed test configuration: {best.model_name}, {best.imputation_method}, RMSE {best.rmse:.6f}")

if __name__=="__main__": main()
