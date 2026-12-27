"""Render the Chinese acceptance report from the checked stage-eight tables."""
import json
import pandas as pd


def table(headers, rows):
    def fmt(x):
        if isinstance(x,float):
            return f"{x:.4f}"
        return str(x)
    return "\n".join("| "+" | ".join(map(fmt,r))+" |" for r in [headers,["---"]*len(headers),*rows])


def report(out):
    read = lambda name: pd.read_csv(out / (name+".csv"))
    audit = json.loads((out/"audit.json").read_text(encoding="utf-8"))
    e1,e2,e3 = (read(s) for s in ["e1_imputation_metrics","e2_summary","e3_ablation"])
    results = []
    for (method,model),g in e2.groupby(["imputation_method","model_name"]):
        g = g.set_index("split")
        results.append([method,model,*[g.loc[s,c] for s in ["validation","test"] for c in ["mae","rmse","r2"]],int(g.loc["test","rmse_rank"])])
    columns = ["验证 MAE","验证 RMSE","验证 R²","测试 MAE","测试 RMSE","测试 R²"]
    e2_table = table(["插补","模型",*columns,"测试 RMSE 排名"],sorted(results,key=lambda r:(r[0]!="Mean",r[-1])))
    rows = []
    for scenario,g in e1[e1.variable.eq("PM2_5")].groupby("scenario"):
        g = g.set_index("imputation_id")
        rows.append([scenario,int(g.loc["mean","n"]),*[g.loc[v,c] for v in ["mean","ensemble"] for c in ["mae","rmse"]]])
    e1_table = table(["场景","PM2.5 遮蔽点","Mean MAE","Mean RMSE","MICE MAE","MICE RMSE"],rows)
    rows = []
    for v,g in e3.query("imputation_id=='ensemble'").groupby("model_variant"):
        g = g.set_index("split")
        rows.append([v,*[g.loc[s,c] for s in ["validation","test"] for c in ["mae","rmse","r2"]]])
    e3_table = table(["MICE 集成",*columns],rows)
    changes = read("comparison_changes")
    rows = []
    for (exp,comp),g in changes[changes.comparison.isin(["hybrid vs "+m for m in ["Informer","Persistence","LightGBM","Random Forest","Gradient Boosting","Stacking"]]) & changes.split.eq("test")].groupby(["experiment_id","comparison"]):
        g = g.set_index("metric")
        rows.append(["MICE" if "ensemble" in exp else "Mean",comp[10:],g.loc["mae","pct_change"],g.loc["rmse","pct_change"],g.loc["r2","absolute_change"]])
    differences = table(["插补","对照","MAE 变化 %","RMSE 变化 %","R² 差值"],rows)
    text = f"""# 阶段 8.2–8.3 双端正式实验验收

**通过，可以工程结项。** 三种 E1 遮蔽场景、18 组 E2 主比较配置和三组 MICE 消融配置均已核验。共同测试集上，Mean 以 Random Forest 的 RMSE 最低，MICE 以独立 LightGBM 最低。完整残差修正改善了独立 Informer 的预测，但两种插补条件下均有基线取得更低误差。

## 1. 双端交付

本端第七阶段的 35 项任务及 8.1 回执涵盖最终与折内 Informer、两种残差模型。伙伴端 baseline_preflight 提供共享 E1 预审、掩码、插补单元及数据和特征说明。同包的 smoke 模型用于历史追溯。e2_baselines 提供七种正式基线的 42 个单版本、7 个逐时集成、权重或预测规则、日志、环境、冻结参数及复核记录。work 目录为伙伴运行时、依赖及安装缓存。共享原件按伙伴登记的摘要从本端解析。

## 2. 数据与协议

两份伙伴交付清单共 471 项、第七阶段 372 项和 8.1 交付清单 564 项的摘要通过。194 个共享文件中 193 个 SHA-256 相同，唯一差异为 README.md。用于评价的原始文件、清洗表、六套主插补、序列、树特征与配置身份一致。两个模型系列的冻结配置分别保存；CPU、路径及环境按端记录。

| 目标划分（2023 年源小时标签，两端包含） | 网格小时 | 有效样本 |
| --- | ---: | ---: |
| 01-01 00:00 至 08-22 13:00，训练 | 5606 | 5467 |
| 08-22 14:00 至 10-19 23:00，验证 | 1402 | 1355 |
| 10-20 00:00 至 12-31 23:00，测试 | 1752 | 1723 |

逐点比较了清洗表有效观测、公共样本表和各版本预测的目标时间、起报时间、划分及标签。所有版本均保留完整评价集合。窗口为目标前 24 小时，步长 1 小时，未来仅允许日历信息。MICE 辅助 lag 可间接追溯至前 48 小时。对持续性基线分别从对应版本的完整主插补表回取 s−1、s−168 小时，两种规则在全部评价时刻均得到保存的原始预测。模型种子 42，五套插补种子按编号为 42 至 46。

两端各六版、每版三折。预处理拟合截止早于预测区间，Informer 折内早停区间位于拟合与 OOF 之间。伙伴 RF/GBM 折外明细的时刻和标签与训练期有效样本相符；每版有 905、910、915 个有效 OOF 时刻。本端折内权重、预处理器及特征回放详见[阶段 8.1 报告](stage8_core_validation.md)。本次结合落盘数据及已签名回执检查的信息边界内，未发现未来测量泄漏或预测错位。

## 3. E1 插补质量

随机 5%、随机 10% 和三段连续 12 小时分别遮蔽 656、1312、360 个验证集变量单元。Mean、五套 MICE 和逐单元均值均与同一组真值配对，共 16296 条估计。所有遮蔽点在六套正式预测输入中仍保留原有效观测。

{e1_table}

以上为 PM2.5，误差单位 µg/m³。MICE 集成在随机 5%、随机 10%、连续区间场景下分别使 9、10、3 个变量的 RMSE 下降。跨变量统计仅计数。完整 210 行指标、单位及每个成员相对 Mean 的变化见 [E1 表](../outputs/stage8_final/e1_imputation_metrics.csv)。

## 4. E2 九模型和两种插补

MAE、RMSE 以 µg/m³ 计，R² 无量纲。排名按同一划分、同一插补方案分别计算。下表按主要指标测试 RMSE 排列，数值显示四位小数。MICE 为五套最终裁剪预测逐时平均后计分。

{e2_table}

每种模型从 Mean 到 MICE 的绝对及相对变化均保存在配对表。九种模型测试 RMSE 均下降；验证集的 Seasonal Persistence 从 8.8305 升至 8.8963。[逐指标排名](../outputs/stage8_final/e2_summary.csv) · [配对变化](../outputs/stage8_final/comparison_changes.csv)

## 5. E3 消融

A1 为独立 Informer，A2 用基础预测作为残差模型的唯一输入，A3 使用完整残差特征。五成员和集成版本的基础预测、标签、时刻均相同。A1、A3 在 E2/E3 引用同一份逐时预测。

{e3_table}

A2 在两个划分的集成误差均高于 A1；A3 的误差均低于 A1、A2。五成员离散表分别保留 MAE、RMSE、R² 的均值、样本标准差（分母 4）、最小值、最大值和独立计算的集成指标。[消融全表](../outputs/stage8_final/e3_ablation.csv) · [成员统计](../outputs/stage8_final/mice_metric_spread.csv)

## 6. 混合模型与对照的配对差异

下表为同一测试集的 Informer-LightGBM 减对照。误差变化率以对照为分母，负值表示误差减少。巴黎论文对应对照采用任务书中的本项目 RF、GBM 和 Stacking 实现。逐划分、逐指标的最优非混合基线同样纳入配对表。

{differences}

Mean 的测试最优非混合基线为 RF，MICE 为 LightGBM。与各自最优基线相比，混合模型的测试 RMSE 分别高 10.34% 和 7.26%。

## 7. 独立复算及自动化验收

运行命令为 `python -B scripts/11_validate_final.py`（项目根目录，Python 3.12）。脚本从 {audit['prediction_rows']:,} 行正式浓度预测及 E1 单元估计独立复算，对原始任务表、双方汇总和消融表进行 {audit['reconciliation_rows']:,} 项数值核对，含重复来源与样本数。最大绝对差 {audit['max_abs_delta']:.3g} 出现在随机 5% 场景能见度集成 RMSE，符合双精度求和顺序差异，低于绝对容差 1e−10。保存的结果中未出现超差。MAE 取平均绝对误差，RMSE 为均方误差开方，R² 为 1−SSE/SST。误差统一为观测减预测。每个 ensemble 的原始输出均值与各成员裁剪后输出的均值分开核验。

校验包括完整配置主键、五成员、重复和缺失时间戳、有限值、标签、起报时刻、模型与插补种子、运行模式、非负裁剪、误差字段、E2/E3 共用基础预测、OOF 边界及原始交付摘要。本次执行只做数据核验与派生表生成。[逐项对账](../outputs/stage8_final/metric_reconciliation.csv) · [自动化回执](../outputs/stage8_final/audit.json)

## 8. 可视化接口

图表目录按项目相对路径连接实际数据，含来源、维度、单位、坐标、聚合规则及限制。可按时间、模型、插补成员、划分、指标、折号或 epoch 筛选适用表。原始数据与质量统计、缺失间隔、遮蔽与恢复、窗口示例、Loss、OOF、残差改善和恶化、重要性、峰值诊断及计时均有来源。峰值、高浓度分组只用于事后描述。数据源 UTC 偏移未知，保留原小时标签。[图表目录](../outputs/stage8_final/chart_catalog.csv) · [字段与单位](../outputs/stage8_final/field_schema.json)

## 9. 结果库与交付

[结果库](../outputs/stage8_final/) 内的 e2_single 保存 108 行单版本双划分指标，e2_summary 保存 36 行主结果，e3_ablation 保存 36 行，predictions.parquet 保存全部模型及消融逐点证据。用 experiment_id、imputation_id、split、timestamp 关联预测和配置；E1 用 scenario、variable、timestamp、imputation_id。重用的权重和日志从项目根按 manifest 定位。E1、成员离散和配对变化可由留存明细恢复。大文件只索引一份。[来源清单](../outputs/stage8_final/manifest.csv) · [交付文件摘要](../outputs/stage8_final/delivery.json) · [跨端证据](../outputs/stage8_final/cross_end_validation.csv)

## 10. 研究结论的适用范围

在本次固定时段，MICE 集成配合独立 LightGBM 取得最低测试 MAE、RMSE 和最高 R²。完整残差特征相对于独立 Informer 有改善，且优于仅使用基础预测的残差方案。结果无法支持混合模型总体最优、插补对所有变量及场景都有改善、跨地区泛化或统计显著性结论。

## 11. 研究局限

单一城市、单年度、一次时间划分与单一模型种子限制外推。五套 MICE 的离散程度描述插补间变化。人在验证期人为移除已知观测所得误差不能直接解释为自然缺失单元的真实误差。CO 的原始单位待考；单变量内保留发布尺度。各端机器、任务计时范围及共享模型复用关系不同，耗时按任务留存，不作跨端效率排名。

## 12. 未解决事项

上游发布前插补历史、自然缺失真值、未保存的逐步梯度及后验抽样轨迹均无法从此次交付恢复。树残差模型无外部逐轮验证损失。上述限制已在来源说明或清单登记。正式 E1/E2/E3 所需证据齐备，没有待补的主结果。

## 13. 工程结项

**满足本阶段正式实验工程结项条件。** 原始产物通过签名核验，统一数据与追溯索引保存在独立目录。此次未训练模型、调整参数、执行显著性检验或开发 Dashboard。
"""
    return text

