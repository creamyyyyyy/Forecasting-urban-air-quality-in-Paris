"""Publish a Chinese validation report from the measured outputs."""
from e4_final_io import *

def table(f):
    def display(v):
        if pd.isna(v): return "—"
        if isinstance(v,(np.floating,float)): return f"{v:.5f}".rstrip("0").rstrip(".")
        return str(v).replace("|"," / ")
    return "\n".join(["| "+" | ".join(map(str,f.columns))+" |","|"+"---|"*len(f.columns),*["| "+" | ".join(map(display,row))+" |" for row in f.itertuples(index=False,name=None)]])

def publish(audit):
    def get(name):
        return pd.read_csv(OUT/(name+".csv"))
    ranking=get("model_rankings")
    best=ranking[ranking.rmse_rank==1][KEY+["rmse","rmse_skill"]]
    sample=get("pollutant_sample_counts").pivot(index="target_pollutant",columns="split",values="n").reset_index()
    benefit=get("mice_benefit_by_pollutant")
    residual=get("residual_benefit_by_pollutant")
    both=get("hybrid_model_comparison")
    avg=get("cross_pollutant_average_rank").merge(get("model_win_counts"),on=["model_name","imputation_id","split"])
    common=get("common_timestamp_metrics")
    changed=common.query("rmse_rank==1 and rmse_rank_formal!=1")[KEY+["rmse_rank_formal"]]
    tests=audit["tests"]
    header=f"**{audit['status']}。可以基于冻结结果进入第九阶段。** 五种目标共 315 个独立配置、630 行验证与测试指标、{audit['predictions']:,} 条预测。正式评价逐时使用当前目标的原始有效观测。"
    restrictions="原始 Data_Dictionary.docx 在 Carbon monoxide 项列出 mg/m³ 或 µg/m³，并注明 Confirm unit。CO 保留发布数值，物理单位待上游确认。五种目标来自巴黎同一城市、同一年和同一次时间划分，各模型使用同一模型种子。等权跨目标统计仅描述这一组实验。各端硬件和计时范围不同。"
    optional="未保存逐优化步梯度、各次 MICE 内部后验抽样路径；天然缺测位置没有真值。残差树只记录训练 L1。特征顺序、权重及矩阵可用于后续解释，本阶段未计算 SHAP。伙伴端无需为本阶段补交核心文件。"
    testnote=("首次用默认 PyTorch 运行旧套件，28 项中 1 项历史 Informer smoke 回放失败，21/234 个值超出原测试容差，最大差异 2.861023e-06。按项目冻结路径选择 PyTorch 2.5.1+cpu 后，旧套件 28/28 通过。两次全量旧套件均触发阶段二既有用例在 360 小时的修改副本上进行临时插补器拟合，阶段四用例还在内存中拟合了 smoke 的 Stacking 元模型副本。这些操作均未写回正式插补、权重或预测。这是对本阶段禁止重新训练或拟合约束的一项执行偏差。复现入口仅执行无拟合的相关回归。新增共同时间戳测试的首版有一处查询变量作用域错误，已修复并通过正式验收套件。")
    sections=["# 第 8.5 阶段五污染物整体验收","## 验收结论",header,"## 来源和冻结保护",
        f"递归扫描伙伴交付、本端 E4、历史冻结库和公共引用共 {audit['source_files']} 个文件。partner_delivery 下四个目标各自提供 checkpoints、features、predictions、results、logs、visualization_data 和 configs。audit 与 reproduce 提供公共记录，total 为汇总，历史 PM2.5 交付位于 pm2-5-mean-mice-e1-mean-15/outputs。CO 的 supplemental_smoke 和各 smoke 已隔离。正式实验只从明确的目录读取。源清单共 {audit['source_comparisons']} 次 SHA-256 比较，四条差异均系同一份 README.md，与阶段八记录一致。验收末再次对扫描源文件逐项比对。", 
        "## 数据、模型与评价口径","Zenodo 17167030 v1，使用清洗小时表和原观测掩码。先剔除不足 24 小时的历史窗口。训练止于 2023-08-22 13:00，验证从下一小时至 10-19 23:00，测试从 10-20 00:00 至 12-31 23:00。按源小时标签预测前方 1 小时。模型种子 42，五套插补种子 42–46，各成员分别裁剪后取算术平均。已逐时回取同版插补表的前 1 小时和前 168 小时浓度核验两种持续性模型。",table(sample[["target_pollutant","train","validation","test"]]),
        "## E4 九模型正式结果","下表每行对应一个独立计分配置。完整精度保存在 e4_summary.csv；Mean 与 ensemble 为主比较。"]
    for t in E4:
        f=ranking[ranking.target_pollutant==t].pivot(index=["imputation_id","model_name"],columns="split",values=["mae","rmse","r2"])
        f.columns=[f"{s}_{m}" for m,s in f.columns]
        sections.extend(["### "+t,table(f.reset_index())])
    sections+=["## 五种污染物最优模型及跨目标排名","按各污染物、插补方案和划分使用完整精度排序。MAE 与 RMSE 升序，R² 降序；相等值共用最小名次，下一名跳号。RMSE-based Skill Score 为 1 − RMSE模型 / RMSE持续性。跨目标各占相同权重。",table(best),table(avg[["model_name","imputation_id","split","rmse_rank","wins"]]),"## MICE 方案收益","正值表示 RMSE 下降。相对收益包含改变插补数据和五成员预测集成两项影响。分母为零时收益率为空。",table(benefit.pivot(index=["target_pollutant","model_name"],columns="split",values="rmse_reduction_pct").reset_index()),
        "## Informer 残差修正","下表为相对独立 Informer 的 RMSE 降幅及逐点绝对误差变化。五种目标的 20 项整体 RMSE 比较均改善，单个时刻仍有恶化。",table(residual[GROUP_COLS+["rmse_reduction_pct","improved_n","worsened_n","unchanged_n"]]),
        "## Stacking 与残差混合","before 为 Stacking，after 为 Informer-LightGBM。直接 LightGBM 是同任务的独立对照。详细表另含各对照排名。",table(both[GROUP_COLS+["Random Forest_rmse","Gradient Boosting_rmse","rmse_before","Informer_rmse","LightGBM_rmse","rmse_after","rmse_reduction_pct"]]),
        "## 共同评价时刻","五目标交集为验证 877 小时、测试 1,686 小时。下表列出覆盖率及第一名发生变化的条件。正式测试排名中，仅 PM2.5 Mean 在交集上由 Random Forest 变为 LightGBM。",table(get("common_timestamp_coverage")),table(changed),
        "## OOF 和信息边界","E4 两侧各核对 72 个目标－版本－折组合。Stacking 在三个扩展窗口用折内历史拟合，逐折核对 RF、GBM 折外预测与观测，按 RF、GBM 顺序重建元模型输入，并用冻结权重核对最终预测。Informer 核对拟合、内部早停与预测边界、未来扰动检查及目标缩放通道；残差训练表逐折关联真实标签与基础预测。最终 A3 与独立 Informer 共享基础预测，未裁剪融合值等于基础值加预测残差。保留 PM2.5 历史输入。PM2.5 的原始双端验收回执与 E1、E3 冻结产物通过摘要核验。",
        "## 独立复算与规模",f"E4 有 216 个单版本与 36 个集成配置，共 252 个独立配置，其中主比较 72 个。五目标有 270 个单版本与 45 个集成配置，其中主比较 90 个。MAE、MSE、RMSE、R² 和样本数均从计分预测重算。{audit['metric_checks']} 条核对包含来源主表与单版表的重叠；最大绝对差 {audit['max_metric_difference']:.4g}，沿用绝对容差 1e-10。源表未发布 MSE 时单独标记由全精度 RMSE 平方导出。CO 伙伴端数量为 49 × (1360 + 1742) = 151998。",table(pd.read_csv(AUD/"prediction_count_validation.csv")),
        "## 统一数据和图表索引",f"manifest.csv 登记 {audit['assets']} 项真实文件，chart_catalog.csv 登记 {audit['charts']} 项图表输入。可由 target_pollutant、imputation_id、split、model_name 筛选统一长表；共享宽表由 unit_mapping.csv 映射字段。两端旧图表目录及字段字典也可从 manifest 查找。训练、推理、折内预处理和共享模型成本保留原端字段，Stacking 与基础 RF/GBM、Informer 与 A3 的共享成本应避免重复相加。",optional,
        "## 研究发现、适用范围与后续分析","CO 测试集两个方案都由 Persistence 领先，NO 从 Mean 的 Persistence 变为 MICE 的 LightGBM。PM10 与 NO2 的两种测试方案均由 Random Forest 领先。PM10 验证集 LSTM 领先，说明按不同时段描述排名很重要。Stacking 在部分目标上明显落后。建议第九阶段先检验短期自相关及周期性，再分开估计插补与集成收益；对照 Informer 收敛和修正前后误差，检查 Stacking OOF 与测试输入分布、特征重要性、高浓度峰值和配对时间序列块 Bootstrap 区间。机制和外部泛化能力仍待验证。",restrictions,
        "## 自动化测试与运行说明",testnote,f"本次只读验收套件 {tests['run']} 项通过，0 失败，0 跳过，含 3 项新增发布测试。详见 audit/acceptance_tests.log 与 audit/regression.log。","## 交付和复现",
        "输出根目录为 outputs/stage8_5_e4/final。audit/ 保存逐项审计；validated/ 按目标缓存已验证分区；all_pollutants_predictions.parquet 与 e4_predictions.parquet 支持条件读取。delivery.json 登记交付摘要。依次执行以下命令可复现；all 可代替分步命令。","\u0060\u0060\u0060powershell\n$env:PM25_TORCH_SITE='D:/torchvenv/Lib/site-packages'\npython -B scripts/14_validate_e4_final.py scan\npython -B scripts/14_validate_e4_final.py validate\npython -B scripts/14_validate_e4_final.py merge\npython -B scripts/14_validate_e4_final.py analyze\npython -B scripts/14_validate_e4_final.py accept\n\u0060\u0060\u0060","首次排查运行 python -B -m unittest discover -s tests -v，按文档指定 PyTorch 后用 python -B -W ignore -m unittest discover -s tests -v 复核。后续应使用上方只读入口。"]
    # Compact ranks and skills for each pollutant, split and method.
    ranks=[]
    for key,group in ranking.groupby(GROUP_COLS):
        ranks.append(dict(zip(GROUP_COLS,key),排名及Skill=" → ".join(f"{r.model_name} ({r.rmse_skill:+.3f})" for r in group.sort_values("rmse_rank").itertuples())))
    summary=["# 五污染物核心结果",header,table(sample),"## RMSE 排名及相对 Persistence 的 Skill",table(pd.DataFrame(ranks)),
        "## 测试集 MICE 收益","下表给出九模型中改善个数和收益率范围。",table(benefit.query("split=='test'")[["target_pollutant","target_pollutant_improved_count","target_pollutant_pct_min","target_pollutant_pct_max"]].drop_duplicates()),
        "## 两种混合模型","按相同评价时刻比较。残差修正收益为相对独立 Informer 的 RMSE 降幅，Stacking 与混合模型列为各自 RMSE。",table(residual[GROUP_COLS+["rmse_reduction_pct"]].merge(both[GROUP_COLS+["rmse_before","rmse_after"]],on=GROUP_COLS)),
        "## 异常与边界",sections[sections.index("## 研究发现、适用范围与后续分析")+1],restrictions,optional,testnote]
    (OUT/"key_results.md").write_text("\n\n".join(summary)+"\n",encoding="utf8")
    Path("docs/stage8_5_final_validation.md").write_text("\n\n".join(sections)+"\n",encoding="utf8")

GROUP_COLS=["target_pollutant","imputation_id","split"]



