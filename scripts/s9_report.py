from s9_common import *

def table(f):
    def cell(v):
        if pd.isna(v):return "—"
        if isinstance(v,(float,np.floating)):return f"{v:.4f}".rstrip("0").rstrip(".")
        return str(v).replace("|"," / ")
    return "\n".join(["| "+" | ".join(map(str,f.columns))+" |","|"+"---|"*len(f.columns),*["| "+" | ".join(map(cell,r))+" |" for r in f.itertuples(index=False,name=None)]])

def report(audit=None):
    from s9_summary import tab
    ranks=read(OUT/"model_rankings.csv")
    winners=ranks.query("split=='test' and rmse_rank==1").pivot(index="target_pollutant",columns="imputation_id",values="model_name").reset_index()
    profile=tab("cross_pollutant_analysis","pollutant_characteristics").query("imputation_id=='ensemble'")
    imp=tab("imputation_analysis","imputation_metrics_extended").query("variable=='PM2_5' and imputation_id=='ensemble'")
    de=tab("ensemble_analysis","ensemble_benefit_decomposition").query("metric=='rmse' and split=='test'")
    training=tab("training_analysis","convergence_diagnostics").query("target_pollutant=='PM2.5'").copy()
    training["scope"]=np.where(training.fold_id.isna(),"final","OOF")
    train=training.groupby(["model_name","scope"]).agg(runs=("epochs","size"),median_best=("best_epoch","median"),median_stop=("epochs","median"),at_cap=("at_cap","sum"),last_val_slope=("val_slope_last5","median")).reset_index()
    res=tab("residual_analysis","residual_error_contribution").query("split=='test' and imputation_id=='ensemble' and dimension=='overall'").copy()
    res["rmse_gain_pct"]=100*res.rmse_reduction/res.base_rmse
    tail=tab("residual_analysis","residual_error_by_concentration").query("target_pollutant=='NO' and split=='test' and imputation_id=='ensemble'")
    abl=tab("residual_analysis","pm25_ablation_analysis").query("imputation_id=='ensemble' and concentration_group=='all'")
    stack=tab("stacking_analysis","simple_average_diagnostics").query("split=='test' and imputation_id=='ensemble' and target_pollutant in ['NO','CO']")
    shifts=tab("stacking_analysis","stacking_input_distribution_shift").query("split=='test' and imputation_id=='ensemble' and field in ['RF','GBM','y_true']")
    peaks=tab("peak_analysis","event_level_model_metrics").query("split=='test' and imputation_id=='ensemble' and model_name in ['LightGBM','Informer-LightGBM','Persistence']")
    event=peaks.groupby(["target_pollutant","model_name"]).agg(events=("event_id","size"),mean_peak_bias=("amplitude_error","mean"),mean_peak_time_shift_h=("timing_error_hours","mean")).reset_index()
    boot=tab("statistical_tests","bootstrap_results").query("metric=='delta_rmse'")
    counts=boot.groupby(["comparison_group","direction"]).size().unstack(fill_value=0).reset_index()
    shape=tab("feature_importance","shap_summary").groupby(["model_name","feature_name"]).mean_abs_shap.mean().reset_index().sort_values("mean_abs_shap",ascending=False).groupby("model_name").head(3)
    importance=tab("feature_importance","feature_group_importance").query("importance_type=='gain' and imputation_id=='mice_01'")
    importance=importance[importance.model_key.str.match("LightGBM/|Informer-LightGBM/")].sort_values("group_share",ascending=False).drop_duplicates(["target_pollutant","model_key"])
    ci=boot.query("comparison_group in ['C','E']")
    status="等待最终验收" if audit is None else audit["status"]
    overview=f"**{status}。** 五个目标的 315 组正式配置保持原定义。本次分析使用冻结预测、原始观测和保存的训练过程。数据源除五目标冻结库外，还包括经摘要核验的旧版 PM2.5 分析；SHAP 只复用并验证规定的十个 MICE 树模型。"
    intro="本阶段关注三个不同的问题：逐点改善能否降低尾部大误差，平均预测能否补偿较弱的单成员，以及这些差异在同一测试时段的连续小时块重采样下是否稳定。"
    facts=[
        "五种污染物训练期 Lag-1 有效配对相关为 0.912–0.973，Lag-168 仅为 0.196–0.365。CO 与 NO 的短时持续性支持使用上一小时浓度为强参照，但 PM2.5 的 Lag-1 更高，测试集仍由树模型领先。相关系数本身不足以选模型。",
        "PM10 验证期有 37.38% 小时缺少真实浓度，测试期为 3.42%；同时均值从 17.97 降至 13.50 µg/m³。验证第一名 LSTM、测试第一名 RF 对应明显不同的时段与样本构成。",
        f"测试 45 组 RMSE 配对中，成员平均性能改善 {int((de.G_member>0).sum())} 组，预测平均在 {int((de.G_ensemble>0).sum())} 组带来额外收益，最终改善 {int((de.G_total>0).sum())} 组。NO 的 LSTM 成员平均损失 0.3263，集成挽回 0.0148，整体 RMSE 仍上升 5.53%。",
        "NO 的 MICE 残差修正在 1,740 个测试时刻中改善 86.26%，整体 RMSE 从 6.1895 降至 5.7946，降幅 6.38%。正向平方误差贡献为 10,151.25，负向贡献为 −1,917.97，其中高浓度组贡献 −1,341.36 的恶化量。12 月 16 日 10 时一个峰值时刻就抵消 666.03。多数小误差改善和少数大误差恶化可以同时出现。",
        "PM2.5 的 MICE 测试 RMSE 为 A1 2.4011、A2 2.8214、A3 1.8634 µg/m³。仅凭基础预测学习修正量恶化了测试表现，加入完整历史特征后的 A3 获得改善。这个对照仅覆盖 PM2.5。",
        "NO 与 CO 的 MICE 测试中，RF 和 GBM 误差相关分别为 0.911、0.917。等权平均的 RMSE 分别为 4.8767、0.03573，Stacking 为 8.1392、0.07844。CO 的三项比较区间均支持组合损失；NO 的三个区间跨零。事后简单平均仅用于诊断。",
        "训练期 P95 定义了 PM2.5 的 11 个测试事件、NO 的 36 个测试事件。MICE 混合模型的事件峰幅平均偏差分别为 −0.47 和 −10.60 µg/m³。NO 测试高浓度识别中，混合模型 Precision 为 0.854、Recall 为 0.598，高浓度时刻仍有漏报。",
        "主块长 24 小时时，MICE 的 45 组 RMSE 差异区间有 25 组完全低于零、6 组完全高于零、14 组跨零。完整残差修正的 10 组区间均完全低于零，在 12、48、72 小时块长下方向保持。结果限于当前冻结预测与固定测试时段。"]
    sections=["# 巴黎五污染物单步预测 · 第九阶段深度实验分析","## 1　执行范围与验收",overview,intro,
        "## 2　浓度分布与时序特征",facts[0],table(profile[["target_pollutant","train_lag_1","train_lag_24","train_lag_168","relative_volatility","test_persistence_r2"]]),facts[1],"Lag 指源小时。原始观测仅配对两端有效小时；完整插补 ACF 使用自协方差，PACF 使用 Levinson–Durbin 递推。短期变化量也要求两端均有观测。CO 和 NO 的 MICE 测试中，各自仅有 6 个有效时刻的前一小时依赖插补，持续性基线的整体表现主要来自观测连续的时段。",
        "## 3　缺失模式与 E1 插补质量","同一组已知真值的人工遮蔽允许直接比较插补误差。PM2.5 随机遮蔽时 MICE 明显降低 RMSE；连续 12 小时遮蔽时降幅仅 2.06%。被遮蔽的连续历史减少了可用近邻信息，这是可能解释。限于少数区块，不能把每个小时视为独立缺失事件，天然缺失机制亦不能由这些结果判定。",table(imp[["scenario","n","mae","rmse","rmse_reduction_pct"]]),
        "## 4　MICE 成员与集成",facts[2],table(de.query("model_name=='Informer' or (target_pollutant=='CO' and model_name=='Informer-LightGBM') or (target_pollutant=='NO' and model_name=='LSTM')")[["target_pollutant","model_name","M0","M1","M2","G_member","G_ensemble"]]),"M0 为 Mean 计分，M1 为五个冻结成员各自计分的算术平均，M2 为逐时平均预测的计分。两项收益相加等于整体收益。五成员 MSE 均值和集成 MSE 的差等于逐时成员总体方差的均值；RMSE 拆分没有套用 MSE 恒等式。",
        "## 5　模型训练与收敛","PM2.5 的 6 个 LSTM 运行均达到 30 轮上限。Informer 最佳轮数、停止轮数与末五轮验证斜率随版本和折变化。上限本身不能认定欠拟合。下表只在同一模型和阶段内汇总。模型复杂度及真实耗时单列；共享的 Informer 与 RF/GBM 成本不能跨模型重复累加。",table(train),
        "## 6　完整残差学习",facts[3],table(res[["target_pollutant","n","improved","positive_se","negative_se","rmse_gain_pct"]]),table(tail[["group","n","improved","positive_se","negative_se","base_rmse","hybrid_rmse"]]),"OOF 基础预测用于构造训练残差；测试时采用 Raw 基础值加预测修正，再按冻结协议计分。对集成先按成员裁剪再平均。残差树训练内输出不计作其自身折外性能。各折的残差分位数、与基础值及历史特征的相关、Wasserstein 距离与 KS 描述量见 residual_analysis。",
        "## 7　PM2.5 消融",facts[4],table(abl[["model_variant","split","n","mae","rmse","r2","mean_delta_ae"]]),
        "## 8　Stacking 的测试损失",facts[5],table(stack[["target_pollutant","model_name","mae","rmse","r2"]]),table(shifts[["target_pollutant","field","oof_mean","evaluation_mean","wasserstein"]]),"两种目标的 RF 测试输入均值均高于 OOF 均值。基学习器误差相近、输入分布偏移与测试损失同时出现；这些观测不能单独识别元模型过拟合。",
        "## 9　原生重要性与树模型贡献","按模型、折、成员和同种重要性口径归一化。下表列出每种目标第一套 MICE 直接树和残差树最重要的 Gain 特征组。PM2.5 五成员直接 LightGBM 平均绝对贡献最大的是上一小时浓度；残差树则是预测变化量。后者解释残差修正量。成员平均绝对贡献不等于集成模型的精确贡献。",table(importance[["target_pollutant","model_key","feature_group","group_share"]]),table(shape),
        "## 10　高浓度、快速变化与事件峰值",facts[6],table(event),"P80、P90、P95、P99 均源自训练期有效观测；阈值集合相互嵌套。事件按真实连续小时分段，缺失和划分边界做标记。窗口内峰时差只描述峰值对齐。case 目录对称保存改善与恶化、前三个事件和按时间选取的普通事件。",
        "## 11　配对移动块 Bootstrap",facts[7],table(counts),table(ci[["comparison_group","target_pollutant","candidate","reference","observed","ci_low","ci_high"]]),"83 组各做 5,000 次配对抽样，先在完整 1,752 小时测试网格取连续块，截至原网格长度，再依原观测状态计分。候选减参照的负 RMSE 差表示候选占优。区间为逐比较百分位区间，未校正多重性。",
        "## 12　跨污染物适用性",table(winners),"CO 由持续性基线领先；NO 的首位随插补方案变化。PM10 和 NO2 的两个测试首位均为 RF；完整残差修正虽在各条件下改善 Informer，仍无测试总排名第一。五污染物共同测试时刻为 1,686 个，共同验证时刻为 877 个；10 组测试首位只有 PM2.5 Mean 从 RF 切换至 LightGBM。分目标 Skill 与高浓度排名见 cross_pollutant_analysis。",
        "## 13　研究发现的证据等级","直接事实包括冻结计分、样本数和误差变化；描述性关联包括历史相关、分布偏移和训练曲线差异；统计证据限于指定的块重采样；互补性不足等机制解释仍是假设。结构化发现可按 evidence_file、evidence_filter 回查。","## 14　研究限制",*tab("summary","limitations").limitation.tolist(),
        "## 15　可视化数据资产","分析数据目录为 outputs/stage9_analysis/five_pollutants。manifest.csv 提供文件身份与行数，chart_catalog.csv 给出坐标和可用筛选字段，field_schema.json 记录列、误差方向及尺度。旧 PM2.5 分析与冻结五目标预测继续沿原路径访问。",
        "## 16　实际运行与复核","统一入口为 scripts/15_stage9_analysis.py。prepare 校核输入；run --module 可分模块执行；all --resume 核验模块输入、代码及输出摘要后续跑；status 查看回执；validate 单独进行只读分析验收。模块统计及真实开始、结束时间见 execution_status.csv。"]
    def before(heading,paragraphs):
        i=sections.index(heading)
        sections[i:i]=paragraphs
    av=tab("imputation_analysis","auxiliary_information_availability").query("variable=='PM2_5'").groupby("scenario")[["other_observed","history_count_6h","hours_since_observed"]].mean().reset_index()
    before("## 4　MICE 成员与集成",["PM2.5 的随机遮蔽位置平均还有约八个同期辅助变量可见，连续遮蔽位置则为零。后者距最近可见 PM2.5 的平均间隔也从约一小时升至 6.5 小时。这支持信息可用性与收益差异有关的解释。",table(av)])
    rd=tab("residual_analysis","residual_distribution_shift").query("fold_id=='all' and feature_name=='residual_true' and split=='test' and imputation_id=='ensemble'")
    quality=tab("residual_analysis","residual_prediction_metrics").query("split=='test' and imputation_id=='ensemble'")
    before("## 7　PM2.5 消融",["NO 的 OOF 基础残差均值接近零，到测试期转负，PM2.5 的基础残差均值也由正转负。各目标实际残差与修正量均正相关，但 NO2 的残差 R² 略低于零。修正后优于不修正，与优于一个已知测试残差均值的基准是不同的问题。",table(rd[["target_pollutant","oof_mean","evaluation_mean","wasserstein","ks_statistic"]]),table(quality[["target_pollutant","mae","rmse","r2","pearson"]])])
    ab=tab("residual_analysis","pm25_ablation_analysis").query("split=='test' and concentration_group=='all' and imputation_id in @MICE").groupby("model_variant").rmse.agg(["min","max","std"]).reset_index()
    before("## 8　Stacking 的测试损失",["在五个 MICE 单成员之间，A2 测试 RMSE 的样本标准差为 0.269，A3 为 0.039。同一模型种子下，更完整的特征同时伴随较低成员误差和较小成员差异。",table(ab)])
    sg=tab("feature_importance","feature_importance_normalized").query("target_pollutant in ['NO','CO'] and model_name=='Stacking' and stage=='final' and imputation_id in @MICE and importance_type=='gain'").groupby(["target_pollutant","feature_name"]).normalized.mean().reset_index()
    before("## 9　原生重要性与树模型贡献",["按训练 Gain 计，两个元模型赋予 RF 与 GBM 的相对重要性见下表。Gain 是分裂带来的目标改善，不能作为线性组合权重。P95 测试时刻上，NO 的 Stacking 平均预测为 10.53、实测为 28.05 µg/m³；CO 分别为 0.2693 和 0.4663 源单位。高值输出明显受压缩。",table(sg)])
    rapid=tab("peak_analysis","rapid_change_metrics").query("target_pollutant in ['PM2.5','NO'] and model_name=='Informer-LightGBM' and imputation_id=='ensemble' and split=='test' and change_group in ['rapid_up','rapid_down','stable']")
    before("## 11　配对移动块 Bootstrap",["NO 混合模型在快速上升时的 RMSE 为 18.62，平稳时为 0.70 µg/m³；上升方向判断正确率约 57.7%。方向正确仍可能低估上升幅度。",table(rapid[["target_pollutant","change_group","n","rmse","direction_accuracy","under","over"]])])
    if audit:
        sections.append(f"最终验收通过 {audit['checks_passed']} 项检查，0 失败。冻结输入 {audit['protected_files']} 项前后摘要一致。11 个模块最终成功运行的累计计算耗时 {audit['module_seconds']:.1f} 秒，验收耗时 {audit['validation_seconds']:.1f} 秒。最终模块回执不含开发、首次失败及调试时间。")
        sections.append("实际复现命令\n\n```powershell\npython -B scripts/15_stage9_analysis.py prepare\npython -B scripts/15_stage9_analysis.py all --resume\npython -B scripts/15_stage9_analysis.py status\npython -B scripts/15_stage9_analysis.py validate\n```")
        Path("docs/stage9_analysis_report.md").write_text("\n\n".join(sections)+"\n",encoding="utf8")
    else:
        (DEST/"summary/key_results.md").write_text("\n\n".join(["# 五污染物核心研究结果",*facts,table(winners),"验收状态及逐项检查见上一级 audit.json；各组的区间、负收益和峰值案例均保留。"])+"\n",encoding="utf8")


