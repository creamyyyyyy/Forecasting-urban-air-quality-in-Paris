from s9_common import *

def tab(module,name):return read(DEST/module/(name+".csv"))
def cross_pollutant_analysis():
    mod="cross_pollutant_analysis"
    ranks=read(OUT/"model_rankings.csv")
    mice=read(OUT/"mice_benefit_by_pollutant.csv")
    residual=read(OUT/"residual_benefit_by_pollutant.csv")
    peak=tab("peak_analysis","high_concentration_metrics")
    dist=tab("data_analysis","data_distribution_summary").query("split=='train'").set_index("target_pollutant")
    ac=tab("data_analysis","acf_by_lag").query("split=='train' and imputation_id=='observed'").pivot(index="target_pollutant",columns="lag",values="acf")
    change=tab("data_analysis","change_distribution").query("split=='train' and lag==1").set_index("target_pollutant")
    n=read(OUT/"pollutant_sample_counts.csv").pivot(index="target_pollutant",columns="split",values="n")
    runs=tab("imputation_analysis","missing_runs")
    characteristics=[]
    for t in TARGETS:
        d=dist.loc[t]; tr=runs[(runs.variable==col(t))&(runs.start_split=="train")].copy()
        if len(tr):tr["train_hours"]=(pd.to_datetime(tr.end).clip(upper=pd.Timestamp("2023-08-22 13:00"))-pd.to_datetime(tr.start))/pd.Timedelta(hours=1)+1
        for v in MAIN:
            rank=ranks.query("target_pollutant==@t and split=='test' and imputation_id==@v")
            pers=rank.query("model_name=='Persistence'").iloc[0]
            learning=rank[~rank.model_name.isin(MODELS[:2])].nsmallest(1,"rmse").iloc[0]
            gain=mice.query("target_pollutant==@t and split=='test'").rmse_reduction_pct
            rr=residual.query("target_pollutant==@t and split=='test' and imputation_id==@v").rmse_reduction_pct.item()
            characteristics.append(dict(target_pollutant=t,unit=unit(t),imputation_id=v,n_train=n.at[t,"train"],n_validation=n.at[t,"validation"],n_test=n.at[t,"test"],train_missing_rate=d.missing_rate,train_longest_missing_hours=tr.train_hours.max() if len(tr) else 0,train_diff_std=change.at[t,"std"],relative_volatility=change.at[t,"std_ratio"],skew=d.skew if not callable(d.skew) else d["skew"],kurtosis=d["kurtosis"],p95_over_p50=ratio(d.p95,d.p50),**{f"train_lag_{i}":ac.at[t,i] for i in [1,3,6,24,168]},test_persistence_rmse=pers.rmse,test_persistence_r2=pers.r2,best_learning_model=learning.model_name,best_learning_skill=learning.rmse_skill,test_mice_improved=(gain>0).sum(),median_mice_gain_pct=gain.median(),test_residual_gain_pct=rr))
    save(mod,"pollutant_characteristics.csv",characteristics)
    save(mod,"cross_pollutant_skill_summary.csv",ranks)
    save(mod,"cross_pollutant_mice_summary.csv",mice)
    save(mod,"cross_pollutant_residual_summary.csv",residual)
    merged=peak.merge(ranks[GROUP+["rmse","rmse_rank","rmse_skill"]],on=GROUP,suffixes=("_peak","_overall"))
    merged["peak_rank"]=merged.groupby(["threshold","target_pollutant","imputation_id","split"]).rmse_peak.rank(method="min")
    save(mod,"cross_pollutant_peak_summary.csv",merged)
    common=read(OUT/"common_timestamp_metrics.csv")
    applicable=ranks.merge(common[GROUP+["rmse_rank_difference","rmse_difference"]],on=GROUP)
    save(mod,"model_applicability_summary.csv",applicable.merge(merged.query("threshold=='P95'")[GROUP+["rmse_peak","peak_rank"]],on=GROUP))
    evidence=[
        ("短期持续性与持续性基线","data_analysis/acf_by_lag.csv","split == 'train' and imputation_id == 'observed' and lag == 1","训练期最近一小时观测配对相关均超过 0.9；测试第一名仍随污染物改变。"),
        ("历史特征与树模型","feature_importance/shap_summary.csv","model_name == 'LightGBM' and feature_name == 'PM2_5_lag1'","PM2.5 直接 LightGBM 的最近浓度贡献突出，可结合 RF、LightGBM 的技能分数考察。"),
        ("PM10排名变化","data_analysis/split_distribution_comparison.csv","target_pollutant == 'PM10'","验证集缺测更密集且浓度均值更高，伴随 LSTM 至 RF 的首位变化。"),
        ("缺失与集成收益","ensemble_analysis/ensemble_benefit_decomposition.csv","metric == 'rmse' and split == 'test'","即使成员平均误差升高，预测平均仍可降低误差。"),
        ("残差可预测性","residual_analysis/residual_prediction_metrics.csv","split == 'test' and imputation_id == 'ensemble'","修正量对真实残差的跟踪程度和极端时刻误差共同影响计分收益。"),
        ("Stacking输入分布","stacking_analysis/stacking_input_distribution_shift.csv","split == 'test' and imputation_id == 'ensemble'","基模型误差相关及 OOF 输入分布与正式时段差异均可描述；单一原因不能识别。"),
        ("高浓度与整体表现","cross_pollutant_analysis/cross_pollutant_peak_summary.csv","threshold == 'P95' and split == 'test'","在同一目标下对照整体与高浓度排名，尾部样本量决定解释范围。")]
    save(mod,"applicability_evidence.csv",[dict(question=q,evidence_file=(DEST/p).as_posix(),evidence_filter=f,interpretation=desc) for q,p,f,desc in evidence])

def summary():
    import re
    mod="summary"
    specs=[
        ("时序持续性","data_analysis/acf_by_lag","lag == 1 and split == 'train' and imputation_id == 'observed'","acf","target_pollutant","direct_fact","训练期真实小时配对的 Lag-1 相关","相关性随时段或缺测构成变化"),
        ("缺失与插补","imputation_analysis/imputation_metrics_extended","variable == 'PM2_5' and imputation_id == 'ensemble'","rmse_reduction_pct","scenario","descriptive_association","人工遮蔽条件下 MICE 相对 Mean 的 RMSE 降幅","连续缺失场景仅包含有限事件"),
        ("模型成员与集成","ensemble_analysis/ensemble_benefit_decomposition","metric == 'rmse' and split == 'test' and target_pollutant == 'NO' and model_name == 'LSTM'","G_member","model_name","direct_fact","NO 的 LSTM 成员平均 RMSE 收益为负","集成平均可抵消一部分成员损失"),
        ("训练收敛","training_analysis/convergence_diagnostics","target_pollutant == 'PM2.5' and model_name == 'LSTM' and imputation_id == 'mean'","epochs","imputation_id","direct_fact","PM2.5 Mean LSTM 实际训练轮数","到达上限不足以判断欠拟合"),
        ("残差修正","residual_analysis/residual_error_by_concentration","target_pollutant == 'NO' and imputation_id == 'ensemble' and split == 'test'","improved","group","descriptive_association","NO 修正后绝对误差改善比例随浓度分层变化","高浓度时刻的大误差对整体 RMSE 权重更大"),
        ("消融","residual_analysis/pm25_ablation_analysis","concentration_group == 'all' and imputation_id == 'ensemble' and split == 'test'","rmse","model_variant","direct_fact","PM2.5 三种已冻结消融方案的测试 RMSE","仅对该目标比较完整特征的价值"),
        ("组合模型","stacking_analysis/base_model_complementarity","split == 'test' and imputation_id == 'ensemble' and target_pollutant in ['NO','CO']","error_corr","target_pollutant","descriptive_association","RF 与 GBM 的计分误差高度相关","输入分布变化也可能影响元模型"),
        ("特征解释","feature_importance/shap_summary","model_name == 'Informer-LightGBM' and imputation_id == 'mice_01' and rank == 1","mean_abs_shap","feature_name","direct_fact","一个残差树成员中平均绝对贡献最大的输入","贡献解释修正量，不能作因果归因"),
        ("峰值","peak_analysis/high_concentration_metrics","split == 'test' and imputation_id == 'ensemble' and threshold == 'P95' and model_name == 'Informer-LightGBM'","under","target_pollutant","direct_fact","真实高浓度时刻的低估比例","仅评价前方一小时"),
        ("区间估计","statistical_tests/bootstrap_results","comparison_group == 'B' and metric == 'delta_rmse' and candidate_version == 'ensemble'","ci_high","target_pollutant","statistical_evidence","残差修正相对 Informer 的点对点比较区间上限","固定预测与当前块抽样假设"),
        ("适用条件","cross_pollutant_analysis/pollutant_characteristics","imputation_id == 'ensemble'","best_learning_skill","target_pollutant","descriptive_association","各污染物最优学习模型相对 Persistence 的测试 Skill","五种同城污染物不能视为独立外部验证")]
    specs.extend([
        ("CO混合模型负收益","ensemble_analysis/ensemble_benefit_decomposition","metric == 'rmse' and split == 'test' and target_pollutant == 'CO' and model_name == 'Informer-LightGBM'","total_pct","model_name","direct_fact","CO 的混合模型在 MICE 方案下测试 RMSE 恶化","同目标模型间的方案收益不同"),
        ("普通时刻与极端误差","residual_analysis/residual_error_contribution","target_pollutant == 'NO' and split == 'test' and imputation_id == 'ensemble' and dimension == 'overall'","negative_se","group","direct_fact","恶化时刻抵消部分平方误差改善","贡献以本目标浓度平方计"),
        ("组合比较区间","statistical_tests/bootstrap_results","comparison_group == 'E' and metric == 'delta_rmse' and reference == 'simple_average'","ci_low","target_pollutant","statistical_evidence","Stacking 与事后简单平均比较的逐比较区间下限","区间限于当前冻结测试预测"),
        ("PM10可用观测","data_analysis/split_distribution_comparison","target_pollutant == 'PM10'","missing_rate","split","direct_fact","PM10 三个时期的缺失比例差异","划分时段、季节及环境条件同时不同")
    ])
    findings=[];charts=[];inventory=[];schema={}
    def index(p,module):
        fields=pq.ParquetFile(p).schema_arrow.names if p.suffix==".parquet" else pd.read_csv(p,nrows=0).columns.tolist()
        n=pq.ParquetFile(p).metadata.num_rows if p.suffix==".parquet" else len(pd.read_csv(p,usecols=[fields[0]]))
        schema[p.as_posix()]=fields
        inventory.append(dict(asset_id=hashlib.sha256(p.as_posix().encode()).hexdigest()[:16],analysis_module=module,relative_path=p.as_posix(),sha256=digest(p),file_size=p.stat().st_size,record_count=n,availability_status="available",file_format=p.suffix[1:]))
        return fields
    def chart(p,module,x,y,name,note,kind):
        fields=schema[p.as_posix()]
        dims=[k for k in ["target_pollutant","experiment_id","model_name","model_variant","imputation_method","imputation_id","split","timestamp","fold_id","epoch","metric","concentration_group","change_group","comparison_group","block_hours","scenario","variable","threshold","case_id","lag"] if k in fields]
        charts.append(dict(chart_id=f"s9_{len(charts)+1:03}",chart_name=name,analysis_module=module,source_file=p.as_posix(),chart_type=kind,x_field=x,y_field=y,group_field=dims[0] if dims else "",filter_dimensions=",".join(dims),unit=("比例或无量纲" if y in ["acf","pacf","pearson","spearman","error_corr","improved","under","normalized","recall","f1","rmse_skill"] else "%" if y.endswith("pct") else "按变量、指标与目标发布尺度"),aggregation_rule="按指定维度筛选后读取，禁止跨目标平均浓度误差",default_filter="split == 'test'" if "split" in dims else "",interpretation=note,limitation="巴黎单年度；CO 沿用未确认单位的源尺度",availability_status="available"))
        return charts[-1]["chart_id"]
    for folder in sorted(DEST.iterdir()):
        if not folder.is_dir() or folder.name in ["bootstrap_cache","receipts","summary"]:continue
        for p in sorted(folder.glob("*")):
            if p.suffix not in [".csv",".parquet"]: continue
            cols=index(p,folder.name)
            x=next((c for c in ["timestamp","lag","epoch","iteration","feature_name","comparison_id","target_pollutant","variable","model_name","event_id","imputation_id"] if c in cols),cols[0])
            y=next((c for c in ["acf","pacf","correlation","pearson","spearman","train_loss","train_metric","mean_abs_shap","normalized","G_total","identity_error","delta_se","rmse","rmse_peak","observed","ci_high","mae","missing_rate","mean","improved","recall","error_corr","wasserstein","value","member_std","hours","n"] if c in cols and c!=x),None)
            if y:chart(p,folder.name,x,y,p.stem.replace("_"," "),"单表字段见 field_schema.json","折线" if x in ["lag","timestamp","epoch","iteration"] else "分组比较")
    for p in [OUT/"model_rankings.csv",OUT/"common_timestamp_metrics.csv",OUT/"common_timestamp_coverage.csv",OUT/"cross_pollutant_average_rank.csv",OUT/"model_win_counts.csv",OLD/"imputation_analysis/imputation_case_catalog.csv"]:
        index(p,"frozen_reference")
    for p,x,y,title,note in [
        (OLD/"ensemble_analysis/member_prediction_spread.parquet","timestamp","member_std","PM2.5 消融成员逐时离散","按 A1、A2、A3 对应模型和划分筛选；保持 E3 单独范围"),
        (OLD/"imputation_analysis/missingness_timeline.parquet","timestamp","missing_variables","天然缺失逐时热力图","单个变量使用 missing_ 开头的布尔列；other_available 为可用辅助变量信息"),
        (OUT/"common_timestamp_metrics.csv","model_name","rmse_rank_difference","共同小时排名敏感性","共同时间戳仅用于比较评价时段的构成"),
        (OUT/"model_win_counts.csv","model_name","wins","正式测试与验证第一名次数","同一插补方式、同一数据划分统计")]:
        if p.as_posix() not in schema:index(p,"frozen_reference")
        chart(p,"frozen_reference",x,y,title,note,"分组比较")
    # Dedicated chart bindings for multi-series/time-window and interval views.
    for source,x,y,name,kind in [
        ("peak_analysis/peak_case_series.parquet","timestamp","y_pred","峰值事件及其前后24小时","折线"),
        ("peak_analysis/rapid_change_metrics.csv","change_group","rmse","快速上升、下降与平稳时刻","分组柱形"),
        ("peak_analysis/high_concentration_detection.csv","model_name","recall","P95状态识别","分组柱形"),
        ("peak_analysis/event_level_model_metrics.csv","event_id","timing_error_hours","事件内峰时偏差","散点"),
        ("stacking_analysis/stacking_case_series.parquet","timestamp","Stacking","Stacking与RF、GBM和等权平均","折线"),
        ("residual_analysis/residual_error_changes.parquet","residual_true","residual_pred","实测残差与修正量","散点"),
        ("residual_analysis/residual_error_changes.parquet","timestamp","delta_se","逐小时平方误差贡献","柱形"),
        ("statistical_tests/bootstrap_results.csv","comparison_id","observed","RMSE差异及逐比较95%区间","森林图"),
        ("statistical_tests/bootstrap_block_sensitivity.csv","block_hours","ci_high","区间对块长度的敏感性","区间图"),
        ("ensemble_analysis/member_prediction_spread.parquet","timestamp","member_std","五成员逐时预测离散度","折线"),
        ("imputation_analysis/imputation_case_series.parquet","timestamp","ensemble","固定遮蔽窗口插补对照","折线"),
        ("imputation_analysis/co_missingness.csv","variable","joint_missing_rate","变量共同缺失比例","热力图"),
        ("training_analysis/training_curves.parquet","epoch","val_loss","验证损失与最佳轮次","折线"),
        ("feature_importance/shap_summary.csv","feature_name","mean_abs_shap","成员平均绝对贡献","条形"),
        ("feature_importance/shap_values.parquet","timestamp","predicted_change","单样本残差修正贡献","按特征展开的条形图"),
        ("cross_pollutant_analysis/cross_pollutant_skill_summary.csv","model_name","rmse_skill","分目标技能分数","热力图")]:
        p=DEST/source
        require({x,y}<=set(schema[p.as_posix()]),source)
        chart(p,p.parent.name,x,y,name,"按同一目标、划分及版本读取",kind)
        if kind in ["森林图","区间图"]:
            charts[-1].update(lower_field="ci_low",upper_field="ci_high",default_filter="metric == 'delta_rmse'")
        if p.name=="shap_values.parquet":
            charts[-1].update(default_filter="model_name == 'Informer-LightGBM' and imputation_id == 'mice_01'",aggregation_rule="选择一个 timestamp，将本行非空特征列展开为特征名和有符号贡献；expected_value 为基线，不计作特征")
    for title,src,query,metric,x,typ,desc,lim in specs:
        p=DEST/(src+".csv");module=p.parent.name;frame=read(p).query(query)
        require(len(frame)>0,query)
        cid=chart(p,module,x,metric,title,desc,"分组比较")
        for _,r in frame.iterrows():
            condition=query+f" and {x} == {r[x]!r}"
            findings.append(dict(finding_id=f"F{len(findings)+1:03}",analysis_module=module,research_question=title,target_pollutant=r.get("target_pollutant","PM2.5" if title in ["消融","特征解释","缺失与插补"] else "shared"),finding_title=desc,finding_description=f"{r[x]}：{metric} = {r[metric]:.5g}",metric=metric,metric_value=r[metric],reference_model=r.get("reference","Mean" if title in ["缺失与插补","模型成员与集成"] else ""),candidate_model=r.get("candidate",r.get("model_name","")),evidence_file=p.as_posix(),evidence_filter=condition,evidence_type=typ,interpretation=desc,alternative_explanation=lim,limitation=lim,chart_id=cid,priority="P1" if module in ["feature_importance","training_analysis"] else "P0"))
    hypothesis=dict(findings[next(i for i,r in enumerate(findings) if r["analysis_module"]=="stacking_analysis")])
    hypothesis.update(finding_id="H001",evidence_type="mechanism_hypothesis",finding_title="基模型互补空间有限可能影响组合效果",interpretation="仍需独立时段才能区分分布差异、共享误差与学习式组合的影响。")
    findings.append(hypothesis)
    save("","analysis_findings.csv",findings)
    save(mod,"research_question_summary.csv",tab("cross_pollutant_analysis","applicability_evidence"))
    save(mod,"research_conclusion_matrix.csv",pd.DataFrame(findings)[["finding_id","research_question","evidence_type","finding_description","limitation","evidence_file","evidence_filter"]])
    limits=["巴黎单城市、2023 单年度及单次时间划分","模型种子固定，MICE 成员离散度仅覆盖五套插补输入","天然缺失没有真值，人工连续缺失事件有限","CO 单位待发布方确认","训练日志按既有记录；残差树仅有训练 L1，跨端计时不能直接排名","Bootstrap 不包含重训练与跨年不确定性；逐比较区间未作多重性校正","E4 与机制分析均为事后探索，特征贡献和分布偏移均不足以识别因果","旧版 PM2.5 分析入口源码未在当前工程保留；复用数据文件按旧交付摘要核验"]
    save(mod,"limitations.csv",[dict(limitation=s) for s in limits])
    for p in (DEST/mod).glob("*.csv"):index(p,mod)
    index(DEST/"analysis_findings.csv",mod)
    save("","chart_catalog.csv",charts);save("","manifest.csv",inventory)
    dump(DEST/"field_schema.json",dict(columns_by_path=schema,error="y_true - y_pred；正值为低估",delta_se="Informer SE - hybrid SE；正值改善",bootstrap="candidate - reference；负 RMSE 差有利于候选",G_total="Mean - ensemble (R² 方向相反)",null="分母为零、前一小时缺测、常数标签或来源未记录时留空",units={t:unit(t) for t in TARGETS},source_schema=(OUT/"field_schema.json").as_posix(),peak_amplitude_error="predicted maximum - observed maximum",residual_direction="真实残差绝对值 > 1e-10，预测残差非零且同号；过度修正为同号且预测幅度超过真实幅度 1e-10"))
    from s9_report import report
    report()

