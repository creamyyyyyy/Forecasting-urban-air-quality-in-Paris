"""Display metadata for the stage 1–4 audit (paths relative to visualization_data)."""
CHARTS = [
    # title, file, filter, x, y, unit, aggregation, presentation use, caveat
    ("全年真实 PM2.5", "../../data/processed/hourly_cleaned.csv","target_observed","timestamp","y_true","µg/m³","逐小时","数据介绍","缺口断线"),
    ("分区变量分布","data/variable_summary.csv","单一 variable","split","p25,median,p75,p95","variable.unit","使用已存分位数","数据介绍","跨单位分面"),
    ("缺失区间长度","data/missing_intervals.csv","单一 variable","length_hours","区间数","h","按长度计数","数据质量","原因或划分变化处断开"),
    ("变量相关性","data/correlation.csv","train","variable_a,variable_b","spearman","1","成对有效观测","探索分析","成对样本数不同"),
    ("日内周期","data/periodic_summary.csv","train, group_type=hour","group_value","mean","variable.unit","按变量","周期性","仅有效值"),
    ("时间划分","data/split_boundaries.csv","全部","start,end","split","h","区间","实验设计","源文件小时标签"),
    ("清洗前后示例","data/cleaning_examples.csv","按 reason","timestamp","raw_value,cleaned_value","源单位","每原因首例","数据质量","无效值留空"),
    ("人工遮蔽分布","imputation/mask_details.parquet","单一 scenario_id","timestamp","variable","标记","逐点","E1 设计","同一掩码"),
    ("五套插补离散度","imputation/cell_ensemble.parquet","单变量、单场景","timestamp","min,mean,max","变量原单位","逐单元","插补差异","范围带不表示置信区间"),
    ("固定缺失窗口","imputation/examples.csv","PM2_5，按场景分面","timestamp","true_value,mean,ensemble","µg/m³","首个遮蔽点附近","E1 示例","非择优；mean 是 Mean 方法"),
    ("插补误差","imputation/metrics.csv","variable=PM2_5; imputation_id=mean/ensemble","scenario_id","mae,rmse","µg/m³","分指标","E1 结果","五套先平均预测"),
    ("24 小时窗口","features/window_examples.parquet","固定 sample_id、imputation_id","relative_hour","PM2_5","µg/m³","逐步","输入结构","target_value 是标签"),
    ("滚动特征","features/tabular_examples.csv","固定 imputation_id","timestamp","PM2_5_mean3,PM2_5_mean24","µg/m³","样本示例","特征工程","三个划分首个有效样本"),
    ("滞后相关","features/lag_correlation.csv","train","lag_hours","pearson","1","成对有效","描述性滞后","168 小时不扩展模型窗口"),
    ("LSTM 训练与验证损失","training/epoch_history.csv","按 imputation_id","epoch","train_loss,val_loss","缩放 MSE","每轮","训练检查","smoke"),
    ("模型耗时","training/run_summary.csv","stage=final","model_name","train_sec,inference_sec","s","分面","运行成本","Stacking 包含共享基础模型耗时"),
    ("提升树迭代曲线","training/tree_history.csv","stage=final","iteration","train_metric,val_metric","(µg/m³)²","逐轮","训练检查","检查点推理曲线不是原始回调"),
    ("随机森林深度","training/rf_summary.csv","按 fold_id","imputation_id","depth_mean,depth_max","层","按森林","模型结构","无 epoch loss"),
    ("扩展窗口折边界","oof/fold_boundaries.csv","单套插补","fit_start,prediction_end","fold_id","源小时","区间","无泄漏检查","Stacking smoke"),
    ("折外预测与真实值","oof/predictions.parquet","单模型、单套插补","timestamp","y_pred_base_raw,y_true","µg/m³","逐点","Stacking OOF","与 Informer 残差 OOF 分开"),
    ("基线验证 RMSE","evaluation/model_metrics.csv","smoke,validation","model_name","rmse","µg/m³","按插补版本","流程验证","非正式排名"),
    ("预测与实测散点","evaluation/all_predictions.parquet","单一 experiment_id","y_true","y_pred","µg/m³","逐点","验证诊断","234 个共享标签"),
    ("分组误差","evaluation/error_groups.csv","单一 experiment_id,group_type","group_value","rmse","µg/m³","按组","验证诊断","n<30 标记小组"),
    ("高浓度偏差","evaluation/peak_diagnostics.csv","按训练分位阈值","quantile","mean_error","µg/m³","阈值以上","事后诊断","只描述当前验证集"),
    ("树原生重要性","interpretability/tree_importance.csv","单模型/版本/折/importance_type","rank","importance_value","定义相关","同一模型内排名","模型说明","不同定义不可跨模型横比"),
    ("融合前后误差改善","residual/evaluation_predictions.parquet","未来 A2/A3","timestamp","abs_error_reduction","µg/m³","逐点","混合模型","待正式融合"),
    ("消融对比","evaluation/ablation_metrics.csv","未来 A1/A2/A3","variant","rmse","µg/m³","按配置","正式比较","待 E3"),
]

PENDING = {
    "oof/informer_predictions.parquet":"后续 Informer 三折训练时保存同折基础预测和截止时间。",
    "residual/training_features.parquet":"同折残差特征与训练内预测在阶段六落盘。",
    "residual/evaluation_predictions.parquet":"阶段六记录 A2/A3 逐点原始融合、截断与改善量。",
    "residual/summary.csv":"融合预测产生后分别汇总浓度误差及残差拟合误差。",
    "evaluation/ablation_metrics.csv":"阶段七 A1/A2/A3 正式结果产生后计算相对变化。",
    "evaluation/example_windows.csv":"封板测试预测产生后按首个完整24h/7天、观测峰值附近选窗。",
    "evaluation/formal_metrics":"阶段七收齐 18 个正式汇总和五个插补版本；先平均预测再算指标。",
    "interpretability/residual_importance":"残差 LightGBM 权重产生后提取 gain 和 split。",
}
UNAVAILABLE = {
    "imputation/iteration_trace.parquet":"检查点保存条件模型和迭代数，未存逐轮单元抽样值；不重放随机插补。",
    "imputation/runtime_by_variable":"历史只保留流水线总耗时，无逐变量、逐场景或独立 fit 计时。",
    "training/historical_wallclock":"未记录各基线训练起止墙钟时间、逐折独立训练及推理耗时；文件修改时间不能代替。",
    "training/weight_gradient_trajectory":"只有最佳 LSTM 权重和 epoch 日志，未存历史梯度或每步权重。",
    "data/natural_missing_truth":"发布前插补及原始缺失真值无逐点标注。",
}
