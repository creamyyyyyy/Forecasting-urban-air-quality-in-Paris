# PARIS AIR LAB · 二十张图的数据映射

源路径相对 outputs/dashboard_data，前端路径相对 dashboard/public/data。原数据包 manifest.csv 可继续追溯到实验原件。
Mean 为单一均值插补；预测端 MICE 为编号 01–05 的五成员最终预测均值。CO 保存来源尺度，单位待确认。

## C01 · 五污染物年度浓度缩略图

|项目|实际口径|
|---|---|
|页面|研究总览|
|冻结来源|01_data_exploration/hourly_cleaned.csv；01_data_exploration/observed_mask.csv；04_model_performance/all_pollutants_summary_v2.csv|
|字段与映射|小时主键 timestamp；PM2_5→PM2.5，PM10/NO/NO2/CO 同名；stats 来自 test 主配置去重|
|筛选|2023 全年；原始观测掩码适用|
|聚合|完整时间网格按源小时排列，缺失保留 null|
|单位|PM2.5、PM10、NO、NO2 使用 µg/m³；CO 的来源单位待确认|
|样本|每目标 8,760 个小时|
|前端文件|overview/annual.json|
|完整性|已核验|

## C02 · 综合 Skill 矩阵

|项目|实际口径|
|---|---|
|页面|研究总览|
|冻结来源|04_model_performance/skill_scores_v2.csv；04_model_performance/all_pollutants_summary_v2.csv|
|字段与映射|target_pollutant→行，model_name→列，rmse_skill→Skill，rmse→提示|
|筛选|ensemble，test|
|聚合|每格一条正式记录，色域与 C10 同为全库最大绝对 Skill 的对称区间|
|单位|Skill 无量纲；RMSE 为目标单位|
|样本|五污染物、十模型；以污染物原始有效观测为评价范围。CO 沿用待确认的原数据源单位。|
|前端文件|overview/skill.json|
|完整性|完整|

## C03 · 全年缺失矩阵

|项目|实际口径|
|---|---|
|页面|数据与插补|
|冻结来源|01_data_exploration/observed_mask.csv|
|字段与映射|timestamp 与十个布尔变量列；missing[变量]=闭区间小时索引对|
|筛选|全年原始掩码|
|聚合|游程编码无损表示缺失位置；其余小时为有效观测|
|单位|布尔状态|
|样本|2023 年 8,760 小时 × 10 个变量|
|前端文件|imputation/mask.json|
|完整性|已核验|

## C04 · 污染物自相关

|项目|实际口径|
|---|---|
|页面|数据与插补|
|冻结来源|01_data_exploration/stage9/data_analysis/acf_by_lag.csv|
|字段与映射|target_pollutant/lag/acf/n→同目标 [lag,acf,n]；lag 与目标构成筛选后唯一键|
|筛选|split=train；imputation_id=observed|
|聚合|读取冻结结果，n 为两端均有原始观测的配对数|
|单位|lag 为小时，ACF 无量纲|
|样本|五目标训练段，lag 1–168|
|前端文件|imputation/{PM25,PM10,NO,NO2,CO}.json|
|完整性|已核验|

## C05 · 人工缺失恢复

|项目|实际口径|
|---|---|
|页面|数据与插补|
|冻结来源|02_imputation/e1_imputation_details.parquet|
|字段与映射|scenario/variable/timestamp/imputation_id 唯一；y_true、y_imputed 展宽为 [timestamp,y_true,mean,ensemble]|
|筛选|validation；mean、ensemble；五个污染物，三种场景|
|聚合|逐点展示全部被遮蔽小时，不连接非相邻记录|
|单位|PM2.5、PM10、NO、NO2 使用 µg/m³；CO 的来源单位待确认|
|样本|E1 验证段被人工遮蔽且真实值已知的位置|
|前端文件|imputation/{PM25,PM10,NO,NO2,CO}.json|
|完整性|已核验|

## C06 · E1 插补改善率

|项目|实际口径|
|---|---|
|页面|数据与插补|
|冻结来源|02_imputation/e1_imputation_metrics.csv；02_imputation/stage9/imputation_analysis/imputation_relative_improvement.csv|
|字段与映射|variable/scenario/imputation_id、n、unit、mae、rmse；改善率与 *_reduction_pct 核对|
|筛选|validation；mean 与 ensemble；全十个 E1 变量|
|聚合|100 × (1 − ensemble指标/mean指标)|
|单位|改善率 %；悬浮值按 variable 的来源单位|
|样本|10 变量 × 3 场景 × 2 指标|
|前端文件|imputation/improvement.json|
|完整性|已核验|

## C07 · MICE 预测收益拆分

|项目|实际口径|
|---|---|
|页面|数据与插补|
|冻结来源|02_imputation/e5/ensemble_analysis/ensemble_benefit_decomposition.csv；04_model_performance/all_pollutants_summary_v2.csv；04_model_performance/all_pollutants_single_v2.csv|
|字段与映射|target_pollutant/model_name 筛选后唯一；M0/M1/M2、G_member/G_ensemble/G_total|
|筛选|test；metric=rmse|
|聚合|读取冻结分解并验证五成员指标均值 M1、逐时集成指标 M2 及加法恒等式|
|单位|PM2.5、PM10、NO、NO2 使用 µg/m³；CO 的来源单位待确认|
|样本|5 个污染物 × 10 模型|
|前端文件|imputation/{PM25,PM10,NO,NO2,CO}.json|
|完整性|已核验|

## C08 · 真实观测与多模型预测

|项目|实际口径|
|---|---|
|页面|预测性能|
|冻结来源|04_model_performance/predictions/{PM25,PM10,NO,NO2,CO}.parquet；01_data_exploration/hourly_cleaned.csv；01_data_exploration/observed_mask.csv；06_peak_analysis/stage9/peak_analysis/peak_case_catalog.csv|
|字段与映射|timestamp→时间，y_true→observed，model_name/y_pred→逐模型曲线，start/end→初始窗|
|筛选|mean 或 ensemble，test 或 validation|
|聚合|按划分完整小时网格左对齐，掩码缺失处保留 null。PM2.5/NO 测试使用冻结 peak_1 案例，其余用该划分前 72 小时|
|单位|目标浓度单位|
|样本|五污染物、十模型；以污染物原始有效观测为评价范围。CO 沿用待确认的原数据源单位。|
|前端文件|performance/predictions/{污染物}_{mean / ensemble}_{test / validation}.json|
|完整性|完整|

## C09 · 十模型动态排行榜

|项目|实际口径|
|---|---|
|页面|预测性能|
|冻结来源|04_model_performance/all_pollutants_summary_v2.csv；04_model_performance/skill_scores_v2.csv|
|字段与映射|model_name→类别，mae/rmse/r2/rmse_skill→排序值，n→样本数|
|筛选|单污染物、单方案、单划分|
|聚合|全划分正式指标，误差升序，R²/Skill 降序|
|单位|MAE/RMSE 为目标单位，R²/Skill 无量纲|
|样本|五污染物、十模型；以污染物原始有效观测为评价范围。CO 沿用待确认的原数据源单位。|
|前端文件|performance/metrics.json|
|完整性|完整|

## C10 · 跨污染物 Skill

|项目|实际口径|
|---|---|
|页面|预测性能|
|冻结来源|04_model_performance/skill_scores_v2.csv；04_model_performance/all_pollutants_summary_v2.csv|
|字段与映射|target_pollutant/model_name→矩阵坐标，rmse_skill→色值，rmse→提示|
|筛选|单方案、单划分|
|聚合|与 C02 同色域。按相同配置的 Persistence 归一化|
|单位|Skill 无量纲|
|样本|五污染物、十模型；以污染物原始有效观测为评价范围。CO 沿用待确认的原数据源单位。|
|前端文件|performance/metrics.json|
|完整性|完整|

## C11 · 观测与预测散点

|项目|实际口径|
|---|---|
|页面|预测性能|
|冻结来源|04_model_performance/predictions/{PM25,PM10,NO,NO2,CO}.parquet；01_data_exploration/hourly_cleaned.csv|
|字段与映射|timestamp→配对键，y_true/y_pred→横/纵坐标|
|筛选|单模型、单污染物、单方案、单划分|
|聚合|仅逐时有效观测，等范围横纵轴|
|单位|目标浓度单位|
|样本|五污染物、十模型；以污染物原始有效观测为评价范围。CO 沿用待确认的原数据源单位。|
|前端文件|performance/predictions/{污染物}_{mean / ensemble}_{test / validation}.json|
|完整性|完整|

## C12 · 误差分布箱线图

|项目|实际口径|
|---|---|
|页面|预测性能|
|冻结来源|04_model_performance/predictions/{PM25,PM10,NO,NO2,CO}.parquet|
|字段与映射|timestamp/y_true/y_pred/model_name→按模型统计 y_true−y_pred|
|筛选|单污染物、单方案、全划分有效时刻|
|聚合|线性插值计算 Q1、中位数和 Q3；须线为落在 Q1−1.5 IQR、Q3+1.5 IQR 内的最小和最大实测误差|
|单位|目标浓度单位|
|样本|五污染物、十模型；以污染物原始有效观测为评价范围。CO 沿用待确认的原数据源单位。|
|前端文件|performance/predictions/{污染物}_{mean / ensemble}_{test / validation}.json|
|完整性|完整|

## C13 · PM2.5 残差消融

|项目|实际口径|
|---|---|
|页面|异构残差学习|
|冻结来源|04_model_performance/e3_ablation.csv|
|字段与映射|model_variant → A1/A2/A3；mae,rmse,r2,n|
|筛选|imputation_id=ensemble, split=test|
|聚合|直接读冻结指标|
|单位|MAE/RMSE µg/m³，R² 无量纲|
|样本|PM2.5 三个正式消融组|
|前端文件|residual/summary.json|
|完整性|已核验|

## C14 · 两种残差框架收益

|项目|实际口径|
|---|---|
|页面|异构残差学习|
|冻结来源|04_model_performance/e5_residual_benefit.csv；04_model_performance/all_pollutants_summary_v2.csv|
|字段与映射|target_pollutant,imputation_id,base_model,hybrid_model,base_rmse,hybrid_rmse,improvement_pct|
|筛选|split=test；mean/ensemble|
|聚合|100×(1−混合RMSE/基础RMSE)，与发布改善率核对|
|单位|%|
|样本|5 目标 × 2 版本 × 2 基础模型|
|前端文件|residual/summary.json|
|完整性|已核验|

## C15 · 真实与预测残差

|项目|实际口径|
|---|---|
|页面|异构残差学习|
|冻结来源|04_model_performance/predictions/{PM25,PM10,NO,NO2,CO}.parquet；05_residual_analysis/e5/residual_analysis/residual_prediction_metrics.csv；05_residual_analysis/pm25_stage9/residual_analysis/residual_case_catalog.csv|
|字段与映射|timestamp,y_true,y_pred_base_raw,residual_true,residual_pred,y_pred,model_name,r2,pearson|
|筛选|测试、已观测、两混合模型、mean/ensemble|
|聚合|逐点真实残差=y_true−raw基础预测；MICE 比较五成员平均修正与对应真实残差；正式最终预测为成员截断后平均。演示为固定首日有效值，缺口填 null|
|单位|随目标取原浓度单位；CO 原数据源单位待确认|
|样本|全体目标有效测试小时；演示为 2023-10-20|
|前端文件|residual/{污染物}_{mean / ensemble}.json|
|完整性|已核验|

## C16 · NO2 修正误差贡献

|项目|实际口径|
|---|---|
|页面|异构残差学习|
|冻结来源|05_residual_analysis/e5/residual_analysis/residual_error_contribution.csv；06_peak_analysis/stage9/peak_analysis/concentration_thresholds.csv|
|字段与映射|dimension,group,n,delta_se_sum；P50,P80,P95|
|筛选|NO2、LSTM-LightGBM、test、mean/ensemble、overall/concentration_group|
|聚合|组内 Σ[(y−基础评分预测)²−(y−混合预测)²]；对照整体与逐时平方误差差额|
|单位|(µg/m³)²|
|样本|NO2 全部有效测试小时，以训练期 P50/P80/P95 划四组|
|前端文件|residual/summary.json|
|完整性|已核验|

## C17 · 基础与混合模型 RMSE

|项目|实际口径|
|---|---|
|页面|异构残差学习|
|冻结来源|04_model_performance/e5_residual_benefit.csv；04_model_performance/all_pollutants_summary_v2.csv|
|字段与映射|base_model,hybrid_model,base_rmse,hybrid_rmse|
|筛选|test；选择目标与 mean/ensemble|
|聚合|直接读取已核对的基础/混合指标并连接|
|单位|随目标取原浓度单位；CO 原数据源单位待确认|
|样本|两基础模型与对应混合模型|
|前端文件|residual/summary.json|
|完整性|已核验|

## C18 · 固定峰值事件

|项目|实际口径|
|---|---|
|页面|深度发现与结论|
|冻结来源|06_peak_analysis/stage9/peak_analysis/peak_case_catalog.csv；06_peak_analysis/stage9/peak_analysis/peak_case_series.parquet；06_peak_analysis/e5/peak_analysis/peak_case_series.parquet；06_peak_analysis/stage9/peak_analysis/concentration_thresholds.csv|
|字段与映射|case_id,start,end,focus_start,focus_end,timestamp,y_true,y_pred,model_name,P95|
|筛选|PM2.5/NO、原固定案例、测试、mean/ensemble|
|聚合|依原案例时间戳对齐四模型；补全小时网格，缺失留 null；按目标显示训练 P95|
|单位|µg/m³|
|样本|16 个已登记案例及各自冻结窗口|
|前端文件|insights/summary.json；insights/{case_id}_{mean / ensemble}.json|
|完整性|已核验|

## C19 · 快速变化情景收益

|项目|实际口径|
|---|---|
|页面|深度发现与结论|
|冻结来源|06_peak_analysis/e5/peak_analysis/rapid_change_metrics.csv；06_peak_analysis/stage9/peak_analysis/rapid_change_thresholds.csv|
|字段与映射|change_group,model_name,imputation_id,target_pollutant,rmse,n,abs_delta_P90|
|筛选|test、rapid_up/rapid_down、两基础模型及对应混合模型|
|聚合|同组样本计算 100×(1−混合RMSE/基础RMSE)|
|单位|改善率 %；阈值与 RMSE 为目标源单位|
|样本|相邻有效小时变化绝对值达到冻结训练 P90，按符号分组|
|前端文件|insights/summary.json|
|完整性|已核验|

## C20 · 配对 Bootstrap 统计证据

|项目|实际口径|
|---|---|
|页面|深度发现与结论|
|冻结来源|07_statistical_analysis/{stage9,e5}/statistical_tests/{bootstrap_results,bootstrap_comparison_registry}.csv|
|字段与映射|comparison_id,candidate,reference,candidate_version,observed,ci_low,ci_high,valid_hours,valid_replicates|
|筛选|relative_rmse_pct、24 h、5000 次、同版本、四组指定比较|
|聚合|直接取相对 RMSE 差的原点估计及原百分位区间，候选减参照|
|单位|%|
|样本|1752 连续测试小时内保留目标掩码；逐项 95% 区间|
|前端文件|insights/summary.json|
|完整性|已核验|

## 来源表字段类型与定位键

以下逐文件读取冻结字段字典。组合键用于同文件内定位；跨表连接采用上方各图指定的科学维度。

### 01_data_exploration/hourly_cleaned.csv

记录定位：split、timestamp

字段类型：`timestamp` (str)，`wind_direction` (float64)，`wind_speed` (float64)，`visibility` (float64)，`temperature` (float64)，`sea_level_pressure` (float64)，`CO` (float64)，`PM10` (float64)，`PM2_5` (float64)，`NO` (float64)，`NO2` (float64)，`column_6_raw` (str)，`target_raw` (float64)，`csv_row` (float64)，`y_true` (float64)，`target_observed` (bool)，`split` (str)

### 01_data_exploration/observed_mask.csv

记录定位：timestamp

字段类型：`timestamp` (str)，`wind_direction` (bool)，`wind_speed` (bool)，`visibility` (bool)，`temperature` (bool)，`sea_level_pressure` (bool)，`CO` (bool)，`PM10` (bool)，`PM2_5` (bool)，`NO` (bool)，`NO2` (bool)

### 01_data_exploration/stage9/data_analysis/acf_by_lag.csv

记录定位：target_pollutant、imputation_id、split、method、lag

字段类型：`target_pollutant` (str)，`split` (str)，`unit` (str)，`imputation_id` (str)，`lag` (int64)，`n` (int64)，`acf` (float64)，`method` (str)

### 02_imputation/e1_imputation_details.parquet

记录定位：imputation_id、split、scenario、variable、method、timestamp

字段类型：`scenario` (large_string)，`timestamp` (timestamp[us])，`variable` (large_string)，`method` (large_string)，`imputation_id` (large_string)，`y_true` (double)，`y_imputed` (double)，`error` (double)，`abs_error` (double)，`squared_error` (double)，`split` (large_string)，`source_file` (large_string)，`unit` (large_string)，`config_id` (large_string)，`experiment_id` (large_string)，`imputation_method` (large_string)

### 02_imputation/e1_imputation_metrics.csv

记录定位：imputation_id、split、scenario、variable、method

字段类型：`scenario` (str)，`variable` (str)，`imputation_id` (str)，`n` (int64)，`mae` (float64)，`rmse` (float64)，`unit` (str)，`method` (str)，`config_id` (str)，`split` (str)，`experiment_id` (str)，`source_file` (str)，`imputation_method` (str)，`mae_change_pct_vs_mean` (float64)，`rmse_change_pct_vs_mean` (float64)

### 02_imputation/e5/ensemble_analysis/ensemble_benefit_decomposition.csv

记录定位：target_pollutant、model_name、split、metric

字段类型：`target_pollutant` (str)，`model_name` (str)，`split` (str)，`metric` (str)，`M0` (float64)，`M1` (float64)，`M2` (float64)，`G_total` (float64)，`G_member` (float64)，`G_ensemble` (float64)，`total_pct` (float64)，`member_pct` (float64)，`ensemble_pct` (float64)，`mean_member_variance` (float64)

### 02_imputation/stage9/imputation_analysis/imputation_relative_improvement.csv

记录定位：imputation_id、scenario、variable

字段类型：`scenario` (str)，`variable` (str)，`imputation_id` (str)，`unit` (str)，`mae_reduction` (float64)，`rmse_reduction` (float64)，`mae_reduction_pct` (float64)，`rmse_reduction_pct` (float64)

### 04_model_performance/all_pollutants_single_v2.csv

记录定位：target_pollutant、model_name、imputation_id、split、model_variant

字段类型：`target_pollutant` (str)，`model_name` (str)，`imputation_id` (str)，`split` (str)，`unit` (str)，`imputation_method` (str)，`model_variant` (str)，`experiment_id` (str)，`source_side` (str)，`n` (int64)，`mae` (float64)，`mse` (float64)，`rmse` (float64)，`r2` (float64)

### 04_model_performance/all_pollutants_summary_v2.csv

记录定位：target_pollutant、model_name、imputation_id、split、model_variant

字段类型：`target_pollutant` (str)，`model_name` (str)，`imputation_id` (str)，`split` (str)，`unit` (str)，`imputation_method` (str)，`model_variant` (str)，`experiment_id` (str)，`source_side` (str)，`n` (int64)，`mae` (float64)，`mse` (float64)，`rmse` (float64)，`r2` (float64)

### 04_model_performance/e3_ablation.csv

记录定位：model_name、imputation_id、split、model_variant

字段类型：`experiment_id` (str)，`model_name` (str)，`model_variant` (str)，`imputation_method` (str)，`imputation_id` (str)，`split` (str)，`config_id` (str)，`source_file` (str)，`n` (int64)，`mae` (float64)，`rmse` (float64)，`r2` (float64)

### 04_model_performance/e5_residual_benefit.csv

记录定位：target_pollutant、imputation_id、split、base_model

字段类型：`target_pollutant` (str)，`imputation_id` (str)，`split` (str)，`base_rmse` (float64)，`hybrid_rmse` (float64)，`base_model` (str)，`hybrid_model` (str)，`rmse_reduction` (float64)，`improvement_pct` (float64)

### 04_model_performance/predictions/CO.parquet

记录定位：target_pollutant、model_name、imputation_id、split、timestamp

字段类型：`target_pollutant` (large_string)，`unit` (large_string)，`experiment_id` (large_string)，`run_id` (large_string)，`model_name` (large_string)，`original_model_name` (large_string)，`model_variant` (large_string)，`imputation_method` (large_string)，`imputation_id` (large_string)，`split` (large_string)，`timestamp` (timestamp[us])，`forecast_origin` (timestamp[us])，`y_true` (double)，`y_pred_raw` (double)，`y_pred` (double)，`error` (double)，`observed` (bool)，`seed` (double)，`imputation_seed` (double)，`source_side` (large_string)，`source_experiment` (large_string)，`source_path` (large_string)，`config_id` (large_string)，`y_pred_base_raw` (double)，`residual_true` (double)，`residual_pred` (double)，`observed_flag` (bool)，`base_pred_raw` (double)，`base_pred` (double)

### 04_model_performance/predictions/NO.parquet

记录定位：target_pollutant、model_name、imputation_id、split、timestamp

字段类型：`target_pollutant` (large_string)，`unit` (large_string)，`experiment_id` (large_string)，`run_id` (large_string)，`model_name` (large_string)，`original_model_name` (large_string)，`model_variant` (large_string)，`imputation_method` (large_string)，`imputation_id` (large_string)，`split` (large_string)，`timestamp` (timestamp[us])，`forecast_origin` (timestamp[us])，`y_true` (double)，`y_pred_raw` (double)，`y_pred` (double)，`error` (double)，`observed` (bool)，`seed` (double)，`imputation_seed` (double)，`source_side` (large_string)，`source_experiment` (large_string)，`source_path` (large_string)，`config_id` (large_string)，`y_pred_base_raw` (double)，`residual_true` (double)，`residual_pred` (double)，`observed_flag` (bool)，`base_pred_raw` (double)，`base_pred` (double)

### 04_model_performance/predictions/NO2.parquet

记录定位：target_pollutant、model_name、imputation_id、split、timestamp

字段类型：`target_pollutant` (large_string)，`unit` (large_string)，`experiment_id` (large_string)，`run_id` (large_string)，`model_name` (large_string)，`original_model_name` (large_string)，`model_variant` (large_string)，`imputation_method` (large_string)，`imputation_id` (large_string)，`split` (large_string)，`timestamp` (timestamp[us])，`forecast_origin` (timestamp[us])，`y_true` (double)，`y_pred_raw` (double)，`y_pred` (double)，`error` (double)，`observed` (bool)，`seed` (double)，`imputation_seed` (double)，`source_side` (large_string)，`source_experiment` (large_string)，`source_path` (large_string)，`config_id` (large_string)，`y_pred_base_raw` (double)，`residual_true` (double)，`residual_pred` (double)，`observed_flag` (bool)，`base_pred_raw` (double)，`base_pred` (double)

### 04_model_performance/predictions/PM10.parquet

记录定位：target_pollutant、model_name、imputation_id、split、timestamp

字段类型：`target_pollutant` (large_string)，`unit` (large_string)，`experiment_id` (large_string)，`run_id` (large_string)，`model_name` (large_string)，`original_model_name` (large_string)，`model_variant` (large_string)，`imputation_method` (large_string)，`imputation_id` (large_string)，`split` (large_string)，`timestamp` (timestamp[us])，`forecast_origin` (timestamp[us])，`y_true` (double)，`y_pred_raw` (double)，`y_pred` (double)，`error` (double)，`observed` (bool)，`seed` (double)，`imputation_seed` (double)，`source_side` (large_string)，`source_experiment` (large_string)，`source_path` (large_string)，`config_id` (large_string)，`y_pred_base_raw` (double)，`residual_true` (double)，`residual_pred` (double)，`observed_flag` (bool)，`base_pred_raw` (double)，`base_pred` (double)

### 04_model_performance/predictions/PM25.parquet

记录定位：target_pollutant、model_name、imputation_id、split、timestamp

字段类型：`target_pollutant` (large_string)，`unit` (large_string)，`experiment_id` (large_string)，`run_id` (large_string)，`model_name` (large_string)，`original_model_name` (large_string)，`model_variant` (large_string)，`imputation_method` (large_string)，`imputation_id` (large_string)，`split` (large_string)，`timestamp` (timestamp[us])，`forecast_origin` (timestamp[us])，`y_true` (double)，`y_pred_raw` (double)，`y_pred` (double)，`error` (double)，`observed` (bool)，`seed` (double)，`imputation_seed` (double)，`source_side` (large_string)，`source_experiment` (large_string)，`source_path` (large_string)，`config_id` (large_string)，`y_pred_base_raw` (double)，`residual_true` (double)，`residual_pred` (double)，`observed_flag` (bool)，`base_pred_raw` (double)，`base_pred` (double)

### 04_model_performance/skill_scores_v2.csv

记录定位：target_pollutant、model_name、imputation_id、split

字段类型：`target_pollutant` (str)，`imputation_id` (str)，`split` (str)，`model_name` (str)，`n` (int64)，`rmse` (float64)，`persistence_rmse` (float64)，`rmse_skill` (float64)

### 05_residual_analysis/e5/residual_analysis/residual_error_contribution.csv

记录定位：文件内记录序号（从 0 起）

字段类型：`target_pollutant` (str)，`imputation_id` (str)，`split` (str)，`dimension` (str)，`group` (str)，`n` (int64)，`improved` (float64)，`delta_se_sum` (float64)，`delta_mse` (float64)，`positive_se` (float64)，`negative_se` (float64)，`base_rmse` (float64)，`hybrid_rmse` (float64)，`rmse_reduction` (float64)，`model_name` (str)

### 05_residual_analysis/e5/residual_analysis/residual_prediction_metrics.csv

记录定位：target_pollutant、model_name、imputation_id、split

字段类型：`target_pollutant` (str)，`imputation_id` (str)，`split` (str)，`n` (int64)，`mae` (float64)，`mse` (float64)，`rmse` (float64)，`r2` (float64)，`bias` (float64)，`under` (float64)，`over` (float64)，`median_ae` (float64)，`p90_ae` (float64)，`p95_ae` (float64)，`pearson` (float64)，`model_name` (str)

### 05_residual_analysis/pm25_stage9/residual_analysis/residual_case_catalog.csv

记录定位：case_id

字段类型：`case_id` (str)，`start` (str)，`end` (str)

### 06_peak_analysis/e5/peak_analysis/peak_case_series.parquet

记录定位：target_pollutant、model_name、imputation_id、split、case_id、timestamp

字段类型：`timestamp` (timestamp[us])，`model_name` (large_string)，`target_pollutant` (large_string)，`imputation_id` (large_string)，`split` (large_string)，`y_true` (double)，`y_pred` (double)，`error` (double)，`case_id` (large_string)

### 06_peak_analysis/e5/peak_analysis/rapid_change_metrics.csv

记录定位：target_pollutant、model_name、imputation_id、split、change_group

字段类型：`target_pollutant` (str)，`model_name` (str)，`imputation_id` (str)，`split` (str)，`change_group` (str)，`direction_accuracy` (float64)，`n` (int64)，`mae` (float64)，`mse` (float64)，`rmse` (float64)，`r2` (float64)，`bias` (float64)，`under` (float64)，`over` (float64)，`median_ae` (float64)，`p90_ae` (float64)，`p95_ae` (float64)，`informer_rmse` (float64)，`rmse_reduction_vs_informer` (float64)

### 06_peak_analysis/stage9/peak_analysis/concentration_thresholds.csv

记录定位：target_pollutant

字段类型：`target_pollutant` (str)，`source` (str)，`unit` (str)，`P50` (float64)，`P80` (float64)，`P90` (float64)，`P95` (float64)，`P99` (float64)

### 06_peak_analysis/stage9/peak_analysis/peak_case_catalog.csv

记录定位：target_pollutant、case_id

字段类型：`target_pollutant` (str)，`case_id` (str)，`selection` (str)，`focus_start` (str)，`focus_end` (str)，`start` (str)，`end` (str)，`post_hoc` (bool)

### 06_peak_analysis/stage9/peak_analysis/peak_case_series.parquet

记录定位：target_pollutant、model_name、imputation_id、split、case_id、timestamp

字段类型：`target_pollutant` (large_string)，`model_name` (large_string)，`imputation_id` (large_string)，`split` (large_string)，`timestamp` (timestamp[us])，`y_true` (double)，`y_pred` (double)，`error` (double)，`case_id` (large_string)

### 06_peak_analysis/stage9/peak_analysis/rapid_change_thresholds.csv

记录定位：target_pollutant

字段类型：`target_pollutant` (str)，`source` (str)，`abs_delta_P50` (float64)，`abs_delta_P90` (float64)

### 07_statistical_analysis/e5/statistical_tests/bootstrap_comparison_registry.csv

记录定位：target_pollutant、comparison_id、reference

字段类型：`comparison_id` (str)，`comparison_group` (str)，`target_pollutant` (str)，`candidate` (str)，`candidate_version` (str)，`reference` (str)，`reference_version` (str)

### 07_statistical_analysis/e5/statistical_tests/bootstrap_results.csv

记录定位：target_pollutant、metric、comparison_id、block_hours、reference

字段类型：`comparison_id` (str)，`comparison_group` (str)，`target_pollutant` (str)，`candidate` (str)，`candidate_version` (str)，`reference` (str)，`reference_version` (str)，`metric` (str)，`block_hours` (int64)，`observed` (float64)，`bootstrap_mean` (float64)，`se` (float64)，`ci_low` (float64)，`ci_high` (float64)，`direction` (str)，`valid_replicates` (int64)，`grid_hours` (int64)，`valid_hours` (int64)，`seed` (int64)

### 07_statistical_analysis/stage9/statistical_tests/bootstrap_comparison_registry.csv

记录定位：target_pollutant、comparison_id、reference

字段类型：`comparison_id` (str)，`comparison_group` (str)，`target_pollutant` (str)，`candidate` (str)，`candidate_version` (str)，`reference` (str)，`reference_version` (str)

### 07_statistical_analysis/stage9/statistical_tests/bootstrap_results.csv

记录定位：target_pollutant、metric、comparison_id、block_hours、reference

字段类型：`comparison_id` (str)，`comparison_group` (str)，`target_pollutant` (str)，`candidate` (str)，`candidate_version` (str)，`reference` (str)，`reference_version` (str)，`metric` (str)，`block_hours` (int64)，`observed` (float64)，`bootstrap_mean` (float64)，`se` (float64)，`ci_low` (float64)，`ci_high` (float64)，`direction` (str)，`valid_replicates` (int64)，`valid_hours` (int64)，`grid_hours` (int64)

## 发现卡的证据

首页 overview/findings.json 是 insights/summary.json 的 findings 字段副本。35/50 与 9/10 来自测试主表的配对 RMSE 和组内最小值，7/10 来自 E5 基础/混合比较，1/10 来自快速上升组 RMSE。
