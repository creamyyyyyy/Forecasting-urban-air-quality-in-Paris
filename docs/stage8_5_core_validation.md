# 阶段 8.5 · E4 本端独立验收

**120 项训练任务通过。** 四个目标各有 6 次最终 Informer、18 次折内 Informer 和 6 次完整残差 LightGBM。验证和测试共 32 行汇总、96 行单版本指标。各模型共享同一目标的有效时刻。此次独立交付涵盖本端两种核心模型。

## 目标参数化与共享数据

E4 入口将外部目标名称映射到清洗字段，按原观测掩码选择标签，按目标拟合 MinMaxScaler。十个输入通道保留 PM2.5 历史测量。完整 A3 中最近浓度、预测变化量及专属历史差分改用当前目标。公共滚动、极值、日历及缺失特征继续遵循原 A3 定义。PM2.5 特征接口通过逐列回归测试。网络结构、序列和树特征构造器、预测推理、时序折边界与原封板代码复用；新增任务入口写入独立目录。

六套主插补与 input scaler 直接读取。每个 OOF 折复用原本端对应折的已拟合插补器及输入 scaler，仅在相同截止日期前拟合当前目标的 scaler；折外输入由保存的插补器变换。实际目标样本及残差特征按本目标的时间戳重建。CO 的 mg/m³ 或 µg/m³ 归属仍待上游确认，未做单位换算。

## 样本与冻结配置

| target_pollutant | unit | split | n |
| --- | --- | --- | --- |
| CO | unresolved (mg/m³ or µg/m³) | test | 1742 |
| CO | unresolved (mg/m³ or µg/m³) | train | 5277 |
| CO | unresolved (mg/m³ or µg/m³) | validation | 1360 |
| NO | µg/m³ | test | 1740 |
| NO | µg/m³ | train | 5473 |
| NO | µg/m³ | validation | 1360 |
| NO2 | µg/m³ | test | 1740 |
| NO2 | µg/m³ | train | 5473 |
| NO2 | µg/m³ | validation | 1360 |
| PM10 | µg/m³ | test | 1692 |
| PM10 | µg/m³ | train | 4487 |
| PM10 | µg/m³ | validation | 878 |

训练止于 08-22 13:00，验证至 10-19 23:00，测试至 12-31 23:00，均为 2023 年源小时。标签来自真实观测，窗口为过去 24 小时，decoder 的未来测量为零。沿用阶段七正式设置，label_len 12、d_model 32、4 头、2 层编码器、1 层解码器、d_ff 64、ProbSparse、distil、dropout 0.1。Adam 0.001，batch 32，MSE，上限 30 轮、patience 5，模型种子 42，插补种子 42–46，CPU 4 线程。残差模型为 300 轮 regression_l1，参数详见 freeze.json。未对污染物单独选参。

## 预测结果与变化

| target_pollutant | unit | imputation_id | model_variant | split | n | mae | rmse | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CO | unresolved (mg/m³ or µg/m³) | ensemble | A1 | test | 1742 | 0.03463 | 0.06160 | 0.62423 |
| CO | unresolved (mg/m³ or µg/m³) | ensemble | A3 | test | 1742 | 0.02713 | 0.05615 | 0.68776 |
| CO | unresolved (mg/m³ or µg/m³) | ensemble | A1 | validation | 1360 | 0.04271 | 0.07484 | 0.67003 |
| CO | unresolved (mg/m³ or µg/m³) | ensemble | A3 | validation | 1360 | 0.03181 | 0.06617 | 0.74208 |
| CO | unresolved (mg/m³ or µg/m³) | mean | A1 | test | 1742 | 0.03922 | 0.06716 | 0.55329 |
| CO | unresolved (mg/m³ or µg/m³) | mean | A3 | test | 1742 | 0.02440 | 0.05461 | 0.70464 |
| CO | unresolved (mg/m³ or µg/m³) | mean | A1 | validation | 1360 | 0.04884 | 0.08180 | 0.60585 |
| CO | unresolved (mg/m³ or µg/m³) | mean | A3 | validation | 1360 | 0.03242 | 0.06707 | 0.73502 |
| NO | µg/m³ | ensemble | A1 | test | 1740 | 2.66980 | 6.18946 | 0.58420 |
| NO | µg/m³ | ensemble | A3 | test | 1740 | 1.56710 | 5.79462 | 0.63555 |
| NO | µg/m³ | ensemble | A1 | validation | 1360 | 5.34833 | 14.74590 | 0.55279 |
| NO | µg/m³ | ensemble | A3 | validation | 1360 | 4.12417 | 14.32475 | 0.57797 |
| NO | µg/m³ | mean | A1 | test | 1740 | 2.68307 | 7.39638 | 0.40622 |
| NO | µg/m³ | mean | A3 | test | 1740 | 1.72203 | 6.79850 | 0.49834 |
| NO | µg/m³ | mean | A1 | validation | 1360 | 5.08859 | 14.76164 | 0.55184 |
| NO | µg/m³ | mean | A3 | validation | 1360 | 4.06800 | 14.08867 | 0.59177 |
| NO2 | µg/m³ | ensemble | A1 | test | 1740 | 4.06620 | 5.66232 | 0.78092 |
| NO2 | µg/m³ | ensemble | A3 | test | 1740 | 3.75717 | 5.33029 | 0.80586 |
| NO2 | µg/m³ | ensemble | A1 | validation | 1360 | 6.31655 | 9.71655 | 0.80594 |
| NO2 | µg/m³ | ensemble | A3 | validation | 1360 | 5.62366 | 9.10602 | 0.82956 |
| NO2 | µg/m³ | mean | A1 | test | 1740 | 4.54091 | 6.16849 | 0.74000 |
| NO2 | µg/m³ | mean | A3 | test | 1740 | 3.91625 | 5.53425 | 0.79071 |
| NO2 | µg/m³ | mean | A1 | validation | 1360 | 6.38432 | 9.71144 | 0.80615 |
| NO2 | µg/m³ | mean | A3 | validation | 1360 | 5.52536 | 8.80419 | 0.84068 |
| PM10 | µg/m³ | ensemble | A1 | test | 1692 | 2.62284 | 3.66802 | 0.73735 |
| PM10 | µg/m³ | ensemble | A3 | test | 1692 | 2.07777 | 3.01410 | 0.82265 |
| PM10 | µg/m³ | ensemble | A1 | validation | 878 | 3.25028 | 4.75064 | 0.78591 |
| PM10 | µg/m³ | ensemble | A3 | validation | 878 | 2.71959 | 4.13144 | 0.83808 |
| PM10 | µg/m³ | mean | A1 | test | 1692 | 2.95788 | 4.07736 | 0.67546 |
| PM10 | µg/m³ | mean | A3 | test | 1692 | 2.30317 | 3.38952 | 0.77572 |
| PM10 | µg/m³ | mean | A1 | validation | 878 | 3.67232 | 5.24054 | 0.73948 |
| PM10 | µg/m³ | mean | A3 | validation | 878 | 2.93959 | 4.46380 | 0.81098 |

MAE、RMSE 保留各污染物单位，R² 无量纲。下表以同污染物、同划分的对照为分母，负 RMSE 变化表示误差下降。验证及负收益案例全部保留。

| target_pollutant | comparison | candidate | reference | rmse_change_pct | r2_delta |
| --- | --- | --- | --- | --- | --- |
| CO | MICE vs Mean | E4_CO_A1_ensemble_full | E4_CO_A1_mean_full | -8.28399 | 0.07095 |
| CO | MICE vs Mean | E4_CO_A3_ensemble_full | E4_CO_A3_mean_full | 2.81876 | -0.01689 |
| NO | MICE vs Mean | E4_NO_A1_ensemble_full | E4_NO_A1_mean_full | -16.31778 | 0.17797 |
| NO | MICE vs Mean | E4_NO_A3_ensemble_full | E4_NO_A3_mean_full | -14.76621 | 0.13721 |
| NO2 | MICE vs Mean | E4_NO2_A1_ensemble_full | E4_NO2_A1_mean_full | -8.20587 | 0.04092 |
| NO2 | MICE vs Mean | E4_NO2_A3_ensemble_full | E4_NO2_A3_mean_full | -3.68540 | 0.01514 |
| PM10 | MICE vs Mean | E4_PM10_A1_ensemble_full | E4_PM10_A1_mean_full | -10.03937 | 0.06189 |
| PM10 | MICE vs Mean | E4_PM10_A3_ensemble_full | E4_PM10_A3_mean_full | -11.07569 | 0.04693 |
| CO | hybrid vs Informer | E4_CO_A3_ensemble_full | E4_CO_A1_ensemble_full | -8.84345 | 0.06352 |
| CO | hybrid vs Informer | E4_CO_A3_mean_full | E4_CO_A1_mean_full | -18.68688 | 0.15135 |
| NO | hybrid vs Informer | E4_NO_A3_ensemble_full | E4_NO_A1_ensemble_full | -6.37920 | 0.05136 |
| NO | hybrid vs Informer | E4_NO_A3_mean_full | E4_NO_A1_mean_full | -8.08345 | 0.09212 |
| NO2 | hybrid vs Informer | E4_NO2_A3_ensemble_full | E4_NO2_A1_ensemble_full | -5.86369 | 0.02494 |
| NO2 | hybrid vs Informer | E4_NO2_A3_mean_full | E4_NO2_A1_mean_full | -10.28192 | 0.05072 |
| PM10 | hybrid vs Informer | E4_PM10_A3_ensemble_full | E4_PM10_A1_ensemble_full | -17.82756 | 0.08530 |
| PM10 | hybrid vs Informer | E4_PM10_A3_mean_full | E4_PM10_A1_mean_full | -16.86993 | 0.10026 |

## 训练、资源与复用

| target_pollutant | task | tasks | train_seconds | informer_epochs |
| --- | --- | --- | --- | --- |
| CO | a3 | 6 | 4.30695 | 0.00000 |
| CO | base | 6 | 903.26283 | 83.00000 |
| CO | fold1 | 6 | 473.50168 | 108.00000 |
| CO | fold2 | 6 | 540.81337 | 90.00000 |
| CO | fold3 | 6 | 718.76886 | 114.00000 |
| NO | a3 | 6 | 5.33956 | 0.00000 |
| NO | base | 6 | 4620.90535 | 163.00000 |
| NO | fold1 | 6 | 659.10194 | 94.00000 |
| NO | fold2 | 6 | 1340.87666 | 127.00000 |
| NO | fold3 | 6 | 754.81569 | 70.00000 |
| NO2 | a3 | 6 | 7.50980 | 0.00000 |
| NO2 | base | 6 | 2107.54795 | 130.00000 |
| NO2 | fold1 | 6 | 5336.60571 | 153.00000 |
| NO2 | fold2 | 6 | 698.04036 | 82.00000 |
| NO2 | fold3 | 6 | 1934.57127 | 180.00000 |
| PM10 | a3 | 6 | 5.14837 | 0.00000 |
| PM10 | base | 6 | 3210.78329 | 152.00000 |
| PM10 | fold1 | 6 | 408.51385 | 65.00000 |
| PM10 | fold2 | 6 | 1011.98476 | 111.00000 |
| PM10 | fold3 | 6 | 1828.71968 | 174.00000 |

独立模型与混合模型共享同版基础预测和权重；独占任务训练耗时分开统计。每轮损失、最佳权重、早停原因、训练与推理耗时、三折拟合及早停边界均按任务索引。树模型无外部逐轮验证损失。五成员的集成以裁剪后的计分预测逐时平均。

## 与既有 PM2.5 的描述性参照

| target_pollutant | model_variant | n | r2 |
| --- | --- | --- | --- |
| CO | A1 | 1742 | 0.62423 |
| CO | A3 | 1742 | 0.68776 |
| NO | A1 | 1740 | 0.58420 |
| NO | A3 | 1740 | 0.63555 |
| NO2 | A1 | 1740 | 0.78092 |
| NO2 | A3 | 1740 | 0.80586 |
| PM10 | A1 | 1692 | 0.73735 |
| PM10 | A3 | 1692 | 0.82265 |
| PM2.5 | A1 | 1723 | 0.83824 |
| PM2.5 | A3 | 1723 | 0.90258 |

不同污染物的方差、缺测位置、标签尺度均有差异；跨目标只作背景描述。当前交付尚未包括伙伴端四个基线，不据此作全模型排名或 Skill Score。

## 自动化验收与留存

独立核验 96 个最佳网络权重及 24 个残差模型的回放，核对原始标签、目标缩放器、OOF 训练特征、融合等式和成员裁剪集成，并完成 736 项指标/样本数复算。冻结的 PM2.5 本端交付与阶段八整体结果摘要再次核验。NO smoke 与正式训练目录隔离。

| index | run | failures | errors | skipped | passed |
| --- | --- | --- | --- | --- | --- |
| test_stage5_informer.py | 3 | 0 | 0 | 0 | True |
| test_stage6_hybrid.py | 5 | 0 | 0 | 0 | True |
| test_stage7_core.py | 7 | 0 | 0 | 0 | True |
| test_e4_core.py | 3 | 0 | 0 | 0 | True |

## 交付与恢复

伙伴端合并时按 target_pollutant、split、timestamp 核对 evaluation_timestamps.csv，再与 e4_core_predictions.parquet 对齐，核对 unit 和真实标签。manifest.csv、chart_catalog.csv 与 field_schema.json 提供路径、列及筛选维度。CO 单位不确定、单一城市年度、单模型种子限制外推。完整单成员指标及改善或恶化方向均已交付。

从项目根运行：

```powershell
$env:PM25_TORCH_SITE='D:\torchvenv\Lib\site-packages'
python -B -u scripts/13_stage8_5_e4.py smoke
python -B -u scripts/13_stage8_5_e4.py run
python -B scripts/13_stage8_5_e4.py status
python -B scripts/13_stage8_5_e4.py validate
```

恢复使用相同 run 命令；任务回执先验摘要，神经网络部分任务由 last.pt 保存优化器与 RNG 状态。进程号和运行入口见 process.json。
