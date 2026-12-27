# 巴黎五污染物单步预测 · 第九阶段深度实验分析

## 1　执行范围与验收

**通过。** 五个目标的 315 组正式配置保持原定义。本次分析使用冻结预测、原始观测和保存的训练过程。数据源除五目标冻结库外，还包括经摘要核验的旧版 PM2.5 分析；SHAP 只复用并验证规定的十个 MICE 树模型。

本阶段关注三个不同的问题：逐点改善能否降低尾部大误差，平均预测能否补偿较弱的单成员，以及这些差异在同一测试时段的连续小时块重采样下是否稳定。

## 2　浓度分布与时序特征

五种污染物训练期 Lag-1 有效配对相关为 0.912–0.973，Lag-168 仅为 0.196–0.365。CO 与 NO 的短时持续性支持使用上一小时浓度为强参照，但 PM2.5 的 Lag-1 更高，测试集仍由树模型领先。相关系数本身不足以选模型。

| target_pollutant | train_lag_1 | train_lag_24 | train_lag_168 | relative_volatility | test_persistence_r2 |
|---|---|---|---|---|---|
| PM2.5 | 0.9729 | 0.5495 | 0.1955 | 0.2319 | 0.8981 |
| PM10 | 0.9624 | 0.5358 | 0.2265 | 0.2728 | 0.8546 |
| NO | 0.9124 | 0.4338 | 0.2216 | 0.4186 | 0.7415 |
| NO2 | 0.932 | 0.5717 | 0.3654 | 0.3686 | 0.8352 |
| CO | 0.9384 | 0.5932 | 0.32 | 0.3511 | 0.8866 |

PM10 验证期有 37.38% 小时缺少真实浓度，测试期为 3.42%；同时均值从 17.97 降至 13.50 µg/m³。验证第一名 LSTM、测试第一名 RF 对应明显不同的时段与样本构成。

Lag 指源小时。原始观测仅配对两端有效小时；完整插补 ACF 使用自协方差，PACF 使用 Levinson–Durbin 递推。短期变化量也要求两端均有观测。CO 和 NO 的 MICE 测试中，各自仅有 6 个有效时刻的前一小时依赖插补，持续性基线的整体表现主要来自观测连续的时段。

## 3　缺失模式与 E1 插补质量

同一组已知真值的人工遮蔽允许直接比较插补误差。PM2.5 随机遮蔽时 MICE 明显降低 RMSE；连续 12 小时遮蔽时降幅仅 2.06%。被遮蔽的连续历史减少了可用近邻信息，这是可能解释。限于少数区块，不能把每个小时视为独立缺失事件，天然缺失机制亦不能由这些结果判定。

| scenario | n | mae | rmse | rmse_reduction_pct |
|---|---|---|---|---|
| block_12h | 36 | 5.5334 | 6.295 | 2.0638 |
| random_10pct | 136 | 2.272 | 2.9793 | 58.154 |
| random_5pct | 68 | 2.2769 | 3.8072 | 45.526 |

PM2.5 的随机遮蔽位置平均还有约八个同期辅助变量可见，连续遮蔽位置则为零。后者距最近可见 PM2.5 的平均间隔也从约一小时升至 6.5 小时。这支持信息可用性与收益差异有关的解释。

| scenario | other_observed | history_count_6h | hours_since_observed |
|---|---|---|---|
| block_12h | 0 | 1.75 | 6.5 |
| random_10pct | 7.8603 | 5.3235 | 1.0735 |
| random_5pct | 8.25 | 5.6471 | 1.0882 |

## 4　MICE 成员与集成

测试 45 组 RMSE 配对中，成员平均性能改善 23 组，预测平均在 45 组带来额外收益，最终改善 33 组。NO 的 LSTM 成员平均损失 0.3263，集成挽回 0.0148，整体 RMSE 仍上升 5.53%。

| target_pollutant | model_name | M0 | M1 | M2 | G_member | G_ensemble |
|---|---|---|---|---|---|---|
| PM2.5 | Informer | 2.7614 | 2.5928 | 2.4011 | 0.1686 | 0.1917 |
| PM10 | Informer | 4.0774 | 3.8138 | 3.668 | 0.2636 | 0.1457 |
| NO | Informer | 7.3964 | 6.4493 | 6.1895 | 0.9471 | 0.2599 |
| NO | LSTM | 5.6347 | 5.9611 | 5.9463 | -0.3263 | 0.0148 |
| NO2 | Informer | 6.1685 | 5.8757 | 5.6623 | 0.2928 | 0.2134 |
| CO | Informer | 0.0672 | 0.0641 | 0.0616 | 0.0031 | 0.0025 |
| CO | Informer-LightGBM | 0.0546 | 0.0571 | 0.0562 | -0.0025 | 0.001 |

M0 为 Mean 计分，M1 为五个冻结成员各自计分的算术平均，M2 为逐时平均预测的计分。两项收益相加等于整体收益。五成员 MSE 均值和集成 MSE 的差等于逐时成员总体方差的均值；RMSE 拆分没有套用 MSE 恒等式。

## 5　模型训练与收敛

PM2.5 的 6 个 LSTM 运行均达到 30 轮上限。Informer 最佳轮数、停止轮数与末五轮验证斜率随版本和折变化。上限本身不能认定欠拟合。下表只在同一模型和阶段内汇总。模型复杂度及真实耗时单列；共享的 Informer 与 RF/GBM 成本不能跨模型重复累加。

| model_name | scope | runs | median_best | median_stop | at_cap | last_val_slope |
|---|---|---|---|---|---|---|
| Informer | OOF | 18 | 10 | 15 | 2 | 0 |
| Informer | final | 6 | 27 | 30 | 4 | -0 |
| LSTM | final | 6 | 30 | 30 | 6 | -0 |

## 6　完整残差学习

NO 的 MICE 残差修正在 1,740 个测试时刻中改善 86.26%，整体 RMSE 从 6.1895 降至 5.7946，降幅 6.38%。正向平方误差贡献为 10,151.25，负向贡献为 −1,917.97，其中高浓度组贡献 −1,341.36 的恶化量。12 月 16 日 10 时一个峰值时刻就抵消 666.03。多数小误差改善和少数大误差恶化可以同时出现。

| target_pollutant | n | improved | positive_se | negative_se | rmse_gain_pct |
|---|---|---|---|---|---|
| PM2.5 | 1723 | 0.6628 | 5296.2161 | -1345.115 | 22.3954 |
| PM10 | 1692 | 0.6472 | 9761.0749 | -2367.762 | 17.8276 |
| NO | 1740 | 0.8626 | 10151.2524 | -1917.9704 | 6.3792 |
| NO2 | 1740 | 0.5632 | 15041.1029 | -8690.502 | 5.8637 |
| CO | 1742 | 0.7268 | 1.2727 | -0.1553 | 8.8435 |

| group | n | improved | positive_se | negative_se | base_rmse | hybrid_rmse |
|---|---|---|---|---|---|---|
| elevated | 338 | 0.642 | 1691.5303 | -507.8833 | 3.9799 | 3.5125 |
| high | 117 | 0.6667 | 2928.8672 | -1341.3642 | 21.5996 | 21.2832 |
| low | 706 | 0.9901 | 2836.2237 | -11.054 | 2.1016 | 0.6441 |
| ordinary | 579 | 0.8756 | 2694.6312 | -57.6688 | 2.4938 | 1.2903 |

OOF 基础预测用于构造训练残差；测试时采用 Raw 基础值加预测修正，再按冻结协议计分。对集成先按成员裁剪再平均。残差树训练内输出不计作其自身折外性能。各折的残差分位数、与基础值及历史特征的相关、Wasserstein 距离与 KS 描述量见 residual_analysis。

NO 的 OOF 基础残差均值接近零，到测试期转负，PM2.5 的基础残差均值也由正转负。各目标实际残差与修正量均正相关，但 NO2 的残差 R² 略低于零。修正后优于不修正，与优于一个已知测试残差均值的基准是不同的问题。

| target_pollutant | oof_mean | evaluation_mean | wasserstein | ks_statistic |
|---|---|---|---|---|
| PM2.5 | 0.1507 | -0.265 | 0.6951 | 0.1081 |
| NO | 0.0366 | -0.7762 | 1.8753 | 0.3737 |

| target_pollutant | mae | rmse | r2 | pearson |
|---|---|---|---|---|
| PM2.5 | 1.1878 | 1.8634 | 0.3903 | 0.6324 |
| PM10 | 2.0778 | 3.0141 | 0.3225 | 0.5848 |
| NO | 1.5671 | 5.7946 | 0.1095 | 0.3904 |
| NO2 | 3.7572 | 5.3303 | -0.0054 | 0.4713 |
| CO | 0.0271 | 0.0562 | 0.058 | 0.5169 |

## 7　PM2.5 消融

PM2.5 的 MICE 测试 RMSE 为 A1 2.4011、A2 2.8214、A3 1.8634 µg/m³。仅凭基础预测学习修正量恶化了测试表现，加入完整历史特征后的 A3 获得改善。这个对照仅覆盖 PM2.5。

| model_variant | split | n | mae | rmse | r2 | mean_delta_ae |
|---|---|---|---|---|---|---|
| A1 | test | 1723 | 1.6416 | 2.4011 | 0.8382 | 0 |
| A2 | test | 1723 | 1.9569 | 2.8214 | 0.7767 | -0.3153 |
| A3 | test | 1723 | 1.1878 | 1.8634 | 0.9026 | 0.4537 |
| A1 | validation | 1355 | 1.7403 | 2.754 | 0.8011 | 0 |
| A2 | validation | 1355 | 2.0264 | 3.0262 | 0.7599 | -0.2862 |
| A3 | validation | 1355 | 1.3905 | 2.3773 | 0.8518 | 0.3498 |

在五个 MICE 单成员之间，A2 测试 RMSE 的样本标准差为 0.269，A3 为 0.039。同一模型种子下，更完整的特征同时伴随较低成员误差和较小成员差异。

| model_variant | min | max | std |
|---|---|---|---|
| A1 | 2.4368 | 2.7545 | 0.1446 |
| A2 | 2.6655 | 3.3877 | 0.2685 |
| A3 | 1.8769 | 1.9643 | 0.0389 |

## 8　Stacking 的测试损失

NO 与 CO 的 MICE 测试中，RF 和 GBM 误差相关分别为 0.911、0.917。等权平均的 RMSE 分别为 4.8767、0.03573，Stacking 为 8.1392、0.07844。CO 的三项比较区间均支持组合损失；NO 的三个区间跨零。事后简单平均仅用于诊断。

| target_pollutant | model_name | mae | rmse | r2 |
|---|---|---|---|---|
| NO | Random Forest | 1.5048 | 4.98 | 0.7308 |
| NO | Gradient Boosting | 1.665 | 4.9972 | 0.729 |
| NO | simple_average | 1.5513 | 4.8767 | 0.7419 |
| NO | Stacking | 1.811 | 8.1392 | 0.281 |
| CO | Random Forest | 0.0179 | 0.0352 | 0.8772 |
| CO | Gradient Boosting | 0.0193 | 0.0378 | 0.8587 |
| CO | simple_average | 0.018 | 0.0357 | 0.8735 |
| CO | Stacking | 0.0315 | 0.0784 | 0.3907 |

| target_pollutant | field | oof_mean | evaluation_mean | wasserstein |
|---|---|---|---|---|
| NO | RF | 1.863 | 4.2416 | 2.3786 |
| NO | GBM | 1.8912 | 4.2712 | 2.38 |
| NO | y_true | 1.715 | 3.8501 | 2.1351 |
| CO | RF | 0.1592 | 0.2244 | 0.0652 |
| CO | GBM | 0.1587 | 0.2221 | 0.0634 |
| CO | y_true | 0.1563 | 0.2292 | 0.0728 |

两种目标的 RF 测试输入均值均高于 OOF 均值。基学习器误差相近、输入分布偏移与测试损失同时出现；这些观测不能单独识别元模型过拟合。

按训练 Gain 计，两个元模型赋予 RF 与 GBM 的相对重要性见下表。Gain 是分裂带来的目标改善，不能作为线性组合权重。P95 测试时刻上，NO 的 Stacking 平均预测为 10.53、实测为 28.05 µg/m³；CO 分别为 0.2693 和 0.4663 源单位。高值输出明显受压缩。

| target_pollutant | feature_name | normalized |
|---|---|---|
| CO | GBM | 0.1561 |
| CO | RF | 0.8439 |
| NO | GBM | 0.1968 |
| NO | RF | 0.8032 |

## 9　原生重要性与树模型贡献

按模型、折、成员和同种重要性口径归一化。下表列出每种目标第一套 MICE 直接树和残差树最重要的 Gain 特征组。PM2.5 五成员直接 LightGBM 平均绝对贡献最大的是上一小时浓度；残差树则是预测变化量。后者解释残差修正量。成员平均绝对贡献不等于集成模型的精确贡献。

| target_pollutant | model_key | feature_group | group_share |
|---|---|---|---|
| PM2.5 | LightGBM/final//0.0 | 目标历史 | 0.9439 |
| NO2 | LightGBM/final//0.0 | 目标历史 | 0.8921 |
| PM10 | LightGBM/final//0.0 | 目标历史 | 0.8827 |
| CO | LightGBM/final//0.0 | 目标历史 | 0.7609 |
| NO | LightGBM/final//0.0 | 目标历史 | 0.7193 |
| NO | Informer-LightGBM/final | 预测变化 | 0.625 |
| CO | Informer-LightGBM/final | 预测变化 | 0.5735 |
| PM2.5 | Informer-LightGBM/final//0.0 | 预测变化 | 0.5599 |
| NO2 | Informer-LightGBM/final | 滚动统计 | 0.4959 |
| PM10 | Informer-LightGBM/final | 滚动统计 | 0.4599 |

| model_name | feature_name | mean_abs_shap |
|---|---|---|
| LightGBM | PM2_5_lag1 | 4.6669 |
| Informer-LightGBM | predicted_change | 1.063 |
| LightGBM | PM2_5_change1 | 0.2249 |
| Informer-LightGBM | PM2_5_change1 | 0.2121 |
| LightGBM | CO_change1 | 0.1082 |
| Informer-LightGBM | visibility_mean3 | 0.085 |

## 10　高浓度、快速变化与事件峰值

训练期 P95 定义了 PM2.5 的 11 个测试事件、NO 的 36 个测试事件。MICE 混合模型的事件峰幅平均偏差分别为 −0.47 和 −10.60 µg/m³。NO 测试高浓度识别中，混合模型 Precision 为 0.854、Recall 为 0.598，高浓度时刻仍有漏报。

| target_pollutant | model_name | events | mean_peak_bias | mean_peak_time_shift_h |
|---|---|---|---|---|
| NO | Informer-LightGBM | 36 | -10.6024 | 0.4167 |
| NO | LightGBM | 36 | -3.2173 | 0.25 |
| NO | Persistence | 36 | -3.1722 | 0.4722 |
| PM2.5 | Informer-LightGBM | 11 | -0.4704 | 0.7273 |
| PM2.5 | LightGBM | 11 | -1.5223 | 0.3636 |
| PM2.5 | Persistence | 11 | -1.0727 | 0.7273 |

P80、P90、P95、P99 均源自训练期有效观测；阈值集合相互嵌套。事件按真实连续小时分段，缺失和划分边界做标记。窗口内峰时差只描述峰值对齐。case 目录对称保存改善与恶化、前三个事件和按时间选取的普通事件。

NO 混合模型在快速上升时的 RMSE 为 18.62，平稳时为 0.70 µg/m³；上升方向判断正确率约 57.7%。方向正确仍可能低估上升幅度。

| target_pollutant | change_group | n | rmse | direction_accuracy | under | over |
|---|---|---|---|---|---|---|
| PM2.5 | rapid_down | 85 | 4.3955 | 0.7882 | 0 | 1 |
| PM2.5 | rapid_up | 93 | 5.1874 | 0.5376 | 1 | 0 |
| PM2.5 | stable | 867 | 0.5448 | 0.5386 | 0.5686 | 0.4314 |
| NO | rapid_down | 118 | 11.9032 | 0.8814 | 0.2627 | 0.7373 |
| NO | rapid_up | 111 | 18.6176 | 0.5766 | 0.955 | 0.045 |
| NO | stable | 799 | 0.6987 | 0.4243 | 0.2666 | 0.7334 |

## 11　配对移动块 Bootstrap

主块长 24 小时时，MICE 的 45 组 RMSE 差异区间有 25 组完全低于零、6 组完全高于零、14 组跨零。完整残差修正的 10 组区间均完全低于零，在 12、48、72 小时块长下方向保持。结果限于当前冻结预测与固定测试时段。

| comparison_group | above_zero | below_zero | includes_zero |
|---|---|---|---|
| A | 6 | 25 | 14 |
| B | 0 | 10 | 0 |
| C | 1 | 1 | 0 |
| D | 7 | 6 | 7 |
| E | 3 | 0 | 3 |

| comparison_group | target_pollutant | candidate | reference | observed | ci_low | ci_high |
|---|---|---|---|---|---|---|
| C | PM2.5 | A2 | Informer | 0.4203 | 0.3304 | 0.5137 |
| C | PM2.5 | Informer-LightGBM | A2 | -0.9581 | -1.234 | -0.718 |
| E | NO | Stacking | Random Forest | 3.1592 | -0.3013 | 5.5183 |
| E | NO | Stacking | Gradient Boosting | 3.142 | -0.3951 | 5.4914 |
| E | NO | Stacking | simple_average | 3.2625 | -0.2837 | 5.6686 |
| E | CO | Stacking | Random Forest | 0.0432 | 0.0186 | 0.0668 |
| E | CO | Stacking | Gradient Boosting | 0.0407 | 0.0171 | 0.0631 |
| E | CO | Stacking | simple_average | 0.0427 | 0.0184 | 0.0659 |

83 组各做 5,000 次配对抽样，先在完整 1,752 小时测试网格取连续块，截至原网格长度，再依原观测状态计分。候选减参照的负 RMSE 差表示候选占优。区间为逐比较百分位区间，未校正多重性。

## 12　跨污染物适用性

| target_pollutant | ensemble | mean |
|---|---|---|
| CO | Persistence | Persistence |
| NO | LightGBM | Persistence |
| NO2 | Random Forest | Random Forest |
| PM10 | Random Forest | Random Forest |
| PM2.5 | LightGBM | Random Forest |

CO 由持续性基线领先；NO 的首位随插补方案变化。PM10 和 NO2 的两个测试首位均为 RF；完整残差修正虽在各条件下改善 Informer，仍无测试总排名第一。五污染物共同测试时刻为 1,686 个，共同验证时刻为 877 个；10 组测试首位只有 PM2.5 Mean 从 RF 切换至 LightGBM。分目标 Skill 与高浓度排名见 cross_pollutant_analysis。

## 13　研究发现的证据等级

直接事实包括冻结计分、样本数和误差变化；描述性关联包括历史相关、分布偏移和训练曲线差异；统计证据限于指定的块重采样；互补性不足等机制解释仍是假设。结构化发现可按 evidence_file、evidence_filter 回查。

## 14　研究限制

巴黎单城市、2023 单年度及单次时间划分

模型种子固定，MICE 成员离散度仅覆盖五套插补输入

天然缺失没有真值，人工连续缺失事件有限

CO 单位待发布方确认

训练日志按既有记录；残差树仅有训练 L1，跨端计时不能直接排名

Bootstrap 不包含重训练与跨年不确定性；逐比较区间未作多重性校正

E4 与机制分析均为事后探索，特征贡献和分布偏移均不足以识别因果

旧版 PM2.5 分析入口源码未在当前工程保留；复用数据文件按旧交付摘要核验

## 15　可视化数据资产

分析数据目录为 outputs/stage9_analysis/five_pollutants。manifest.csv 提供文件身份与行数，chart_catalog.csv 给出坐标和可用筛选字段，field_schema.json 记录列、误差方向及尺度。旧 PM2.5 分析与冻结五目标预测继续沿原路径访问。

## 16　实际运行与复核

统一入口为 scripts/15_stage9_analysis.py。prepare 校核输入；run --module 可分模块执行；all --resume 核验模块输入、代码及输出摘要后续跑；status 查看回执；validate 单独进行只读分析验收。模块统计及真实开始、结束时间见 execution_status.csv。

最终验收通过 493 项检查，0 失败。冻结输入 4346 项前后摘要一致。11 个模块最终成功运行的累计计算耗时 95.0 秒，验收耗时 16.4 秒。最终模块回执不含开发、首次失败及调试时间。

实际复现命令

```powershell
python -B scripts/15_stage9_analysis.py prepare
python -B scripts/15_stage9_analysis.py all --resume
python -B scripts/15_stage9_analysis.py status
python -B scripts/15_stage9_analysis.py validate
```
