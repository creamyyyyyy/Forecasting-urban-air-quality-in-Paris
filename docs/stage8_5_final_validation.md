# 第 8.5 阶段五污染物整体验收

## 验收结论

**有条件通过。可以基于冻结结果进入第九阶段。** 五种目标共 315 个独立配置、630 行验证与测试指标、941,850 条预测。正式评价逐时使用当前目标的原始有效观测。

## 来源和冻结保护

递归扫描伙伴交付、本端 E4、历史冻结库和公共引用共 4810 个文件。partner_delivery 下四个目标各自提供 checkpoints、features、predictions、results、logs、visualization_data 和 configs。audit 与 reproduce 提供公共记录，total 为汇总，历史 PM2.5 交付位于 pm2-5-mean-mice-e1-mean-15/outputs。CO 的 supplemental_smoke 和各 smoke 已隔离。正式实验只从明确的目录读取。源清单共 5617 次 SHA-256 比较，四条差异均系同一份 README.md，与阶段八记录一致。验收末再次对扫描源文件逐项比对。

## 数据、模型与评价口径

Zenodo 17167030 v1，使用清洗小时表和原观测掩码。先剔除不足 24 小时的历史窗口。训练止于 2023-08-22 13:00，验证从下一小时至 10-19 23:00，测试从 10-20 00:00 至 12-31 23:00。按源小时标签预测前方 1 小时。模型种子 42，五套插补种子 42–46，各成员分别裁剪后取算术平均。已逐时回取同版插补表的前 1 小时和前 168 小时浓度核验两种持续性模型。

| target_pollutant | train | validation | test |
|---|---|---|---|
| CO | 5277 | 1360 | 1742 |
| NO | 5473 | 1360 | 1740 |
| NO2 | 5473 | 1360 | 1740 |
| PM10 | 4487 | 878 | 1692 |
| PM2.5 | 5467 | 1355 | 1723 |

## E4 九模型正式结果

下表每行对应一个独立计分配置。完整精度保存在 e4_summary.csv；Mean 与 ensemble 为主比较。

### PM10

| imputation_id | model_name | test_mae | validation_mae | test_rmse | validation_rmse | test_r2 | validation_r2 |
|---|---|---|---|---|---|---|---|
| ensemble | Gradient Boosting | 1.87219 | 2.72699 | 2.63949 | 4.18208 | 0.864 | 0.83409 |
| ensemble | Informer | 2.62284 | 3.25028 | 3.66802 | 4.75064 | 0.73735 | 0.78591 |
| ensemble | Informer-LightGBM | 2.07777 | 2.71959 | 3.0141 | 4.13144 | 0.82265 | 0.83808 |
| ensemble | LSTM | 2.02598 | 2.69734 | 2.81138 | 3.95705 | 0.8457 | 0.85146 |
| ensemble | LightGBM | 1.82248 | 2.68725 | 2.59751 | 4.10022 | 0.86829 | 0.84052 |
| ensemble | Persistence | 1.9062 | 2.77012 | 2.72943 | 4.1745 | 0.85457 | 0.83469 |
| ensemble | Random Forest | 1.82261 | 2.71759 | 2.58575 | 4.16778 | 0.86948 | 0.83522 |
| ensemble | Seasonal Persistence | 7.1866 | 11.61698 | 9.71829 | 15.18641 | -0.84372 | -1.18775 |
| ensemble | Stacking | 1.84138 | 2.82823 | 2.61221 | 4.54355 | 0.86679 | 0.80417 |
| mean | Gradient Boosting | 1.93091 | 2.79618 | 2.70326 | 4.1124 | 0.85734 | 0.83957 |
| mean | Informer | 2.95788 | 3.67232 | 4.07736 | 5.24054 | 0.67546 | 0.73948 |
| mean | Informer-LightGBM | 2.30317 | 2.93959 | 3.38952 | 4.4638 | 0.77572 | 0.81098 |
| mean | LSTM | 2.13803 | 2.75898 | 2.98493 | 4.0329 | 0.82607 | 0.84572 |
| mean | LightGBM | 1.86753 | 2.71305 | 2.70317 | 4.10894 | 0.85735 | 0.83984 |
| mean | Persistence | 1.93395 | 2.90199 | 2.81017 | 4.60345 | 0.84584 | 0.79897 |
| mean | Random Forest | 1.83131 | 2.69128 | 2.6272 | 4.08386 | 0.86526 | 0.84179 |
| mean | Seasonal Persistence | 7.1346 | 10.83074 | 9.64142 | 14.53745 | -0.81466 | -1.00477 |
| mean | Stacking | 1.97 | 2.94366 | 2.829 | 4.69318 | 0.84376 | 0.79106 |

### NO

| imputation_id | model_name | test_mae | validation_mae | test_rmse | validation_rmse | test_r2 | validation_r2 |
|---|---|---|---|---|---|---|---|
| ensemble | Gradient Boosting | 1.66499 | 4.12889 | 4.99725 | 12.97094 | 0.72895 | 0.65397 |
| ensemble | Informer | 2.6698 | 5.34833 | 6.18946 | 14.7459 | 0.5842 | 0.55279 |
| ensemble | Informer-LightGBM | 1.5671 | 4.12417 | 5.79462 | 14.32475 | 0.63555 | 0.57797 |
| ensemble | LSTM | 2.81036 | 5.36202 | 5.94627 | 15.17165 | 0.61623 | 0.5266 |
| ensemble | LightGBM | 1.52108 | 4.01889 | 4.75985 | 12.74549 | 0.75409 | 0.6659 |
| ensemble | Persistence | 1.40465 | 3.63469 | 4.88012 | 12.46454 | 0.74151 | 0.68047 |
| ensemble | Random Forest | 1.50481 | 3.72799 | 4.98 | 13.02305 | 0.73082 | 0.65119 |
| ensemble | Seasonal Persistence | 4.68257 | 12.15705 | 13.74219 | 31.86093 | -1.04973 | -1.08777 |
| ensemble | Stacking | 1.81105 | 5.33354 | 8.13921 | 20.50514 | 0.28097 | 0.13525 |
| mean | Gradient Boosting | 1.93622 | 4.23101 | 5.96161 | 13.10164 | 0.61425 | 0.64697 |
| mean | Informer | 2.68307 | 5.08859 | 7.39638 | 14.76164 | 0.40622 | 0.55184 |
| mean | Informer-LightGBM | 1.72203 | 4.068 | 6.7985 | 14.08867 | 0.49834 | 0.59177 |
| mean | LSTM | 1.99452 | 4.95606 | 5.63473 | 15.33501 | 0.65539 | 0.51635 |
| mean | LightGBM | 1.6726 | 4.22071 | 5.0529 | 13.21732 | 0.72288 | 0.6407 |
| mean | Persistence | 1.40111 | 3.57737 | 4.87647 | 12.43306 | 0.7419 | 0.68208 |
| mean | Random Forest | 1.51749 | 3.80915 | 4.94731 | 13.04032 | 0.73434 | 0.65026 |
| mean | Seasonal Persistence | 4.66855 | 12.11322 | 13.73739 | 31.85375 | -1.0483 | -1.08683 |
| mean | Stacking | 1.85369 | 5.28245 | 8.09588 | 20.39983 | 0.2886 | 0.14411 |

### NO2

| imputation_id | model_name | test_mae | validation_mae | test_rmse | validation_rmse | test_r2 | validation_r2 |
|---|---|---|---|---|---|---|---|
| ensemble | Gradient Boosting | 3.122 | 6.25488 | 4.51164 | 10.6383 | 0.86091 | 0.76738 |
| ensemble | Informer | 4.0662 | 6.31655 | 5.66232 | 9.71655 | 0.78092 | 0.80594 |
| ensemble | Informer-LightGBM | 3.75717 | 5.62366 | 5.33029 | 9.10602 | 0.80586 | 0.82956 |
| ensemble | LSTM | 3.8311 | 5.79181 | 5.34781 | 9.04984 | 0.80458 | 0.83166 |
| ensemble | LightGBM | 3.02285 | 5.92703 | 4.41324 | 10.1084 | 0.86691 | 0.78998 |
| ensemble | Persistence | 3.41839 | 5.65675 | 4.91122 | 8.9111 | 0.83518 | 0.83678 |
| ensemble | Random Forest | 2.99295 | 5.68714 | 4.37032 | 9.59182 | 0.86949 | 0.81089 |
| ensemble | Seasonal Persistence | 11.04174 | 23.72633 | 15.11126 | 32.48511 | -0.56036 | -1.16906 |
| ensemble | Stacking | 3.14159 | 6.90339 | 4.65999 | 12.42162 | 0.85161 | 0.68285 |
| mean | Gradient Boosting | 3.22587 | 6.21754 | 4.63405 | 10.48738 | 0.85326 | 0.77393 |
| mean | Informer | 4.54091 | 6.38432 | 6.16849 | 9.71144 | 0.74 | 0.80615 |
| mean | Informer-LightGBM | 3.91625 | 5.52536 | 5.53425 | 8.80419 | 0.79071 | 0.84068 |
| mean | LSTM | 3.85942 | 5.74066 | 5.39585 | 8.96947 | 0.80105 | 0.83464 |
| mean | LightGBM | 3.07651 | 6.06992 | 4.5054 | 10.22023 | 0.8613 | 0.7853 |
| mean | Persistence | 3.44149 | 5.66698 | 4.99768 | 8.82665 | 0.82933 | 0.83986 |
| mean | Random Forest | 3.00464 | 5.71622 | 4.3967 | 9.55758 | 0.86791 | 0.81224 |
| mean | Seasonal Persistence | 11.01686 | 23.62617 | 15.07492 | 32.4221 | -0.55286 | -1.16065 |
| mean | Stacking | 3.3571 | 6.9384 | 4.93202 | 12.3053 | 0.83378 | 0.68877 |

### CO

| imputation_id | model_name | test_mae | validation_mae | test_rmse | validation_rmse | test_r2 | validation_r2 |
|---|---|---|---|---|---|---|---|
| ensemble | Gradient Boosting | 0.01927 | 0.02705 | 0.03777 | 0.05581 | 0.85871 | 0.81649 |
| ensemble | Informer | 0.03463 | 0.04271 | 0.0616 | 0.07484 | 0.62423 | 0.67003 |
| ensemble | Informer-LightGBM | 0.02713 | 0.03181 | 0.05615 | 0.06617 | 0.68776 | 0.74208 |
| ensemble | LSTM | 0.0321 | 0.04052 | 0.05513 | 0.06834 | 0.69902 | 0.72484 |
| ensemble | LightGBM | 0.0188 | 0.02634 | 0.03766 | 0.05271 | 0.85954 | 0.83635 |
| ensemble | Persistence | 0.01896 | 0.02584 | 0.03384 | 0.04891 | 0.88661 | 0.85909 |
| ensemble | Random Forest | 0.01787 | 0.02553 | 0.03521 | 0.05018 | 0.87721 | 0.85167 |
| ensemble | Seasonal Persistence | 0.08257 | 0.1154 | 0.14032 | 0.18464 | -0.94968 | -1.00843 |
| ensemble | Stacking | 0.03152 | 0.04475 | 0.07844 | 0.10794 | 0.39067 | 0.31356 |
| mean | Gradient Boosting | 0.02 | 0.02774 | 0.03823 | 0.05596 | 0.85525 | 0.81548 |
| mean | Informer | 0.03922 | 0.04884 | 0.06716 | 0.0818 | 0.55329 | 0.60585 |
| mean | Informer-LightGBM | 0.0244 | 0.03242 | 0.05461 | 0.06707 | 0.70464 | 0.73502 |
| mean | LSTM | 0.0315 | 0.03985 | 0.05391 | 0.06715 | 0.71218 | 0.73433 |
| mean | LightGBM | 0.01945 | 0.02738 | 0.03837 | 0.05488 | 0.85417 | 0.82258 |
| mean | Persistence | 0.01902 | 0.02609 | 0.03405 | 0.04906 | 0.88516 | 0.85823 |
| mean | Random Forest | 0.01778 | 0.02514 | 0.03463 | 0.04904 | 0.88123 | 0.85833 |
| mean | Seasonal Persistence | 0.0823 | 0.11464 | 0.14015 | 0.18436 | -0.94497 | -1.00238 |
| mean | Stacking | 0.03126 | 0.04418 | 0.07587 | 0.10471 | 0.43001 | 0.35413 |

## 五种污染物最优模型及跨目标排名

按各污染物、插补方案和划分使用完整精度排序。MAE 与 RMSE 升序，R² 降序；相等值共用最小名次，下一名跳号。RMSE-based Skill Score 为 1 − RMSE模型 / RMSE持续性。跨目标各占相同权重。

| target_pollutant | model_name | imputation_id | split | rmse | rmse_skill |
|---|---|---|---|---|---|
| PM2.5 | LightGBM | ensemble | test | 1.73722 | 0.08832 |
| PM2.5 | LightGBM | ensemble | validation | 2.30187 | 0.04447 |
| PM2.5 | LightGBM | mean | validation | 2.35026 | 0.05153 |
| PM2.5 | Random Forest | mean | test | 1.81159 | 0.06221 |
| PM10 | LSTM | ensemble | validation | 3.95705 | 0.05209 |
| PM10 | LSTM | mean | validation | 4.0329 | 0.12394 |
| PM10 | Random Forest | ensemble | test | 2.58575 | 0.05264 |
| PM10 | Random Forest | mean | test | 2.6272 | 0.06511 |
| NO | LightGBM | ensemble | test | 4.75985 | 0.02465 |
| NO | Persistence | ensemble | validation | 12.46454 | 0 |
| NO | Persistence | mean | test | 4.87647 | 0 |
| NO | Persistence | mean | validation | 12.43306 | 0 |
| NO2 | Informer-LightGBM | mean | validation | 8.80419 | 0.00255 |
| NO2 | Persistence | ensemble | validation | 8.9111 | 0 |
| NO2 | Random Forest | ensemble | test | 4.37032 | 0.11013 |
| NO2 | Random Forest | mean | test | 4.3967 | 0.12025 |
| CO | Persistence | ensemble | test | 0.03384 | 0 |
| CO | Persistence | ensemble | validation | 0.04891 | 0 |
| CO | Persistence | mean | test | 0.03405 | 0 |
| CO | Random Forest | mean | validation | 0.04904 | 0.00037 |

| model_name | imputation_id | split | rmse_rank | wins |
|---|---|---|---|---|
| Gradient Boosting | ensemble | test | 3.4 | 0 |
| Gradient Boosting | ensemble | validation | 4.6 | 0 |
| Gradient Boosting | mean | test | 4.2 | 0 |
| Gradient Boosting | mean | validation | 4.4 | 0 |
| Informer | ensemble | test | 7.6 | 0 |
| Informer | ensemble | validation | 6.8 | 0 |
| Informer | mean | test | 7.6 | 0 |
| Informer | mean | validation | 6.8 | 0 |
| Informer-LightGBM | ensemble | test | 5.6 | 0 |
| Informer-LightGBM | ensemble | validation | 4.4 | 0 |
| Informer-LightGBM | mean | test | 6.2 | 0 |
| Informer-LightGBM | mean | validation | 3.8 | 1 |
| LSTM | ensemble | test | 5.8 | 0 |
| LSTM | ensemble | validation | 4.2 | 1 |
| LSTM | mean | test | 4.8 | 0 |
| LSTM | mean | validation | 4.4 | 1 |
| LightGBM | ensemble | test | 1.8 | 2 |
| LightGBM | ensemble | validation | 2.8 | 1 |
| LightGBM | mean | test | 2.6 | 0 |
| LightGBM | mean | validation | 3.4 | 1 |
| Persistence | ensemble | test | 4 | 1 |
| Persistence | ensemble | validation | 3 | 3 |
| Persistence | mean | test | 3 | 2 |
| Persistence | mean | validation | 3.4 | 1 |
| Random Forest | ensemble | test | 2 | 2 |
| Random Forest | ensemble | validation | 3.6 | 0 |
| Random Forest | mean | test | 1.4 | 3 |
| Random Forest | mean | validation | 2.2 | 1 |
| Seasonal Persistence | ensemble | test | 9 | 0 |
| Seasonal Persistence | ensemble | validation | 9 | 0 |
| Seasonal Persistence | mean | test | 9 | 0 |
| Seasonal Persistence | mean | validation | 9 | 0 |
| Stacking | ensemble | test | 5.8 | 0 |
| Stacking | ensemble | validation | 6.6 | 0 |
| Stacking | mean | test | 6.2 | 0 |
| Stacking | mean | validation | 7.6 | 0 |

## MICE 方案收益

正值表示 RMSE 下降。相对收益包含改变插补数据和五成员预测集成两项影响。分母为零时收益率为空。

| target_pollutant | model_name | test | validation |
|---|---|---|---|
| CO | Gradient Boosting | 1.20268 | 0.27397 |
| CO | Informer | 8.28399 | 8.50381 |
| CO | Informer-LightGBM | -2.81876 | 1.34126 |
| CO | LSTM | -2.26111 | -1.77073 |
| CO | LightGBM | 1.85891 | 3.95731 |
| CO | Persistence | 0.63146 | 0.30559 |
| CO | Random Forest | -1.67795 | -2.32347 |
| CO | Seasonal Persistence | -0.12076 | -0.15103 |
| CO | Stacking | -3.39338 | -3.09289 |
| NO | Gradient Boosting | 16.17615 | 0.99756 |
| NO | Informer | 16.31778 | 0.10662 |
| NO | Informer-LightGBM | 14.76621 | -1.67569 |
| NO | LSTM | -5.52891 | 1.06531 |
| NO | LightGBM | 5.7998 | 3.56977 |
| NO | Persistence | -0.07481 | -0.25321 |
| NO | Random Forest | -0.66082 | 0.13246 |
| NO | Seasonal Persistence | -0.03493 | -0.02253 |
| NO | Stacking | -0.53515 | -0.5162 |
| NO2 | Gradient Boosting | 2.64146 | -1.43905 |
| NO2 | Informer | 8.20587 | -0.05262 |
| NO2 | Informer-LightGBM | 3.6854 | -3.42827 |
| NO2 | LSTM | 0.89036 | -0.89597 |
| NO2 | LightGBM | 2.04542 | 1.09416 |
| NO2 | Persistence | 1.73009 | -0.95678 |
| NO2 | Random Forest | 0.59994 | -0.35824 |
| NO2 | Seasonal Persistence | -0.24112 | -0.19435 |
| NO2 | Stacking | 5.5156 | -0.94531 |
| PM10 | Gradient Boosting | 2.35886 | -1.69442 |
| PM10 | Informer | 10.03937 | 9.34838 |
| PM10 | Informer-LightGBM | 11.07569 | 7.44578 |
| PM10 | LSTM | 5.81418 | 1.88066 |
| PM10 | LightGBM | 3.90879 | 0.21226 |
| PM10 | Persistence | 2.87321 | 9.31792 |
| PM10 | Random Forest | 1.57778 | -2.05497 |
| PM10 | Seasonal Persistence | -0.79734 | -4.46407 |
| PM10 | Stacking | 7.66288 | 3.18814 |
| PM2.5 | Gradient Boosting | 13.60693 | 3.37642 |
| PM2.5 | Informer | 13.04868 | 11.20707 |
| PM2.5 | Informer-LightGBM | 6.77825 | 0.94586 |
| PM2.5 | LSTM | 2.90995 | 3.17838 |
| PM2.5 | LightGBM | 4.31026 | 2.05904 |
| PM2.5 | Persistence | 1.35961 | 2.78305 |
| PM2.5 | Random Forest | 1.19503 | 1.33073 |
| PM2.5 | Seasonal Persistence | 0.06083 | -0.74543 |
| PM2.5 | Stacking | 6.27173 | 9.21792 |

## Informer 残差修正

下表为相对独立 Informer 的 RMSE 降幅及逐点绝对误差变化。五种目标的 20 项整体 RMSE 比较均改善，单个时刻仍有恶化。

| target_pollutant | imputation_id | split | rmse_reduction_pct | improved_n | worsened_n | unchanged_n |
|---|---|---|---|---|---|---|
| PM2.5 | ensemble | test | 22.3954 | 1142 | 581 | 0 |
| PM2.5 | ensemble | validation | 13.67673 | 874 | 481 | 0 |
| PM2.5 | mean | test | 27.61537 | 1227 | 496 | 0 |
| PM2.5 | mean | validation | 22.61912 | 938 | 417 | 0 |
| PM10 | ensemble | test | 17.82756 | 1095 | 597 | 0 |
| PM10 | ensemble | validation | 13.03401 | 556 | 322 | 0 |
| PM10 | mean | test | 16.86993 | 1122 | 570 | 0 |
| PM10 | mean | validation | 14.82174 | 559 | 319 | 0 |
| NO | ensemble | test | 6.3792 | 1501 | 239 | 0 |
| NO | ensemble | validation | 2.85607 | 1139 | 221 | 0 |
| NO | mean | test | 8.08345 | 1550 | 190 | 0 |
| NO | mean | validation | 4.55893 | 1172 | 188 | 0 |
| NO2 | ensemble | test | 5.86369 | 980 | 760 | 0 |
| NO2 | ensemble | validation | 6.28345 | 830 | 530 | 0 |
| NO2 | mean | test | 10.28192 | 1167 | 573 | 0 |
| NO2 | mean | validation | 9.34213 | 891 | 469 | 0 |
| CO | ensemble | test | 8.84345 | 1266 | 476 | 0 |
| CO | ensemble | validation | 11.58877 | 1024 | 336 | 0 |
| CO | mean | test | 18.68688 | 1334 | 408 | 0 |
| CO | mean | validation | 18.00737 | 1064 | 296 | 0 |

## Stacking 与残差混合

before 为 Stacking，after 为 Informer-LightGBM。直接 LightGBM 是同任务的独立对照。详细表另含各对照排名。

| target_pollutant | imputation_id | split | Random Forest_rmse | Gradient Boosting_rmse | rmse_before | Informer_rmse | LightGBM_rmse | rmse_after | rmse_reduction_pct |
|---|---|---|---|---|---|---|---|---|---|
| PM2.5 | ensemble | test | 1.78995 | 1.76179 | 1.88328 | 2.4011 | 1.73722 | 1.86336 | 1.05772 |
| PM2.5 | ensemble | validation | 2.3588 | 2.35086 | 2.31439 | 2.75398 | 2.30187 | 2.37732 | -2.71903 |
| PM2.5 | mean | test | 1.81159 | 2.03927 | 2.0093 | 2.76143 | 1.81548 | 1.99885 | 0.52013 |
| PM2.5 | mean | validation | 2.39061 | 2.43301 | 2.5494 | 3.10157 | 2.35026 | 2.40002 | 5.85908 |
| PM10 | ensemble | test | 2.58575 | 2.63949 | 2.61221 | 3.66802 | 2.59751 | 3.0141 | -15.38507 |
| PM10 | ensemble | validation | 4.16778 | 4.18208 | 4.54355 | 4.75064 | 4.10022 | 4.13144 | 9.07032 |
| PM10 | mean | test | 2.6272 | 2.70326 | 2.829 | 4.07736 | 2.70317 | 3.38952 | -19.81341 |
| PM10 | mean | validation | 4.08386 | 4.1124 | 4.69318 | 5.24054 | 4.10894 | 4.4638 | 4.88741 |
| NO | ensemble | test | 4.98 | 4.99725 | 8.13921 | 6.18946 | 4.75985 | 5.79462 | 28.80609 |
| NO | ensemble | validation | 13.02305 | 12.97094 | 20.50514 | 14.7459 | 12.74549 | 14.32475 | 30.14067 |
| NO | mean | test | 4.94731 | 5.96161 | 8.09588 | 7.39638 | 5.0529 | 6.7985 | 16.0252 |
| NO | mean | validation | 13.04032 | 13.10164 | 20.39983 | 14.76164 | 13.21732 | 14.08867 | 30.93733 |
| NO2 | ensemble | test | 4.37032 | 4.51164 | 4.65999 | 5.66232 | 4.41324 | 5.33029 | -14.38422 |
| NO2 | ensemble | validation | 9.59182 | 10.6383 | 12.42162 | 9.71655 | 10.1084 | 9.10602 | 26.69222 |
| NO2 | mean | test | 4.3967 | 4.63405 | 4.93202 | 6.16849 | 4.5054 | 5.53425 | -12.21065 |
| NO2 | mean | validation | 9.55758 | 10.48738 | 12.3053 | 9.71144 | 10.22023 | 8.80419 | 28.45209 |
| CO | ensemble | test | 0.03521 | 0.03777 | 0.07844 | 0.0616 | 0.03766 | 0.05615 | 28.41542 |
| CO | ensemble | validation | 0.05018 | 0.05581 | 0.10794 | 0.07484 | 0.05271 | 0.06617 | 38.70257 |
| CO | mean | test | 0.03463 | 0.03823 | 0.07587 | 0.06716 | 0.03837 | 0.05461 | 28.01536 |
| CO | mean | validation | 0.04904 | 0.05596 | 0.10471 | 0.0818 | 0.05488 | 0.06707 | 35.9476 |

## 共同评价时刻

五目标交集为验证 877 小时、测试 1,686 小时。下表列出覆盖率及第一名发生变化的条件。正式测试排名中，仅 PM2.5 Mean 在交集上由 Random Forest 变为 LightGBM。

| target_pollutant | split | n | n_formal | coverage |
|---|---|---|---|---|
| PM2.5 | test | 1686 | 1723 | 0.97853 |
| PM2.5 | validation | 877 | 1355 | 0.64723 |
| PM10 | test | 1686 | 1692 | 0.99645 |
| PM10 | validation | 877 | 878 | 0.99886 |
| NO | test | 1686 | 1740 | 0.96897 |
| NO | validation | 877 | 1360 | 0.64485 |
| NO2 | test | 1686 | 1740 | 0.96897 |
| NO2 | validation | 877 | 1360 | 0.64485 |
| CO | test | 1686 | 1742 | 0.96785 |
| CO | validation | 877 | 1360 | 0.64485 |

| target_pollutant | model_name | imputation_id | split | rmse_rank_formal |
|---|---|---|---|---|
| PM2.5 | Gradient Boosting | mean | validation | 4 |
| PM2.5 | LightGBM | mean | test | 2 |
| NO | LightGBM | ensemble | validation | 2 |
| NO | LightGBM | mean | validation | 4 |
| NO2 | LSTM | ensemble | validation | 2 |
| NO2 | LSTM | mean | validation | 3 |
| CO | Persistence | mean | validation | 2 |

## OOF 和信息边界

E4 两侧各核对 72 个目标－版本－折组合。Stacking 在三个扩展窗口用折内历史拟合，逐折核对 RF、GBM 折外预测与观测，按 RF、GBM 顺序重建元模型输入，并用冻结权重核对最终预测。Informer 核对拟合、内部早停与预测边界、未来扰动检查及目标缩放通道；残差训练表逐折关联真实标签与基础预测。最终 A3 与独立 Informer 共享基础预测，未裁剪融合值等于基础值加预测残差。保留 PM2.5 历史输入。PM2.5 的原始双端验收回执与 E1、E3 冻结产物通过摘要核验。

## 独立复算与规模

E4 有 216 个单版本与 36 个集成配置，共 252 个独立配置，其中主比较 72 个。五目标有 270 个单版本与 45 个集成配置，其中主比较 90 个。MAE、MSE、RMSE、R² 和样本数均从计分预测重算。3880 条核对包含来源主表与单版表的重叠；最大绝对差 2.274e-13，沿用绝对容差 1e-10。源表未发布 MSE 时单独标记由全精度 RMSE 平方导出。CO 伙伴端数量为 49 × (1360 + 1742) = 151998。

| target_pollutant | source_side | actual_rows | metric_rows | configurations | expected_rows | passed |
|---|---|---|---|---|---|---|
| CO | local | 43428 | 28 | 14 | 43428 | True |
| CO | partner | 151998 | 98 | 49 | 151998 | True |
| NO | local | 43400 | 28 | 14 | 43400 | True |
| NO | partner | 151900 | 98 | 49 | 151900 | True |
| NO2 | local | 43400 | 28 | 14 | 43400 | True |
| NO2 | partner | 151900 | 98 | 49 | 151900 | True |
| PM10 | local | 35980 | 28 | 14 | 35980 | True |
| PM10 | partner | 125930 | 98 | 49 | 125930 | True |
| PM2.5 | local | 43092 | 28 | 14 | 43092 | True |
| PM2.5 | partner | 150822 | 98 | 49 | 150822 | True |

## 统一数据和图表索引

manifest.csv 登记 4189 项真实文件，chart_catalog.csv 登记 535 项图表输入。可由 target_pollutant、imputation_id、split、model_name 筛选统一长表；共享宽表由 unit_mapping.csv 映射字段。两端旧图表目录及字段字典也可从 manifest 查找。训练、推理、折内预处理和共享模型成本保留原端字段，Stacking 与基础 RF/GBM、Informer 与 A3 的共享成本应避免重复相加。

未保存逐优化步梯度、各次 MICE 内部后验抽样路径；天然缺测位置没有真值。残差树只记录训练 L1。特征顺序、权重及矩阵可用于后续解释，本阶段未计算 SHAP。伙伴端无需为本阶段补交核心文件。

## 研究发现、适用范围与后续分析

CO 测试集两个方案都由 Persistence 领先，NO 从 Mean 的 Persistence 变为 MICE 的 LightGBM。PM10 与 NO2 的两种测试方案均由 Random Forest 领先。PM10 验证集 LSTM 领先，说明按不同时段描述排名很重要。Stacking 在部分目标上明显落后。建议第九阶段先检验短期自相关及周期性，再分开估计插补与集成收益；对照 Informer 收敛和修正前后误差，检查 Stacking OOF 与测试输入分布、特征重要性、高浓度峰值和配对时间序列块 Bootstrap 区间。机制和外部泛化能力仍待验证。

原始 Data_Dictionary.docx 在 Carbon monoxide 项列出 mg/m³ 或 µg/m³，并注明 Confirm unit。CO 保留发布数值，物理单位待上游确认。五种目标来自巴黎同一城市、同一年和同一次时间划分，各模型使用同一模型种子。等权跨目标统计仅描述这一组实验。各端硬件和计时范围不同。

## 自动化测试与运行说明

首次用默认 PyTorch 运行旧套件，28 项中 1 项历史 Informer smoke 回放失败，21/234 个值超出原测试容差，最大差异 2.861023e-06。按项目冻结路径选择 PyTorch 2.5.1+cpu 后，旧套件 28/28 通过。两次全量旧套件均触发阶段二既有用例在 360 小时的修改副本上进行临时插补器拟合，阶段四用例还在内存中拟合了 smoke 的 Stacking 元模型副本。这些操作均未写回正式插补、权重或预测。这是对本阶段禁止重新训练或拟合约束的一项执行偏差。复现入口仅执行无拟合的相关回归。新增共同时间戳测试的首版有一处查询变量作用域错误，已修复并通过正式验收套件。

本次只读验收套件 29 项通过，0 失败，0 跳过，含 3 项新增发布测试。详见 audit/acceptance_tests.log 与 audit/regression.log。

## 交付和复现

输出根目录为 outputs/stage8_5_e4/final。audit/ 保存逐项审计；validated/ 按目标缓存已验证分区；all_pollutants_predictions.parquet 与 e4_predictions.parquet 支持条件读取。delivery.json 登记交付摘要。依次执行以下命令可复现；all 可代替分步命令。

```powershell
$env:PM25_TORCH_SITE='D:/torchvenv/Lib/site-packages'
python -B scripts/14_validate_e4_final.py scan
python -B scripts/14_validate_e4_final.py validate
python -B scripts/14_validate_e4_final.py merge
python -B scripts/14_validate_e4_final.py analyze
python -B scripts/14_validate_e4_final.py accept
```

首次排查运行 python -B -m unittest discover -s tests -v，按文档指定 PyTorch 后用 python -B -W ignore -m unittest discover -s tests -v 复核。后续应使用上方只读入口。
