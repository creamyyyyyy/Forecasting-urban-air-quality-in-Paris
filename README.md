# 巴黎 PM2.5 预测实验

本端第八阶段独立验收、E2/E3 结果、可视化索引与合并前待办见[阶段 8.1 验收报告](docs/stage8_core_validation.md)。

第七阶段本端负责 Informer、Informer-LightGBM 及其消融。正式输入核验、逐折样本数、Windows 单套/批量/恢复命令和双端交付清单见[核心模型正式实验手册](docs/stage7_core.md)。

## 阶段一进度

四份原件已通过发布摘要核验，Raw 与 Processed 逐字节相同。阶段一已按确认口径完成审计、清洗、连续索引和划分。原始工作区包含开发任务书和 references 下的两篇论文。

首次通过 curl.exe 访问 Zenodo API、随后放行联网直接下载 Raw_DATA.csv（含两次重试），均返回退出码 6，提示 `Could not resolve host: zenodo.org`。发布页可查到四个文件名和 MD5，其中两份 CSV 的发布摘要相同。首次 smoke 与正式核验均检出四个缺件并按预期以退出码 2 停止。

从项目根目录运行。当前实测 Python 3.12.0、pandas 3.1.0、PyYAML 6.0.3；Windows 上的 Europe/Paris 时区数据由 tzdata 提供。

```powershell
python scripts/01_inspect_data.py --config configs/core.yaml
python -m unittest discover -s tests -p test_stage1_outputs.py -v
```

把 [Zenodo v1](https://zenodo.org/records/17167030) 发布的以下文件按原名放入 `data/raw/` 后，可追加 `--resume` 重跑。脚本每次重新计算本地文件摘要并对照发布方 MD5，无缓存依赖。`--smoke` 将核验记录写入独立子目录。

- `Raw_DATA.csv`
- `Processed _DATA.csv`
- `Data_Dictionary.docx`
- `Preprocessing Traceability.xlsx`

来源核验记录保存在 `outputs/data_audit/source_check.json`。缺件或摘要不符时退出码为 2。smoke 仅核验来源，正式运行生成小时表、质量统计及划分，成功退出码为 0。

## 发布版本的审计结果

- CSV 有 8636 行、12 列。首行第一格为 timestamp，其余格保留首小时观测。以第二列原样时间标签检查，全年从 1 月 1 日 00 时到 12 月 31 日 23 时，递增、无重复。第一列其余 8635 个时间与第二列一致。按无偏移的小时标签计算，有 79 段共 124 个缺口小时，最长 11 小时。
- 发布页标注 CET/CEST，字典仅有时区示例，处理日志说明保留原始时间。第 1994 行的 3 月 26 日 02 时在巴黎当地不存在，第 7111 行的 10 月 29 日 02 时在当地出现两次，CSV 只有一条且无偏移。实际 UTC 时刻未定。
- 第 8–12 列按 CO、PM10、PM2.5、NO、NO2 对照论文表 1，排除 −999 后，二月均值逐列与发表值一致。第 10 列保留 8569 个可见非缺失值，范围 0.5–86.5；67 条为 −999。同一顺序的五列 −999 计数为 233、1555、67、39、39，与论文表 2 的缺失计数不同。没有发布插补前后的逐点标记，历史处理程度未知。
- 第 3–7 列按 NOAA ISD 复合字段结构检查。静风时风向 999 共 10 条，风速仍可用；能见度 999999 共 9 条；海平面气压质量码 2 共 4 条，单列待审。第 6 列形似露点，字典列有相对湿度，二者含义不同。CO 原始单位留待核实。
- `column_description.csv` 给出一基列号、候选含义和单位。`missing_statistics.csv` 的分母为文件中实际存在的行数；`missing_intervals.csv` 单列整行缺失的小时标签。`abnormal_records.csv` 保留原始行号、字段、值及原因。`source_observation_mask.csv` 是发布数据可见值掩码，并保留候选目标原值。各文件及 `data_summary.json` 均在 `outputs/data_audit/`。
- 连续索引使用第 2 列原样小时标签，保留两条 DST 相关记录。第 6 列原码仅供追溯；CO 保留原数值和未知单位；4 条气压质量码 2 保留数值并记录标志。无重复时刻，若输入出现重复则停止审阅。保留高浓度值。
- `data/processed/hourly_cleaned.csv` 含发布文件行号、目标原码、第 6 列原码、清洗后的测量值、有效目标 y_true 及 split。`data/processed/observed_mask.csv` 与小时表逐行对齐。目标真值仅来自第 10 列的有效发布观测。新增的 124 个小时和原有 67 个 −999 目标均为空。missing_statistics 的末四列统计完整小时轴，missing_intervals 中 hourly: 前缀表示完整小时轴上的连续缺失。
- 在 8760 个小时标签上将累计比例边界向下取整，按目标时间归属划分。训练 5606 小时（有效目标 5491），验证 1402 小时（1355），测试 1752 小时（1723）。精确时间及零基左闭右开位置保存在 `outputs/data_audit/split_indices.json`。有效目标数尚未扣除后续窗口历史要求。

字段核对依据为[巴黎论文表 1 与表 2](https://doi.org/10.1371/journal.pone.0336897)、[NOAA ISD 字段说明](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf)及随发布版本提供的数据字典和 Traceability 工作表。

## 阶段二 · 插补与验证集人工遮蔽

从项目根目录依次运行以下命令。当前解释器为 CPython 3.12，Parquet 使用 PyArrow 22.0.0。可在实验环境中安装该版本，或使用项目本地的 `.stage2-deps/cp312`。其他实测依赖版本见 `outputs/imputation/run_config.json`。

```powershell
python scripts/02_preprocess_data.py --config configs/core.yaml
python scripts/03_evaluate_imputation.py --config configs/core.yaml
python -m unittest discover -s tests -v
```

两个脚本均支持 `--smoke` 和 `--resume`。smoke 取正式训练末尾 480 小时、验证开头 240 小时和首个 MICE 种子，输出至独立的 smoke 子目录。正式运行或同配置断点续跑时依序执行 02、03。每个插补器和主数据表独立校验；E1 校验模型、掩码、逐点预测与指标。配置、依赖、实现、数据或划分变化会产生新的检查点键。

**拟合与适用范围。** 正式 P0 均值及五个 P1 插补器都只使用首 5606 小时。P1 采用 BayesianRidge、均值初始化、十轮后验抽样，种子为 42–46。每行包含十个同刻测量值、小时与星期周期编码，以及各测量值的 1/3/6/12/24 小时滞后。先在当前可见原数据上做正向 lag，缺失历史和起始历史使用相应训练均值。这些辅助输入使之后的 24 小时模型窗口最早可间接引用目标前 48 小时的原始记录。任何训练均值和模型参数本身还依赖其拟合历史。

固定模型在批量变换时逐轮使用相同的已拟合条件回归，均值和标准差仅由该行输入求得。每个更新步骤的标准正态扰动按种子、步骤和绝对小时标签定位。改变后续行或后续遮蔽不会移动先前行的抽样位置。完成抽样后，仅对填补的非负物理量限制下界为零，风向限制在 0–360 度。各训练历史中的常数列以常数填补，全缺失列保留缺失并登记以供下游排除。当前正式训练的十个字段均可拟合。第 6 源列不参与，CO 始终保留原尺度。

**文件及标签。** `outputs/imputation/` 含 `mean_imputed.parquet`、`mice_imputed_01.parquet` 至 `mice_imputed_05.parquet`、`observed_mask.parquet`、三个验证集人工遮蔽掩码、完整配置、预处理器检查点及 E1 输出。六张主表仅存输入变量；监督标签始终从阶段一小时表读取 `y_true` 和 `target_observed`。正式预处理器仅适用于最终训练流程。后续 OOF 折须单独调用 `FoldImputer.fit`，只传该折允许拟合的历史，并排除内部早停段。

**E1。** 固定遮蔽种子 42，分别在每个变量有效验证观测中无放回抽取 5% 和 10%（四舍至最近整数）。第三种场景从十个变量均有观测的验证窗口中选择三个互不相邻的完整 12 小时段，同时遮蔽。三个场景都先遮蔽再构造滞后；保留验证边界之前的 24 小时作历史。MICE 主结果使用五套逐点估计的均值，同时保存单套估计与指标。`imputation_predictions.csv` 可按场景、变量、方法及插补编号复算 `imputation_metrics.csv`。风向采用任务书规定的普通绝对误差和平方误差，单位为度；CO 误差使用未换算的源单位。

## 阶段三 · 特征与监督样本

在阶段二产物就绪后，从项目根目录运行。smoke 使用阶段二独立的 smoke 输入及输出目录；正式运行使用 Mean 和五套 MICE。两个模式均支持追加 `--resume` 校验和复用各版本产物。

```powershell
python scripts/04_build_features.py --config configs/core.yaml --smoke
python scripts/04_build_features.py --config configs/core.yaml
python -m unittest discover -s tests -v
```

正式样本清单位于 `outputs/features/samples.parquet`，索引为目标时刻 s，各版本和数组均沿用该行序。清单保存原始有效标签、split、目标在小时表中的零基位置、窗口起点 s−24 和预测起点 s−1。先按目标时间确定所属区间，再取边界前可用历史。全年共有 8545 个样本，训练 5467、验证 1355、测试 1723；排除了 191 个缺失目标和 24 个历史不足的有效训练目标。验证和测试均具备 s−168 小时位置，周周期基线额外排除数为 0。

- 每个插补版本的 `tree.parquet` 有 306 个原尺度特征，按目标时刻索引。十个变量各有 6 个滞后、6 个对应缺失标记、1 个窗口缺失计数、8 个均值和标准差、6 个极值、3 个变化量，另有 6 个目标日历特征。标准差采用总体标准差（ddof=0），h 小时变化量为 x(s−1)−x(s−1−h)。字段顺序保存在版本目录的 `manifest.json`。
- 每个版本的 `sequence.npz` 中，x 为 float32 的样本数 × 24 × 10 数组，时间从早到晚；y_scaled 为样本数 × 1 数组。公共 `sequence_context.npz` 保存历史日历、目标日历和历史缺失标记，依次使用键 history_calendar、target_calendar、history_missing。日历与测量通道的顺序见 `summary.json`；PM2.5 为零基第 7 通道。
- 各版本分别保存 `input_scaler.joblib` 与 `target_scaler.joblib`。输入 MinMaxScaler 拟合该版本 5606 个训练小时，目标 MinMaxScaler 单独拟合训练期 5491 个有效原始目标，预测后用目标 scaler 反变换。当前产物对应最终训练区间。后续 OOF 须以每折独立插补的数据构建窗口，并向 fit_scalers 传入排除内部早停段后的拟合历史。
- 每个窗口直接读取 24 个小时。对 MICE，最早的插补输入可经 lag24 间接依赖 s−48 的原始观测。单元测试对六套产物逐时滞复核全部序列，并在各 split 首尾独立重算树特征；用真实验证窗口在固定插补器下扰动目标小时及以后观测，检验两类输入和固定测试读出的因果一致性。

## 阶段四 · 七个基线的 smoke 验证

在本机 PowerShell 中从项目根目录执行。项目解释器为 Python 3.12.0。默认 PyTorch 2.11.0+cpu 导入时出现 WinError 1114；下面的环境变量仅为加载 torch 指定另一套已验证的同 ABI CPU 安装。LightGBM 4.6.0 位于项目目录 `.stage4-deps`。在已有可用 CPU PyTorch 与 LightGBM 的环境里可以直接运行两个 Python 命令。

```powershell
$env:PM25_TORCH_SITE = 'D:/torchvenv/Lib/site-packages'
python -B scripts/05_train_baselines.py --config configs/core.yaml --smoke
python -B -m unittest discover -s tests -v
```

smoke 沿用阶段二和三的小样本时间范围，使用 Mean 和 MICE 第 1 套（插补种子 42），每套 446 个训练标签和同一组 234 个验证标签。树数、网络大小和早停参数采用正式初始值。指标均在 PM2.5 原尺度计算；截断前预测逐点保留，计分采用非负预测。阶段四入口只评价验证集。追加 `--resume` 可按数据、代码、参数、版本和时间折校验输出并复用。

- Persistence 读取 s−1，Seasonal Persistence 读取 s−168，缺失历史使用当前版本插补值。指标的 lookback 记录比较协议可用窗口，分别为 24 和 168 小时。
- RF、GBM、独立 LightGBM 分别使用 800、600、300 棵树。任务书未单独给出 Stacking 元学习器的复杂度，采用独立 LightGBM 的初始回归参数，只输入 RF 和 GBM 两列原尺度预测。训练区间前半段作为初始历史，后半段分成三个连续折。每折仅用该折历史拟合插补器、构造特征并训练基础模型，树模型直接使用原尺度。合并三个折的有效标签后训练元模型。验证时复用独立 RF、GBM 在完整训练区间重训后的模型和预测。本轮每套的三个块分别有 80、77、78 个真实标签。
- LSTM 接收 24 步历史，每步拼接 10 个缩放后的测量值、6 个历史日历编码和 10 个历史缺失标记。月份除以 12。单层 hidden=64，末步输出接 Dropout(0.2) 和 Linear(64,1)，MSE、Adam 0.001、batch=32，最多 30 轮。保存验证 MSE 最低的权重，连续 5 轮无改善时停止，并使用独立目标 scaler 反变换。
- 输出根目录为 `outputs/baselines/smoke/`。汇总表 `model_metrics.csv` 包括 MAE、RMSE、R²、样本数和耗时。每个版本目录包含 `predictions.csv`、可加载的模型、逐轮日志及 `stack_oof.csv`；各折目录包含确切时间边界、插补器和基础模型。Stacking 计时包含复用的基础模型拟合与预测耗时；汇总各模型时间时会重复计算这一部分。

**参考实现差异。** 巴黎论文给出 RF 800 棵、GBM 600 棵及叶节点大小 8；论文还报告了特征子采样和超参数搜索。作者公开的 MATLAB 脚本按 80/20 划分、优先选择 NO₂、执行训练集特征筛选和超参数搜索，LSBoost 使用 800 棵，Stacking 的 LSBoost 元学习器使用训练内预测。本项目遵循任务书的 PM2.5、64/16/20、固定 306 个树特征、种子 42、三折顺序 OOF 和 LightGBM 元学习器。RF 沿用 sklearn 的全特征候选默认值。[论文第 3.5–3.7 节](https://doi.org/10.1371/journal.pone.0336897) · [作者 MATLAB 训练脚本](https://github.com/SomiaAsklany/using-ensemble-machine-learning/blob/main/02_train_models%20%281%29.m)
