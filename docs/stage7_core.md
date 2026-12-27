# 第七阶段核心模型正式实验 · 准备检查与运行手册

## 准备结论

2026-11-29，本端已核对两份任务书、阶段一至四留存审计、阶段五独立模型及阶段六混合模型的既有成果。正式输入通过本地检查，35 项训练任务待执行。伙伴端的实际文件清单尚未提供，跨机核验命令见下文。

本次实跑了正式输入检查和七项接口测试。检查覆盖任务选择与正式参数、既有成果摘要、完整特征张量、浮点预测的 CSV 往返、跨成员裁剪与集成、缓存损坏拒绝、A2/A3 共用 OOF 的输入列，以及临时目录中汇总与验收的往返。接口用例内部耗时 9.064 秒，用例中模拟的回执均随临时目录清除。项目正式目录内的训练完成回执数为 0。

数据为 Zenodo 17167030 v1。四个原件均核对发布 MD5 与阶段一 SHA-256。65 个共享文件的项目相对路径与完整 SHA-256 见 [共享指纹](../outputs/core_formal/preparation/shared_sha256.json)。清单内容指纹为 `2bb0c02e45bb3f0288b1b24baebce992bb785cad03ca7386835256fdbce4bb7c`。原始 CSV 的 SHA-256 为 `d1a245625c93a3a771d117524dd7aaa811fdb79e4e9be1b26048dc4652beff08`。正式样本文件 SHA-256 为 `248b181568e6f9c0ef6127e4bd23cee136c215a36dc43e4ba8a3acd8c3c7e4c8`。

六套数据逐套核对主实验插补表、插补种子、拟合截止、观测值、独立输入/目标缩放器、树特征清单、序列、日历、真实标签和共享时间戳。目标为 PM2.5，单位 µg/m³，十个测量输入中目标通道索引为 7。encoder 使用目标小时 s 之前的 24 小时，decoder 使用已知的最后 12 小时并为 s 附一个零占位；s 的日历可用。MICE 的因果辅助滞后能间接用到 s−48 的原始测量。时间沿用源小时标签，实际 UTC 偏移未知。

| 划分 | 起止时间（含端点，2023 年） | 小时 | 有观测标签 | 有效模型样本 |
|---|---|---:|---:|---:|
| 训练 | 01-01 00:00 至 08-22 13:00 | 5,606 | 5,491 | 5,467 |
| 验证 | 08-22 14:00 至 10-19 23:00 | 1,402 | 1,355 | 1,355 |
| 测试 | 10-20 00:00 至 12-31 23:00 | 1,752 | 1,723 | 1,723 |

最初 24 个训练标签缺少完整输入窗口。六套正式模型均以同一份样本清单给出的 1,723 个测试时刻评价。逐划分有效时间戳 SHA-256 见 [样本核对表](../outputs/core_formal/preparation/sample_counts.csv)。

| 折 | 拟合区间（起点均为 01-01 00:00）截止 | 内部早停区间 | OOF 预测区间 | 拟合 / 早停 / OOF 有效数 |
|---|---|---|---|---:|
| 1 | 04-04 09:00 | 04-04 10:00 至 04-27 18:00 | 04-27 19:00 至 06-05 17:00 | 2,184 / 553 / 905 |
| 2 | 05-05 13:00 | 05-05 14:00 至 06-05 17:00 | 06-05 18:00 至 07-14 15:00 | 2,908 / 734 / 910 |
| 3 | 06-05 16:00 | 06-05 17:00 至 07-14 15:00 | 07-14 16:00 至 08-22 13:00 | 3,641 / 911 / 915 |

每套预期 2,730 条真实 OOF 残差。沿用阶段六策略，每折历史前 80% 拟合插补器、两个 scaler 和网络，末尾 20% 内部早停；保留内部验证损失最低的检查点，随后直接预测该折 OOF 块。最终独立 Informer 用整个训练段拟合、外部验证段早停。OOF 历史规模较小可能使残差分布和最终模型不同。

## 训练清单与接口变化

| 任务 | 覆盖 | 拟合次数 | 可复用产物 |
|---|---|---:|---|
| `base` | Mean 和五套 MICE | 6 次最终 Informer | 每套权重、验证及测试基础预测供 A1/A2/A3 共享 |
| `fold1`、`fold2`、`fold3` | 每套三折 | 18 次 OOF Informer | 每折预处理、基础预测、特征、真实残差供 A2/A3 共享 |
| `a3` | 六套 | 6 次 LightGBM | 202 列残差输入，E2 与 E3 复用 MICE A3 |
| `a2` | 五套 MICE | 5 次 LightGBM | 仅一列未截断基础预测值 |

共 24 次 Informer、11 次残差 LightGBM，另有 18 组必需的折内预处理拟合。E3 的 A1/A3 引用 E2 明细。逐项清单见 [task_list.csv](../outputs/core_formal/preparation/task_list.csv)。模型种子 42，MICE 种子 42–46，最大 30 轮、patience 5、CPU 4 线程、workers 0。最终 Informer 的训练批大小 32、Adam 0.001，具体模型与 LightGBM 参数见 [正式冻结记录](../outputs/core_formal/preparation/freeze.json)。机器与依赖版本另有记录。训练按一个任务一进程串行调度。

原独立 Informer 入口只留存验证预测。正式包装器从同一最佳检查点做一次测试推理，将验证/测试基础预测持久化供残差模型读取。原混合入口按整套执行，正式入口调用相同折训练函数实现逐折调度。旧训练源码及既有模型均保留。正式入口只接受六个正式版本，使用 `outputs/features`、独立 `informer/full` 检查点目录和本端正式配置标识。

## Windows 终端命令

以下命令使用已在本机核验的解释器。在 PowerShell 或 Conda PowerShell Prompt 执行：

```powershell
Set-Location 'D:\Projects\informer-lightGBM'
$env:PM25_TORCH_SITE = 'D:\torchvenv\Lib\site-packages'
$py = 'D:\python312\python.exe'
& $py -B scripts/08_core_formal.py prepare
& $py -B scripts/08_core_formal.py plan
```

若使用传统 Conda Prompt（cmd.exe），先设环境，后续把 PowerShell 的 `& $py` 换成 `D:\python312\python.exe`：

```bat
cd /d D:\Projects\informer-lightGBM
set "PM25_TORCH_SITE=D:\torchvenv\Lib\site-packages"
D:\python312\python.exe -B scripts/08_core_formal.py prepare
```

伙伴端可对照共享指纹逐路径核验，也可提供同格式的清单。把对方的文件另存为本项目根目录的 `partner_shared_sha256.json` 后运行：

```powershell
& $py -B scripts/08_core_formal.py prepare --partner .\partner_shared_sha256.json
```

准备完成后，按需要选择以下命令。单套 `mice_01` 包含 A1、三折 OOF、A3 和 A2；将版本换成 `mean` 会执行相应的五项任务。

```powershell
& $py -B scripts/08_core_formal.py run --version mice_01 --resume
```

单模型或单折示例：

```powershell
& $py -B scripts/08_core_formal.py run --version mean --task base --resume
& $py -B scripts/08_core_formal.py run --version mice_03 --task fold2 --resume
& $py -B scripts/08_core_formal.py run --version mice_03 --task a2 --resume
```

`a2` 和 `a3` 会先验证并补齐本套必需的基础模型及三折。可把同一命令中的 `run` 换成 `plan` 预览。单折可独立启动。全部与中断恢复共用一条命令：

```powershell
& $py -B scripts/08_core_formal.py run --resume
```

最终 Informer 从最近完整 epoch 恢复优化器和随机状态；OOF 以折为恢复单元，中断在折内会重新执行该未完成折。完成的任务按数据、源码、配置、依赖任务和文件 SHA-256 校验后跳过。进程异常终止时进度可能暂留 `running`；重启后按实际落盘检查点恢复。缓存摘要异常时命令报告路径并停止。整批结束自动汇总；分开执行完 35 项后可单独汇总。任务级预测、指标与签名在该任务结束时已可查看。

```powershell
& $py -B scripts/08_core_formal.py status
Import-Csv .\outputs\core_formal\progress.csv | Format-Table imputation_id,task,status,elapsed_sec
Get-Content .\outputs\core_formal\tasks\mice_01\base\run.log -Wait -Tail 20
```

最后一条在对应任务启动后使用。在第二个终端查看，Ctrl+C 可退出日志跟踪。每个任务目录内的 `state.json` 保存最近一次起止、耗时和异常摘要，`run.log` 保留各次输出。折内实时 epoch 表由记录器逐轮写入。正式数据准备及接口测试可单独复核：

```powershell
& $py -B -m unittest discover -s tests -p test_stage7_core.py -v
& $py -B scripts/08_core_formal.py publish
& $py -B scripts/08_core_formal.py validate
```

`publish` 和 `validate` 是正式任务全部完成后的命令。后者只读检查 35 个任务签名、数据配置、折边界、标签、最佳轮、权重可加载性、基础预测共享、残差加法和裁剪、逐时刻集成、指标重算及交付摘要。正式任务未齐时列出缺项并返回非零退出码。

## 结果字段、归档与双端合并

以下路径以 `outputs/core_formal/` 为起点，另列出的源路径以项目根目录为起点。各端以项目相对路径传递，保留本端命名空间。

| 交付内容 | 文件或定位方式 | 用途 |
|---|---|---|
| 输入与运行身份 | `preparation/` 下的共享指纹、冻结配置、环境、样本数、折计划、任务表 | 双端校验输入、时钟、种子和评价集合 |
| 单套预测、模型及日志 | `tasks/<版本>/<任务>/` 的 `done.json`、`predictions.csv`、`model_metrics.csv`、残差模型/参数、特征及重要性；`run.log`、`state.json` | 单套结果与恢复。每折的 `fold_N/manifest.json` 定位预处理器、特征、OOF 明细及权重 |
| 引用的独立模型和过程表 | 项目根目录 `outputs/informer/full/<版本>/<签名>/` 与各个任务清单明确列出的 `outputs/visualization_data/runs/<签名>/` | 最佳/续跑权重、逐 epoch 训练与验证 MSE、学习率、耗时、折内与最终预测记录。交付时按清单取具体分区 |
| 集成预测 | `predictions/core_full_ensemble_A1.csv`、`A2.csv`、`A3.csv`（同一前缀） | 先对齐五套成员并平均各自最终非负预测，再计算指标。每套融合先做原尺度加法再裁剪 |
| E2 与 E3 | `results/model_metrics.csv`、`e2_summary.csv`、`ablation_metrics.csv`、`comparison_deltas.csv` | E2 包含单套及集成，四组主结果各有验证与测试两行；E3 包含五套成员及集成的 A1/A2/A3、相对 A1/A2 的差异 |
| 过程与诊断 | `results/fold_boundaries.csv`、`run_summary.csv`、`train_thresholds.csv`、`error_groups.csv`、`peak_diagnostics.csv`、`example_windows.csv` | 训练时段与实际样本、原生 gain/split、训练分位阈值、后验诊断与固定窗口 |
| 可视化及完整性 | `manifest.csv`、`chart_catalog.csv`、`delivery.json` | 准备时显示待运行项；汇总后列出实际表、行数和 SHA-256。交付清单覆盖引用到本端目录之外的正式产物 |

单位沿用 µg/m³，R² 无量纲。时间主键为 `timestamp`，预测起点 `forecast_origin=timestamp−1h`。推荐合并键为 `experiment_id, imputation_id, split, timestamp`，对过程表再加 `fold_id`、epoch 或特征名。合并前要求共享指纹、目标时刻和真实标签相同，并校验本端 `delivery.json` 的各文件摘要。E2 合并时取 `e2_summary.csv` 四个配置，合入伙伴端其余 14 个配置。成员指标与 E3 独立保留。

`y_pred_base_raw` / `y_pred_base` 是未截断的独立基础预测；`residual_true=y_true−y_pred_base_raw`。`y_pred_raw` 是独立模型的原尺度输出或混合模型的原始加法结果，`y_pred` 是用于指标的最终预测。集成的 `y_pred_raw` 和 `y_pred` 各自取成员对应列的均值，成员有负值时两者不能通过集成后一次裁剪互推。`error=y_true−y_pred`，`abs_error_reduction` 为修正前绝对误差减修正后绝对误差。残差训练表的 `residual_pred_train` 标为训练内拟合。正式阶段的测试残差真值仅在预测落定后用于评价。

模型指标表中的耗时表示完整链路。混合模型含复用的基础和三折训练时间，集成含五套成员时间；比较表各行有共享计算，不能累加当作墙钟总耗时。任务回执保留独占拟合和分 split 推理计时，折记录另列预处理耗时。自然缺失真值、历史逐轮插补抽样及额外梯度轨迹没有可靠观测值。七种伙伴端模型、E1、最终图表及 PPT 均不在本入口的任务清单内。
