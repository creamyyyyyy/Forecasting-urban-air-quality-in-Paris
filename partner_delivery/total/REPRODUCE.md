# 四目标 E1 / E2 复现说明

共享工程和上一轮 PM2.5 检查点分别位于桌面工程及同工作区的 outputs/e2_baselines。沿用上一轮冻结的 Python 3.12.0 CPU 依赖，数据、特征工程、模型定义和评分函数来自同一共享工程。机器迁移时同时保留 baseline_preflight 的源文件哈希清单及 e2_baselines 的折内插补器。准备环境的方法见上一轮 REPRODUCE.md 和本目录 reproduce/setup.py。

从本次 Codex 工作目录执行以下 PowerShell 命令。

```powershell
$w=(Get-Location).Path
$p='.\informer-lightGBM'
$d=Join-Path $w 'outputs/four_pollutants'
$py=Join-Path $w 'work/e2_python3120/python.exe'
& $py -B -X utf8 "$d/reproduce/audit_targets.py" --project $p --out $d
if($LASTEXITCODE){throw 'E1 核对失败'}
& "$d/reproduce/run.ps1" -Project $p -Workspace $w
```

run.ps1 先复核四个目标的轻量版本（Mean、MICE_01）。NO、NO₂ 和 PM10 复用已完成的训练，重新回放检查点。CO 原轻量第一折的 80 个小时都缺少实测浓度。经人工确认，co_smoke.py 沿用正式训练期三折的起止时刻，各折在有效训练历史及下一预测块按时间等间隔抽取 240 和 80 个真实标签。外部轻量验证集保持原时段。原始失败保存在 CO/smoke/logs，补验模型、时间戳、评价及回放凭据保存在 CO/supplemental_smoke。

四个目标全部通过轻量验证后，脚本顺序运行正式 train.py、export.py 和 verify.py，再调用 deliver.py 和 summary.py 编制清单。各目标正式结果分别保存在 NO、NO2、PM10 和 CO 目录。每个目标用六套完整输入、七种模型及原定的三个顺序 OOF 折。每次继续运行前检查缓存键和完成文件哈希。每套学习器针对各自目标单独拟合。

源数据中的 NO、NO2、PM10 均沿用 µg/m³。CO 沿用未换算源数值，其物理单位未定。四个目标分别用清洗后自身的有效观测生成标签及小时清单。六套插补数值和输入 scaler 复用；共用时刻的树特征与时序数组复用，新增时刻调用同一窗口函数补齐输入。每个目标的输出 scaler 仅拟合训练期该变量的有效观测。持续性基线从本目标读取前 1 或 168 小时的对应插补值。Stacking 的折内插补器在相同历史区间、相同种子和相同变量集合上拟合，按哈希复用旧权重，再训练新的目标专属基学习器和元模型。折记录的 imputer_fit_sec 为空表示复用，fit_and_features_sec 为本轮读取和构造特征的实际成本。

正式指标按目标、模型、插补方式、划分查询，验证集和测试集分别对齐五套 MICE 的最终非负预测、等权平均后计分。逐变量分箱使用其训练期观测，P90/P95 诊断阈值也按变量分别计算。每个目标均留存训练日志、预测、误差分组、重要性、折边界、配置、运行时间和数据哈希。小时索引沿用共享工程的源钟时间标签。
