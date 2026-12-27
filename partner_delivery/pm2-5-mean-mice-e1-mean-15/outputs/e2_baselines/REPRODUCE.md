# 正式 E2 复现

本端独立目录为 `outputs/e2_baselines`。共享工程位于 `.\informer-lightGBM`。运行工作目录为 `.\pm2-5-mean-mice-e1-mean-15`。所有命令使用 PowerShell，训练数据及模型定义直接从共享根读取。

## 本次运行命令

```powershell
$project = '.\informer-lightGBM'
$dest = 'outputs/e2_baselines'
$python = 'work/e2_python3120/python.exe'
$opts = @('--project', $project, '--out', $dest, '--config', 'configs/core.yaml', '--packages', 'work/e2_env', 'work/e2_torch', 'work/e2_support', '--resume')
& $python -B -X utf8 -u "$dest/reproduce/train.py" @opts *> "$dest/logs/train.log"
if ($LASTEXITCODE) { throw "训练失败，见 logs/train.log 和 logs/events.jsonl" }
& $python -B -X utf8 -u "$dest/reproduce/export.py" @opts *> "$dest/logs/export.log"
if ($LASTEXITCODE) { throw "导出失败，见 logs/export.log" }
& $python -B -X utf8 -u "$dest/reproduce/verify.py" @opts *> "$dest/logs/verify.log"
if ($LASTEXITCODE) { throw "复核失败，见 logs/verify.log" }
& $python -B -X utf8 -u "$dest/reproduce/deliver.py" @opts
if ($LASTEXITCODE) { throw "索引生成失败" }
```

每个最终模型、折内预处理和折内基础模型独立原子写入完成标记。相同配置下 `--resume` 核对文件哈希并复用已完成单元；中途失败的单元可单独恢复。代码、数据版本或配置变化会使缓存失效。保留本次交付快照时，可用新输出目录重跑；正式训练数据缓存仍指向共享工程。独立的 `--smoke` 走共享 smoke 特征，写在指定目标下的 smoke 子目录。正式、smoke 分区各自生成配置标识。此前的七基线轻量验证见兄弟目录 `baseline_preflight`。

## 在相同架构的 Windows CPU 机器上准备环境

本机使用 CPython 官方 3.12.0 x64 嵌入包，Python、NumPy、pandas、SciPy、scikit-learn、joblib、PyArrow、LightGBM、PyTorch CPU 版本与共享运行记录一致。PyArrow 和 LightGBM 读取共享项目附带的二进制包。其余依赖安装在本端工作目录。安装明细及两个已恢复的路径长度错误见 logs。重建环境可在空的工作区目录执行以下命令，需要可联网的 CPython 3.12 x64 pip 宿主。

```powershell
$pipHost = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
& $pipHost -B -X utf8 'outputs/e2_baselines/reproduce/setup.py' --work work
if ($LASTEXITCODE) { throw "环境安装失败" }
```

安装器固定全部已用包的版本，并检验官方 CPython 发布包和 PyTorch CPU wheel 的 SHA-256。模型工厂、训练窗口及 LSTM 训练循环保留共享实现。初始审计的文件列表位于 `../baseline_preflight/source_files_sha256.csv`；本端同时在 `configs/source_files_sha256.csv` 存放副本。在其他机器用已迁移的交付目录启动时，两者择一可用。

## 结果与时间口径

- `results/model_metrics.csv` 包含 42 个直接配置与 7 个 MICE 集成配置，每个配置有 validation 和 test 两行。主比较用 `results/main_comparison.csv`。逐点 CSV 以任务书的 experiment_id 命名。
- 树模型按真实观察标签训练。Stacking 在训练时间轴前半段后划出三个连续折外块，每折仅用此前历史重新拟合插补器与 RF/GBM；折外真值仅用于组成元模型训练集。最终阶段共享全训练期的 RF/GBM 与独立基线相同。
- `checkpoints/<版本>/<模型>/complete.json` 的 train_time_sec 是直接拟合时间，reused_training_sec 是 Stacking 复用成本；指标表两者相加。规则的拟合时间为零。集成时间对应在本机顺序执行五套模型链并聚合的成本。CPU 墙钟耗时因机器和负载而异。既有全数据插补和特征文件的生成时间未计入本轮。
- 运行时只用训练/验证数据拟合和早停。测试预测按已冻结参数生成。epoch 和 tree history 的监控字段只有训练/验证指标。人工遮蔽专用于既有 E1。
- 可视化表的筛选、单位和限制见 `visualization_data/README.md`、chart_catalog.csv 和字段字典。最终复核加载权重、重放预测与 OOF，从原尺度 CSV 逐组计算三项指标，并用独立的时间索引汇合五套预测。全文件快照见 delivery_files.csv，索引排除自身和运行锁。

