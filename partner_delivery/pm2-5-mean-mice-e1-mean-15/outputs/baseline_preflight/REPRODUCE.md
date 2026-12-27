# 本端预审复现

工作目录为 `.\pm2-5-mean-mice-e1-mean-15`。原始共享目录以只读方式使用。下列三条 Python 调用依次回读共享结果和树模型、回放两个 LSTM、生成可视化索引并再次核对共享源文件哈希。运行产生的计时取决于本机。复查交付快照时，可先用文末的哈希命令；重新运行会刷新指定独立目录中的本端结果和计时。

## 实际运行命令

从上述工作目录使用 PowerShell。隔离依赖在本机 `work/audit_py312`，来源见下一节。为另存一次回放，可把整个交付目录复制到新位置，将 `$dest` 指向副本；参数、共享根与环境保持一致。

```powershell
$project = '.\informer-lightGBM'
$dest = (Resolve-Path 'outputs/baseline_preflight').Path
$packages = (Resolve-Path 'work/audit_py312').Path
$reader = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
$torchReader = 'D:\python9\python.exe'
$env:PYTHONIOENCODING = 'utf-8'

& $reader -B -X utf8 "$dest/reproduce/audit.py" --project $project --out $dest --packages $packages *> "$dest/logs/audit.log"
if ($LASTEXITCODE) { throw "audit.py failed, see logs/audit.log" }
& $torchReader -B -X utf8 "$dest/reproduce/replay_lstm.py" --project $project --out $dest *> "$dest/logs/lstm.log"
if ($LASTEXITCODE) { throw "replay_lstm.py failed, see logs/lstm.log" }
& $reader -B -X utf8 "$dest/reproduce/index_outputs.py" --project $project --out $dest --packages $packages
if ($LASTEXITCODE) { throw "index_outputs.py failed" }
```

## 本机离线依赖

本端审计使用已有本机软件与本地 pip 缓存，原工程不需要安装依赖。需要重建本端阅读环境时，以下命令按包版本及 CPython ABI 从本机 wheel 缓存提取，并复制已有 PyYAML 的纯 Python 部分。

```powershell
& 'D:\python9\python.exe' -B 'outputs/baseline_preflight/reproduce/prepare_offline.py' --target 'work/audit_py312' --pip-cache "$env:LOCALAPPDATA/pip/cache/http-v2" --yaml-package 'D:/python/Lib/site-packages/yaml'
```

数据与树模型回放的实测版本见 `logs/audit_run.json`，LSTM 环境见 `logs/lstm_replay.json`。CPython 3.12.14 自带 pandas 3.0.1，项目提供 PyArrow 22.0.0 和 LightGBM 4.6.0。本机缓存补入 NumPy 2.0.0、SciPy 1.14.0、scikit-learn 1.5.1、joblib 1.4.2、threadpoolctl 3.5.0。LSTM 单独使用已装的 CPU PyTorch 2.7.0，读取同一项目模型类、权重与数据。已安装全部所需包的兼容环境可省略 `--packages`；这只适用于复查脚本。正式训练的历史版本清单见报告及共享工程的 `outputs/imputation/run_config.json`、`outputs/baselines/smoke/run_config.json`。

## 验证范围和运行记录

- 第一条命令执行共享的阶段一测试、阶段二正式插补与 E1 两项回读测试、阶段三四项测试，共七项。另验两条缓存链、确定性掩码、smoke 的 14 组指标；对非 LSTM 预测与 OOF 基础模型做真实推理。已有清洗、插补拟合、特征生产及训练入口都未调用。折回放与未来扰动测试仅在内存重建所需小窗。
- 第二条命令加载两个 LSTM 最佳检查点，按已有验证样本位置和目标 scaler 逆变换，复核原尺度预测及最佳验证 MSE。两条命令分别记录 Python 内部测得的审计/预测耗时；历史训练时间只引用共享日志。
- 第三条命令重新读取所有留存表，复核 194 个共享源文件、文档及所引权重，对已完成的 manifest 项核对内容哈希。完整哈希保存在 `source_files_sha256.csv`、`hash_checks.csv`、`delivery_files.csv`。后者列本端交付目录中除自身以外的文件。共享清单排除 Git、二进制依赖和字节码缓存。统计与聚合表由 `scripts/retention_source.py` 等共享函数生成；其原始字段解释见补充任务书及本端字段字典。
- 任何比较失败都会导致脚本非零退出。环境探测时出现的两个可恢复错误及跨版本警告列在 `logs/failures.csv`。所有 smoke 和审计输出均与 formal 分区分开；本轮没有正式 E2 运行命令。

### 复查当前交付文件

```powershell
$dest = (Resolve-Path 'outputs/baseline_preflight').Path
Import-Csv "$dest/delivery_files.csv" | ForEach-Object {
    $actual = (Get-FileHash -LiteralPath (Join-Path $dest $_.path) -Algorithm SHA256).Hash
    if ($actual -ne $_.sha256) { throw "Hash mismatch at $($_.path)" }
}
```

