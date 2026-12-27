# 第五阶段 · Informer 单步预测验证

本轮使用阶段三已有的 MICE 第 1 套 smoke 数据，训练 446 个真实目标、验证 234 个真实目标。模型种子与插补种子均为 42，作为两个独立字段留存。检查了 4 份原件、6 套正式与 2 套 smoke 插补及特征清单、阶段四两个版本和各折的产物摘要。共享数据通过校验。可视化公共接口已接通；前四阶段综合留存审计报告与总 manifest 尚待汇总。

## 运行与验收

在项目根目录的 PowerShell 执行。当前使用 CPython 3.12、PyTorch 2.5.1+cpu、4 个线程，使用现有 CPU 运行环境。

```powershell
$env:PM25_TORCH_SITE = 'D:/torchvenv/Lib/site-packages'
python -B scripts/06_train_informer.py --config configs/core.yaml --smoke --imputation-id mice_01
python -B -m unittest discover -s tests -p test_stage5_informer.py -v
python -B scripts/06_train_informer.py --config configs/core.yaml --smoke --imputation-id mice_01 --resume
```

首次命令训练五轮。已有完整结果时，最后一条命令只校验结果；发生中断时可从最近完整 epoch 恢复优化器、随机状态、历史日志和最佳权重。各版本按配置、源码、输入摘要独立存放。

## 输入与模型

目标时刻 s 的 encoder 使用 [s−24,s−1] 的十个缩放测量变量，decoder 使用最后 12 小时的十个测量变量，并为 s 拼接一小时全零。时间嵌入使用共享的小时、星期 sin/cos、月份和周末标记；月份除以 12。PM2.5 是零基第 7 个输入通道，输出为独立的一维真实 PM2.5 标签。测量值及真实目标分别使用阶段三的输入、目标 MinMaxScaler，逆变换使用目标 scaler。MICE 的历史辅助特征可间接依赖 s−48 的原始观测。小时标签按阶段一确认口径使用。

参数采用 32 维模型、4 个头、2 层 encoder、1 层 decoder、64 维前馈层、factor 5、dropout 0.1、batch 32、Adam 0.001、MSE。正式上限 30 轮，patience 5，本轮上限 5。推理使用 eval、no_grad 和固定的 ProbSparse 采样种子，验证过程隔离随机状态。验证最优权重按缩放空间 MSE 选择。逐小时保存原尺度的原始预测与非负截断预测，评价采用截断预测。

## 本次留存

本次运行位于 `outputs/informer/smoke/mice_01/16e6b421229d5e53/`。其中 manifest.json 记录最佳权重、续跑状态、配置、预检、运行摘要以及三张可视化表的相对路径和 SHA256。run_summary.json 记录起止时间（UTC）、设备、线程、训练及验证范围、训练/推理耗时与单位。逐轮耗时含训练及验证前向，排除输入准备、预检与文件写入。

公共接口的独立 run 分区包含 epoch_history.parquet（训练/验证 MSE、学习率、耗时、迄今最佳轮与早停计数），evaluation_predictions.parquet（目标与预测起点、真实及预测值、逐点误差、观测标记和关联键），model_metrics.parquet（原尺度验证指标）。另有 run_summary.json 中的停止原因与 early_stop_epoch；达到轮数上限时后者留空。正式或 OOF 训练需使用各自的模型、拟合历史、缩放器和 run 分区。

本次训练参数量 35,681。五轮合计 8.368 秒，第 5 轮取得最低验证 MSE 0.02112589，达到 smoke 上限。重新加载最佳权重后得到 MAE 1.954714、RMSE 2.805206 µg/m³、R² 0.301924。独立测试核对结构、权重轮次、真实标签、预测明细和指标，并验证对目标小时及以后的测量值施加扰动时当前预测保持一致。
