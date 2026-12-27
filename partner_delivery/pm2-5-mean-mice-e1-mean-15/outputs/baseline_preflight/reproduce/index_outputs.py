"""Read back exported data, build the visualization index and delivery checksums."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

p=argparse.ArgumentParser()
p.add_argument("--project",required=True,type=Path)
p.add_argument("--out",required=True,type=Path)
p.add_argument("--packages",type=Path)
a=p.parse_args()
root,out=a.project.resolve(),a.out.resolve()
assert root != out and root not in out.parents
if a.packages:
    sys.path.insert(0,str(a.packages))
sys.path.insert(0,str(root/".stage2-deps"/f"cp{sys.version_info.major}{sys.version_info.minor}"))
import pandas as pd
import pyarrow.parquet as pq

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def write(path,rows):
    pd.DataFrame(rows).to_csv(path,index=False,encoding="utf-8")

v=out/"visualization_data"
descriptions={
    "data/variable_summary.csv":"按划分汇总源尺度分布",
    "data/missing_intervals.csv":"清洗后连续缺失段及原因",
    "data/correlation.csv":"训练期各测量变量的成对相关",
    "data/periodic_summary.csv":"训练期小时、星期和月份分组",
    "data/cleaning_examples.csv":"按清洗原因固定取首例",
    "data/split_boundaries.csv":"按目标小时划分的时间边界",
    "imputation/cell_ensemble.parquet":"各实际或人工缺失位置的五套 MICE 及样本标准差",
    "imputation/imputed_cells.parquet":"各版本自然缺失和 E1 人工遮蔽位置的插补记录",
    "imputation/examples.csv":"各场景首个被遮蔽 PM2.5 时刻及相邻小时",
    "imputation/mask_details.parquet":"人工遮蔽位置、独立评价真值与连续段编号",
    "imputation/metrics.csv":"验证集 E1 各变量、方法和版本的误差",
    "imputation/fit_log.csv":"现存插补器的拟合范围、随机种子与实际迭代数",
    "features/feature_dictionary.csv":"树模型及 LSTM 每项输入的来源、定义和尺度",
    "features/lag_correlation.csv":"训练期滞后测量值与当前 PM2.5 的相关",
    "features/tabular_examples.csv":"每个划分第一条有效样本的 306 维树特征，含六版",
    "features/window_examples.parquet":"对应样本逐小时的 24 步历史及独立标签",
    "training/epoch_history.csv":"既有 LSTM 的逐轮训练、验证 MSE、早停与耗时",
    "training/run_summary.csv":"最终基线和 Stacking 各折基础模型的训练记录",
    "training/tree_history.csv":"从既有 GBM 读取的训练平方误差",
    "training/hyperparameters.json":"共享 smoke 的有效配置、依赖与设备",
    "interpretability/tree_importance.csv":"RF/GBM 原生杂质重要性、LightGBM 与 Stacking 元模型 gain/split",
    "oof/fold_boundaries.csv":"Stacking 折训练、预测范围及预处理拟合截止",
    "oof/predictions.parquet":"Stacking 折外 RF/GBM 逐点预测与有符号误差",
    "oof/fold_metrics.csv":"按数据版、时间折、基础模型复算的折外指标",
    "evaluation/model_metrics.csv":"七种基线在两个 smoke 数据版本的验证指标与原始计时",
    "evaluation/all_predictions.parquet":"七种基线 smoke 验证集逐点预测、真值与误差",
}
charts=[
    ("C01","逐小时 PM2.5","shared:data/processed/hourly_cleaned.csv","原始有效 y_true","timestamp","y_true","µg/m³","逐点，保留缺口","数据背景","原始源钟标签"),
    ("C02","数据划分与有效标签","data/split_boundaries.csv","全部 split","start/end","n_observed_targets","小时 / 个","按 split","数据设计","小时数与训练窗口数不同"),
    ("C03","缺失分布","data/missing_intervals.csv","variable=PM2_5","start","length_hours","h","保留每段","数据质量","仅可见缺失"),
    ("C04","训练期相关性","data/correlation.csv","split=train","variable_a","variable_b / pearson","无量纲","成对有效观测","数据概览","相关性不代表因果"),
    ("C05","人工遮蔽 RMSE","imputation/metrics.csv","variable=PM2_5；imputation_id=mean 或 ensemble","scenario_id","rmse","µg/m³","分别展示两种方法","E1 结果","单套插补另列"),
    ("C06","人工遮蔽曲线","imputation/examples.csv","单一 scenario_id","timestamp","true_value / mean / ensemble","µg/m³","首个遮蔽点附近","E1 示例","固定窗口可能短于 24h"),
    ("C07","插补间离散程度","imputation/cell_ensemble.parquet","variable=PM2_5；单一场景","timestamp","min / mean / max","µg/m³","同一缺失单元五套值","E1 离散程度","范围并非置信区间"),
    ("C08","24 小时输入窗口","features/window_examples.parquet","单个 sample_id 与 imputation_id","relative_hour","PM2_5","µg/m³","由早到晚","特征定义","target_value 为标签"),
    ("C09","滞后相关","features/lag_correlation.csv","variable=PM2_5；split=train","lag_hours","pearson","无量纲","按有效点对","特征背景","描述范围 1–168h"),
    ("C10","LSTM 学习曲线","training/epoch_history.csv","mode=smoke；单一版本","epoch","train_loss / val_loss","目标 MinMax 平方","每轮","训练验证","仅 smoke"),
    ("C11","Stacking 时间折","oof/fold_boundaries.csv","单一版本","fit_start 至 prediction_end","fold_id","源时钟 / 折","每折一条","OOF 设计","仅 smoke"),
    ("C12","基线验证误差","evaluation/model_metrics.csv","mode=smoke；单一指标","model_name","rmse","µg/m³","按插补版本并列","实现验证","仅 234 个验证时刻"),
    ("C13","预测与观测","evaluation/all_predictions.parquet","mode=smoke；单一版本和模型","timestamp","y_true / y_pred","µg/m³","逐点","实现验证","无正式测试结论"),
    ("C14","树特征重要性","interpretability/tree_importance.csv","单模型、版本、importance_type","importance_value","feature_name","按定义","按 rank","解释示例","不同定义不可横比"),
    ("C15","基线训练耗时","training/run_summary.csv","stage=final；同一版本","model_name","train_time_sec","秒","独立列示","计算成本","Stacking 含可复用的基础模型时间"),
]
write(v/"chart_catalog.csv",[dict(zip(["chart_id","suggested_title","data_file","filter","x","y","unit","aggregation","ppt_use","limitation"],x),priority="必做数据可绘") for x in charts])
defs=pd.read_csv(v/"features/feature_dictionary.csv").set_index("feature_name").definition.to_dict()
units=pd.read_csv(root/"outputs/data_audit/column_description.csv").set_index("field").unit_or_format.to_dict()
defs.update({k:f"清洗或插补后的 {k}（{u}），具体按所在表。" for k,u in units.items()})
defs.update({
    "run_id":"关联共享运行", "config_id":"配置或缓存文件内容的 SHA-256 标识","experiment_id":"关联实验",
    "model_name":"预测模型","imputation_method":"Mean 或 MICE","imputation_id":"mean、mice_01 至 mice_05 或 ensemble",
    "seed":"预测模型随机种子","imputation_seed":"插补器随机种子，Mean 为空","split":"训练、验证或测试所属区间",
    "fold_id":"训练集内顺序折编号，非折记录为空","mode":"full 为共享全数据阶段，smoke 为轻量运行",
    "timestamp":"源时钟的目标/测量小时","forecast_origin":"目标前一小时","y_true":"清洗后的有效源观测",
    "y_pred_raw":"裁剪前的原尺度预测","y_pred":"非负裁剪后的原尺度预测","error":"y_true 减 y_pred",
    "abs_error":"有符号误差的绝对值","squared_error":"误差平方，(µg/m³)²","is_observed":"源数据中目标有效",
    "y_pred_base":"混合模型基础预测，普通基线为空","residual_pred":"混合模型残差预测，普通基线为空",
    "residual_true":"OOF 表为 y_true 减 y_pred_base_raw；基线最终预测表中为空",
    "n":"有效样本数","n_samples":"有效样本数","mae":"绝对误差均值，各变量原单位","rmse":"均方根误差，各变量原单位",
    "r2":"1−SSE/SST，常数目标为空","mean_error":"真实减预测的均值","fit_start":"拟合区间起点，小时或监督样本范围依表而定",
    "fit_end":"拟合区间终点","n_train":"训练监督样本数","n_val":"验证样本数，折行指折外有效数",
    "train_time_sec":"共享运行训练秒数","inference_time_sec":"共享运行推理秒数","runtime_sec":"分项实测秒数，未记录留空",
    "pipeline_sec":"共享日志中的拟合、变换及写出合计耗时","original_value":"插补前输入；在缺失位置留空",
    "true_value":"人工遮蔽前的有效观测","y_pred_base_raw":"基础学习器裁剪前预测","min":"最小值","max":"最大值",
    "mean":"均值；E1 窗口表中的 mean 为均值插补版本","std":"样本标准差；cell_ensemble 表按五套计算",
    "ensemble":"五套 MICE 逐点均值","unit":"原变量或指标的单位；R² 无量纲","variable":"测量变量",
    "scenario_id":"遮蔽场景；natural 为可见自然缺失","mask_id":"由掩码哈希生成的场景标识","gap_id":"连续遮蔽段编号",
    "target_value":"原始有效目标，不属于历史输入","train_loss":"按样本数加权的训练 MSE",
    "val_loss":"验证预测与标签在缩放空间的 MSE","is_best":"当轮验证损失严格创新低",
    "importance_type":"原生杂质重要性、gain 或 split","importance_value":"对应类型的原生重要性",
    "rank":"同一模型版本和同一重要性定义内降序名次，同值同名次","relative_hour":"相对目标时刻的小时数（−24 至 −1）",
    "lookback":"协议回看小时；周周期为 168","horizon":"预测步长（小时）","preprocessor_fit_cutoff":"该折插补器拟合所用最后小时",
})
defs.update({
    "actual_iter":"共享检查点记录的实际插补迭代数","available_at_forecast_origin":"在预测发出时是否能取得此字段",
    "base_model":"Stacking 内的 RF 或 GBM 基础学习器","best_epoch":"最低验证 MSE 对应训练轮次",
    "best_epoch_so_far":"截至当前轮的最优轮次","cleaned_value":"按共享清洗规则保留的数值或源钟标签",
    "config_file":"相对于共享工程根目录的运行配置或折清单","count":"有效观测个数",
    "definition":"特征的数学计算或来源说明","device":"执行设备，当前为 CPU","early_stop_counter":"距最近严格改善的轮数",
    "end":"区间最后小时（含）","start":"区间首个小时（含）","epoch":"从 1 起计的训练轮",
    "epoch_time_sec":"该轮训练和验证的实测秒数","epochs":"实际执行轮数","feature_name":"模型输入的列名",
    "fold_config_id":"包含父配置和折边界的 SHA-256 键","group_type":"按小时、星期或月份分组",
    "group_value":"小时 0–23、星期 0–6（周一为 0）或月份 1–12",
    "imputed_value":"该版本在缺失单元得到的原尺度值","includes_preprocessing":"计时中是否包含折内预处理，未知留空",
    "input_dim":"该版树模型的输入列数","input_timestamp":"序列窗口内单个输入的源钟小时",
    "internal_val_end":"折内早停验证段末小时；树模型无需此段","internal_val_start":"折内早停验证段首小时；树模型无需此段",
    "is_artificial_mask":"是否为 E1 人工遮蔽位置","is_masked":"示例中该小时的目标变量是否被该场景遮蔽",
    "iteration":"从 1 起计的提升树迭代次数","lag_hours":"以小时计的滞后或变化量间隔",
    "learning_rate":"该轮实际使用的学习率","length_hours":"连续缺失小时数","loss_name":"损失函数名",
    "loss_scale":"计算该损失时目标所处的空间","masked_value":"遮蔽之后可见的值，遮蔽处为空",
    "max_iter":"配置允许的最大插补迭代数","median":"样本中位数","method":"Mean 或 MICE",
    "metric_name":"树训练历史的评价量","missing_count":"该划分内的缺失小时数","missing_reason":"整行缺失、源哨兵值或 E1 人工遮蔽",
    "model":"生成原生重要性的模型名称","model_file":"相对于共享根的检查点路径","models":"使用该特征的模型",
    "n_hours":"时间划分的连续小时总数","n_observed_targets":"划分内有效 PM2.5 原观测数",
    "n_oof_valid":"折预测块内有效标签数","n_pairs":"计算相关系数时两列均有效的时刻数",
    "n_parameters":"神经网络可训练标量参数个数","pearson":"成对有效观测的 Pearson 相关系数",
    "spearman":"成对有效观测的 Spearman 秩相关系数","prediction_end":"预测块最后小时（含）",
    "prediction_start":"预测块首个小时（含）","raw_value":"共享审计表中对应源单元的原码",
    "reason":"共享标记的清洗或缺失原因","sample_id":"目标小时在完整小时网格中的零基行号",
    "scale":"训练指标的物理尺度；GBM 平方误差为 (µg/m³)²","scope":"插补器适用范围，最终训练或 Stacking 折内",
    "source_variable":"衍生字段的原始测量变量或时间戳","stage":"完整 smoke 拟合或折内基础模型拟合",
    "standardized":"是否由训练期 scaler 缩放；月份固定除 12 单独说明","status":"检查点拟合状态",
    "stop_reason":"达到早停耐心轮数或最大训练轮数","target":"相关分析的当前时刻目标变量",
    "target_timestamp":"监督样本的目标小时","threads":"共享 CPU 线程上限","train_finished_at":"训练结束的实际墙钟时间，历史值缺失",
    "train_metric":"该次树迭代的原生训练指标","train_started_at":"训练开始的实际墙钟时间，历史值缺失",
    "val_end":"验证或折外有效标签的最后小时","val_metric":"该次迭代已记录的验证指标，无记录为空",
    "val_start":"验证或折外有效标签的首个小时","variable_a":"相关系数矩阵的第一个变量",
    "variable_b":"相关系数矩阵的第二个变量","variables":"拟合插补器时的原始测量列清单","window_hours":"滚动统计或序列的历史小时数",
    **{f"p{q}":f"有效观测的第 {q} 百分位数" for q in (25,75,90,95,99)}
})
manifest=[];fields=[]
raw_sha=digest(root/"data/raw/Raw_DATA.csv")
def add(path,desc,status,rows=None,hash_=None,reason="",experiment="",script="",where="delivery"):
    manifest.append(dict(path=path,location=where,purpose=desc,field_dictionary="field_dictionary.csv / README.md",
        rows=rows,generator=script,experiment=experiment,source_version="Zenodo v1",source_sha256=raw_sha,
        file_sha256=hash_,status=status,reason=reason))

for rel,desc in descriptions.items():
    path=v/rel
    if path.suffix==".json":
        json.loads(path.read_bytes()); count=None
    else:
        f=pd.read_parquet(path) if path.suffix==".parquet" else pd.read_csv(path)
        count=len(f)
        for name in f.columns:
            explanation=defs.get(name)
            if not explanation:
                if name.startswith("missing_") and name[8:] in units:
                    explanation="对应历史变量在清洗后是否缺失"
                elif name.startswith("mice_"):
                    explanation="同一单元该 MICE 套次的插补值"
                else:
                    explanation=f"{desc}的 {name} 字段；按表中列名及共享生成脚本定义"
            fields.append(dict(table=rel,field=name,dtype=str(f[name].dtype),missing_rows=int(f[name].isna().sum()),definition=explanation))
    stage=rel.split("/")[0]
    exp={"data":"共享数据审计","features":"共享特征","imputation":"E1 / 共享插补"}.get(stage,"E2 smoke")
    add(rel,desc,"completed",count,digest(path),experiment=exp,script="reproduce/audit.py"+(" + shared:scripts/retention_source.py" if stage in {"data","features","imputation"} else ""))

for rel,desc in [("data/raw/Raw_DATA.csv","小时发布原件，含原码及 124 个缺口小时的信息来源"),
    ("data/processed/hourly_cleaned.csv","小时观测与清洗结果，按 csv_row 关联原件"),
    ("data/processed/observed_mask.csv","清洗后逐变量观测掩码"),
    ("outputs/data_audit/abnormal_records.csv","按原行编号追溯异常、哨兵值和处理原因"),
    ("outputs/imputation/imputation_predictions.csv","人工遮蔽评价逐点真值、Mean、MICE 单套和五套均值"),
    ("outputs/imputation/imputation_metrics.csv","正式 E1 原始字段及原精度分项指标")]:
    path=root/rel
    with path.open(encoding="utf-8",newline="") as stream:
        rows=sum(1 for _ in csv.reader(stream))-(0 if rel.startswith("data/raw/") else 1)
    generator="scripts/03_evaluate_imputation.py" if "imputation/" in rel else ("Zenodo v1" if rel.startswith("data/raw/") else "scripts/01_inspect_data.py")
    add(rel,desc,"completed",rows,digest(path),"按路径和哈希复用",script=generator,where="shared")

for path in sorted((root/"outputs").rglob("*")):
    if path.suffix not in {".joblib",".pt"}: continue
    rel=path.relative_to(root).as_posix()
    stage="E2 smoke" if "/baselines/" in rel else ("共享特征" if "/features/" in rel else "共享插补")
    script={"E2 smoke":"05_train_baselines","共享特征":"04_build_features","共享插补":"02_preprocess_data"}[stage]
    add(rel,"模型权重或预处理器检查点","completed",hash_=digest(path),experiment=stage,
        script=f"scripts/{script}.py",where="shared",reason="复用原文件；完整性另见 source_files_sha256.csv")

for path,desc in {
    "formal/evaluation/model_metrics.csv":"本端七种模型 × Mean/MICE 汇总及各 MICE 单套的验证与测试指标",
    "formal/evaluation/all_predictions.parquet":"统一有效时刻的正式逐点预测",
    "formal/evaluation/comparison_deltas.csv":"正式 Mean→MICE 差值",
    "formal/evaluation/example_windows.csv":"按固定规则取正式测试窗口",
    "formal/evaluation/error_groups.csv":"按训练阈值及既定分组的正式误差",
    "formal/evaluation/peak_diagnostics.csv":"按训练 P90/P95 的正式诊断",
    "formal/training, oof, checkpoints, interpretability":"正式训练日志、时间折、权重和重要性"
}.items():
    add(path,desc,"pending",reason="等待人工确认；正式 E2 尚未启动",experiment="E2 formal",where="planned")
for path,reason in {
    "training/actual_wall_times":"共享日志未记录实际训练起止墙钟及各折分项耗时",
    "imputation/standalone_runtime":"E1 无分方法/变量互斥计时；原始检查点仅有整段耗时",
    "imputation/iteration_trace.parquet":"既有检查点未逐轮留存插补值",
    "training/lightgbm_eval_history":"现存 LightGBM 训练未注册评估历史；当前只恢复 GBM 已记录的训练分数"
}.items(): add(path,"历史记录缺口","unavailable",reason=reason,where="coverage")
for path in ["residual/training_features.parquet","residual/evaluation_predictions.parquet","residual/summary.csv",
             "evaluation/ablation_metrics.csv","oof/Informer","evaluation/baseline_to_hybrid_deltas"]:
    add(path,"另一协作端范围","not_applicable",reason="本端仅负责 E1 和七种基线",where="coverage")
write(v/"manifest.csv",manifest); write(v/"field_dictionary.csv",fields)

# Check the shared project against the snapshot captured before inference and export.
src=pd.read_csv(out/"source_files_sha256.csv")
for row in src.itertuples():
    assert digest(root/row.path)==row.sha256,row.path
for row in manifest:
    if row["status"]=="completed":
        path=(root if row["location"]=="shared" else v)/row["path"]
        assert digest(path)==row["file_sha256"]
        if path.suffix==".parquet": assert pq.read_metadata(path).num_rows==row["rows"]
assert len(pd.read_parquet(v/"evaluation/all_predictions.parquet"))==3276
assert len(pd.read_csv(v/"imputation/metrics.csv"))==210
assert len(json.loads((out/"logs/lstm_replay.json").read_bytes())["checkpoints"])==2
name="delivery_files.csv"
rows=[dict(path=f.relative_to(out).as_posix(),bytes=f.stat().st_size,sha256=digest(f)) for f in sorted(out.rglob("*")) if f.is_file() and f!=out/name]
write(out/name,rows)
print(f"Verified {len(src)} shared files after audit; indexed {len(manifest)} entries and {len(rows)} delivery files (index excludes itself).")
