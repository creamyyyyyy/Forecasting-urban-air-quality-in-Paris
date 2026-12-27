"""Read-only stage 1–4 audit. Publish only new analysis files; never call fit or transform."""
import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

from stage2 import ROOT, digest, pd, np, threadpool_limits
import pyarrow.parquet as pq
from retention_source import data_tables, feature_tables, imputation_tables
from retention_baselines import baseline_tables
from retention_catalog import CHARTS, PENDING, UNAVAILABLE


OUT=ROOT/"outputs/visualization_data"
PREFIX=OUT.relative_to(ROOT).as_posix()+"/"
SCHEMA=PREFIX+"field_dictionary.json"
SCRIPT="scripts/audit_visualization.py"
KEYS="run_id experiment_id model_name imputation_method imputation_id seed imputation_seed split fold_id config_id".split()
LABELS={Path(p).stem:title for title,p,*_ in CHARTS}
LABELS.update(imputed_cells="实际插补位置明细",fit_log="拟合范围、迭代数及耗时口径",feature_dictionary="输入变量、窗口与缩放定义",
              cell_ensemble="逐单元五套插补及样本标准差",fold_metrics="Stacking 基础模型折外误差",
              group_thresholds="训练历史冻结阈值",comparison_deltas="smoke 两种插补的配对变化",
              manifest="产物路径与哈希",hyperparameters="实际运行配置",observed_mask="发布观测有效标记",
              tree="原尺度树特征矩阵",sequence="缩放测量窗口与真实目标",sequence_context="历史及目标日历、历史缺失标记",
              samples="统一有效标签时间与窗口",run_config="运行参数和数据版本",summary="阶段产物摘要")


def json_read(path):
    return json.loads(path.read_bytes())


def file_info(path):
    ext=path.suffix
    if ext==".parquet":
        p=pq.ParquetFile(path)
        return p.metadata.num_rows,p.schema_arrow.names
    if ext==".csv":
        with path.open(encoding="utf-8-sig",newline="") as f:
            r=csv.reader(f)
            first=next(r)
            raw=path.name in {"Raw_DATA.csv","Processed _DATA.csv"}
            return sum(1 for _ in r)+int(raw),([f"column_{i+1}" for i in range(len(first))] if raw else first)
    if ext==".npz":
        with np.load(path) as z:
            shapes={n:list(z[n].shape) for n in z.files}
        return next(iter(shapes.values()))[0],shapes
    if ext==".json":
        obj=json_read(path)
        return None,list(obj) if isinstance(obj,dict) else []
    return None,[]


def originals():
    folders=["data/raw","data/processed","configs","outputs/data_audit","outputs/imputation","outputs/features","outputs/baselines/smoke"]
    return {p.relative_to(ROOT).as_posix():digest(p) for folder in folders for p in sorted((ROOT/folder).rglob("*")) if p.is_file()}


class Audit:
    root=ROOT
    hash=staticmethod(digest)
    def __init__(self,tmp):
        self.tmp=tmp
        self.entries=[]
        self.dictionary={}
        self.frame=pd.read_csv(ROOT/"data/processed/hourly_cleaned.csv",index_col="timestamp",parse_dates=True)
        cfg=self.json("outputs/imputation/run_config.json")
        self.cols,self.seeds=cfg["columns"],cfg["seeds"]
        self.units=pd.read_csv(ROOT/"outputs/data_audit/column_description.csv").set_index("field").unit_or_format.to_dict()
        self.version=digest(ROOT/"data/raw/Raw_DATA.csv")
        self.core_hash=digest(ROOT/"configs/core.yaml")
        self.snapshot=originals()

    def json(self,p):
        return json_read(ROOT/p)

    def entry(self,path,purpose,category,status,mode,stage,producer,reason="",sha=None,rows=None):
        self.entries.append(dict(file_path=path,purpose=purpose,field_description_path=SCHEMA,row_count=rows,
              generator=producer,experiment=stage,mode=mode,classification=category,status=status,reason=reason,
              data_version="Zenodo 17167030 v1",raw_sha256=self.version,file_sha256=sha))

    def index_sources(self):
        active={self.json("outputs/features"+s+"/summary.json")["stage2_key"] for s in ("","/smoke")}
        for rel,sha in self.snapshot.items():
            p=ROOT/rel
            area=rel.split("/")[1]
            stage={"imputation":2,"features":3,"baselines":4}.get(area,1)
            producer={1:"scripts/01_inspect_data.py",2:"scripts/02_preprocess_data.py",3:"scripts/04_build_features.py",
                      4:"scripts/05_train_baselines.py"}[stage]
            if rel.startswith("data/raw/"): producer="Zenodo 17167030 v1"
            if rel.startswith("configs/"): producer="封板项目配置"
            if stage==2 and ("imputation_" in p.name or p.name.startswith(("mask_","e1."))): producer="scripts/03_evaluate_imputation.py"
            archived="checkpoints" in p.parts and p.parent.name not in active
            rows,cols=file_info(p)
            self.dictionary[rel]=dict(fields=cols,primary_key=None)
            reason="早期实现缓存；当前分析仅使用 feature summary 引用的 stage2_key。" if archived else "保留原文件；按路径直接引用。"
            self.entry(rel,LABELS.get(p.stem,p.stem),"直接复用","completed","smoke" if "smoke" in p.parts else "full",
                       f"stage{stage}",producer,reason,sha,rows)
        # Verify the active fitting and stage-three/four hashes before loading any estimators.
        for sub in ("","/smoke"):
            base=ROOT/("outputs/imputation"+sub)
            feat=ROOT/("outputs/features"+sub)
            info=json_read(feat/"summary.json")
            for name in info["versions"]:
                folder=base/"checkpoints"/info["stage2_key"]
                for file,sha in json_read(folder/(name+".json"))["files"].items():
                    assert digest((folder if file.endswith(".joblib") else base)/file)==sha
                for file,sha in json_read(feat/name/"manifest.json")["outputs"].items():
                    assert digest(feat/name/file)==sha
        for p in (ROOT/"outputs/baselines/smoke").rglob("manifest.json"):
            for file,sha in json_read(p)["files"].items():
                assert digest(p.parent/file)==sha

    def write(self,name,data,pk):
        f=pd.DataFrame(data).reset_index(drop=True)
        area=name.split("/")[0]
        stage={"data":1,"imputation":2,"features":3}.get(area,4)
        if "mode" not in f: f["mode"]="full" if stage<4 else "smoke"
        if "run_id" not in f: f["run_id"]="stage"+str(stage)+"_"+f["mode"]
        if "experiment_id" not in f: f["experiment_id"]=("E1" if stage==2 and "scenario_id" in f else f.run_id)
        if "config_id" not in f:
            if stage==4 and "imputation_id" in f:
                f["config_id"]=f.imputation_id.map({n:self.json(f"outputs/baselines/smoke/{n}/manifest.json")["key"] for n in ["mean","mice_01"]})
            elif stage in (2,3):
                info=self.json("outputs/features/summary.json")
                f["config_id"]=info["stage2_key" if stage==2 else "feature_key"]
            else: f["config_id"]=self.core_hash
        for k in KEYS:
            if k not in f: f[k]=None
        if "timestamp" in f and "forecast_origin" not in f: f["forecast_origin"]=pd.NaT
        fields=pk.split()
        if f.empty or f.duplicated(fields).any(): raise ValueError(f"Empty table or duplicate primary key in {name}: {pk}")
        p=self.tmp/name
        p.parent.mkdir(parents=True,exist_ok=True)
        if p.suffix==".parquet": f.to_parquet(p,index=False)
        else: f.to_csv(p,index=False)
        rows,cols=file_info(p)
        assert rows==len(f)
        self.dictionary[PREFIX+name]=dict(fields=cols,primary_key=fields,types=f.dtypes.astype(str).to_dict())
        inferred=name=="training/tree_history.csv"
        self.entry(PREFIX+name,LABELS.get(p.stem,p.stem),"加载模型推理" if inferred else "计算或提取","completed",
                   ",".join(sorted(f["mode"].dropna().unique())),f"stage{stage}",
                   SCRIPT+" + scripts/"+("retention_baselines.py" if stage==4 else "retention_source.py"),
                   "验证分步预测来自保存的检查点；训练分数来源见 source。" if inferred else "从本清单列出的前四阶段原件派生。",
                   digest(p),rows)

    def finish(self,elapsed):
        for entries,status,kind in [(PENDING,"pending","后续计划"),(UNAVAILABLE,"unavailable","历史不可恢复")]:
            for path,note in entries.items():
                self.entry(PREFIX+path,Path(path).stem,kind,status,"full" if status=="pending" else "historical",
                           "future" if status=="pending" else "stage1-4",None,note)
        self.entry(PREFIX+"training/rf_epoch_loss","RF epoch loss","不适用","not_applicable","smoke","stage4",None,"RF 无神经网络 epoch loss，使用森林深度表。")
        charts=[]
        for i,(title,path,filt,x,y,unit,agg,use,note) in enumerate(CHARTS,1):
            charts.append(dict(chart_id=f"C{i:02}",title=title,data_file=path,filter=filt,x=x,y=y,unit=unit,
                               aggregation=agg,ppt_use=use,priority="P1" if i<26 else "P2",limitations=note,
                               status="pending" if path in PENDING else "completed"))
        pd.DataFrame(charts).to_csv(self.tmp/"chart_catalog.csv",index=False)
        dictionary=dict(time_basis="统一源小时标签，实际 UTC 偏移未知。forecast_origin 仅对预测有意义。",
            units=self.units,keys=dict(run_id="运行范围标识，与 config_id 联用",experiment_id="实验标识",
            seed="模型种子",imputation_seed="插补种子；Mean 无种子",fold_id="训练集内部折号；非折留空",
            split="目标/观测时间所属区间",config_id="阶段配置或检查点键",mode="full 为全范围阶段数据；smoke 为小样本验证"),
            conventions=dict(missing="缺失统计基于可见发布值及小时补齐。自然缺失无真值。",
            imputation="original_value 为插补时的可见输入，遮蔽后为空；人工真值仅在评价用 mask_details。std 为五套样本标准差。",
            features="完整字段及单位见 features/feature_dictionary.csv；深度输入和目标分别由训练期 MinMaxScaler 缩放；时间编码 month/12。",
            correlation="lag k 关联训练集 x(t−k) 与真实 PM2.5(t)；成对删除缺失。",
            errors="预测、指标均在原尺度。error=y_true−max(0,y_pred_raw)，squared_error=error²；R² 常数目标留空。",
            durations="pipeline_sec 包含拟合、转换、写入等；runtime_sec 单项未记录时留空。",
            inference="tree_history 的 MSE 为原始预测相对真实观测的均方误差，不裁剪；OOF 列只用于验证诊断。",
            primary_keys="派生表给出唯一键；原始宽表沿用 timestamp，样本数组行序与同版本 samples.parquet 一致。"),
            tables=self.dictionary)
        (self.tmp/"field_dictionary.json").write_text(json.dumps(dictionary,ensure_ascii=False,indent=2),encoding="utf-8")
        report(self,elapsed)
        for name in ["README.md","audit_report.md","field_dictionary.json","chart_catalog.csv"]:
            p=self.tmp/name
            self.entry(PREFIX+name,{"README.md":"使用说明","audit_report.md":"审计报告","field_dictionary.json":"字段字典",
                       "chart_catalog.csv":"图表目录"}[name],"计算或提取","completed","mixed","audit",SCRIPT,
                       "本次审计交付",digest(p),len(charts) if name.endswith(".csv") else None)
        table=pd.DataFrame(self.entries)
        assert not table.file_path.duplicated().any()
        table.to_csv(self.tmp/"manifest.csv",index=False)


def report(a,elapsed):
    d=a.tmp
    count=lambda p:file_info(d/p)[0]
    text=f"""# 前四阶段可视化数据留存总审计报告

审计覆盖 Zenodo v1、阶段一审计及清洗、阶段二正式 E1、阶段三特征，以及阶段四两套插补下的七个 smoke 基线。阶段五独立清单位于 outputs/informer/smoke/mice_01 下，未计入本报告。审计对 {len(a.snapshot)} 个既有文件取得 SHA256；提交前逐项复查一致。读取、提取、逐树推理及数据表回读实耗 {elapsed:.2f} 秒（不含文档发布与末次校验）。

| 类别 | 本次结论 |
|---|---|
| 已留存可复用 | 原始和清洗小时表、发布观测掩码、六套正式插补、E1 逐点预测、版本化样本/缩放器、smoke 权重、逐轮日志、预测及三折 OOF 均按原路径索引。旧插补缓存标注为历史版本。 |
| 可计算或提取 | 导出分划分统计、训练期相关与周期统计、{count("imputation/mask_details.parquet")} 个验证遮蔽位置、{count("imputation/cell_ensemble.parquet")} 组五套插补分布、{count("features/window_examples.parquet")} 行窗口示例，以及树原生重要性。 |
| 加载已有模型可恢复 | 对已有最终 GBM 用 staged_predict，对独立和元 LightGBM 累加每棵树的预测，恢复可核验的迭代 MSE。末轮与已存验证预测一致。折内 GBM 提取 train_score_ 和末轮 OOF 误差；其中间折外误差留空，未重跑折内插补以重建输入。 |
| 未记录的历史过程 | 逐步梯度与权重轨迹、MICE 每轮单元抽样、独立拟合和逐变量 E1 耗时、基线墙钟起止均缺原始记录；发布前自然缺失真值未知。可取得的计时保留原口径，未用文件时间或 0 回填。 |

## 验收记录

- 小时数据 8760 行，PM2.5 有效发布观测 8569 个。变量相关与 lag 1–168 统计仅用训练历史。逐单元核对插补数据的原始观测，按遮蔽位置复算五套均值及 210 条 E1 指标。
- 每个正式插补版本选训练、验证、测试各自最早的有效样本，回取其 24 小时历史。人工缺失例取各场景第一个被遮蔽的 PM2.5 点附近窗口。
- 复算 {count("evaluation/model_metrics.csv")} 条 smoke 验证指标，{count("evaluation/all_predictions.parquet")} 行验证预测均匹配真实标签和预测起点。核对 {count("oof/fold_boundaries.csv")} 个版本/折的截止时间与 OOF 标签，折外明细按 RF 和 GBM 分开。LSTM 最佳轮次与保存的 checkpoint 一致。两套 LSTM 均使用固定学习率。
- 浓度分位阈值取对应 smoke 训练历史；小于 30 个观测的分组单独标记。Mean→MICE_01 的变化仅为 smoke 配对描述。正式五套 MICE 预测汇总、A1/A2/A3、混合模型残差加法与裁剪待相应阶段实际运行后验收。

## 后续交接

正式训练时在训练循环内保存开始/结束时间、每轮样本加权损失、学习率、最佳轮与早停计数；提升树按实际回调留存。OOF 按折保存预处理截止、内部验证段、同折特征及基础预测。残差模型保存残差方向、截断前后融合、改善和恶化样本；正式评价按共同测试时间、先逐点合并五套预测再计算误差。共享接口见 src/evaluation/retention.py。按 manifest 的 pending 项补录。无需为补全历史而重训。

可直接绘制全年观测、缺失段、周期与滞后、E1 分组误差及五套分散程度、24 小时窗口、LSTM 双损失曲线、Stacking OOF、验证误差分组、树重要性。图表目录给出筛选、单位及解释限制。
"""
    (d/"audit_report.md").write_text(text,encoding="utf-8")
    (d/"README.md").write_text("""# 前四阶段可视化留存

[审计报告](audit_report.md) · [总清单](manifest.csv) · [字段字典](field_dictionary.json) · [图表目录](chart_catalog.csv)

manifest 的 file_path 和字段说明路径相对于项目根目录，图表目录相对于本目录。completed 可读取，pending 记录未来交付，unavailable 表示历史无法复原，not_applicable 表示任务本身不产生该量。未知值用空值。JSON、模型及文档没有统一行数。第五阶段独立使用 runs 子目录，保留原清单。hourly_observations 直接关联 data/processed/hourly_cleaned.csv、observed_mask.csv 与 data/raw/Raw_DATA.csv（一基 csv_row）；csv_row 为空表示补齐小时。training/hyperparameters 直接使用 outputs/baselines/smoke/run_config.json。正式数据、smoke 模型与未来计划请按 mode、status 和 experiment 筛选。

在项目根目录使用 PowerShell 核验。首次生成调用相同入口并去掉 --verify。入口仅使用已保存的产物。

```powershell
$env:PM25_TORCH_SITE='D:/torchvenv/Lib/site-packages'
python -B scripts/audit_visualization.py --verify
```
""",encoding="utf-8")


def verify():
    m=pd.read_csv(OUT/"manifest.csv",keep_default_na=False)
    assert m.file_path.is_unique
    for r in m.itertuples():
        if r.status=="completed":
            p=ROOT/r.file_path
            if not p.is_file() or digest(p)!=r.file_sha256: raise ValueError(r.file_path)
            if r.row_count!="": assert file_info(p)[0]==int(float(r.row_count)),r.file_path
        else:
            assert r.reason and r.row_count=="" and r.file_sha256==""
    for r in pd.read_csv(OUT/"chart_catalog.csv").itertuples():
        if r.status=="completed": assert (OUT/r.data_file).is_file(), r.data_file
    schemas=json_read(OUT/"field_dictionary.json")["tables"]
    for name,schema in schemas.items():
        key=schema["primary_key"]
        if key:
            p=ROOT/name
            frame=pd.read_parquet(p,columns=key) if p.suffix==".parquet" else pd.read_csv(p,usecols=key)
            assert not frame.duplicated(key).any(),name
    summary=pd.read_csv(OUT/"data/variable_summary.csv").set_index(["variable","split"])
    gaps=pd.read_csv(OUT/"data/missing_intervals.csv").groupby(["variable","split"]).length_hours.sum()
    np.testing.assert_array_equal(summary.missing_count,gaps.reindex(summary.index,fill_value=0))
    cells=pd.read_parquet(OUT/"imputation/imputed_cells.parquet")
    idx=["scenario_id","timestamp","variable"]
    wide=cells[cells.method=="MICE"].pivot(index=idx,columns="imputation_id",values="imputed_value")
    ensemble=pd.read_parquet(OUT/"imputation/cell_ensemble.parquet").set_index(idx).loc[wide.index]
    assert len(wide.columns)==5 and wide.notna().all().all()
    np.testing.assert_allclose(wide.mean(axis=1),ensemble["mean"])
    mask=pd.read_parquet(OUT/"imputation/mask_details.parquet").set_index(idx)
    assert mask.index.is_unique and mask.true_value.notna().all()
    assert mask.index.difference(wide[wide.index.get_level_values("scenario_id")!="natural"].index).empty
    assert cells.original_value.isna().all()
    oof=pd.read_parquet(OUT/"oof/predictions.parquet")
    np.testing.assert_allclose(oof.residual_true,oof.y_true-oof.y_pred_base_raw)
    bounds=pd.read_csv(OUT/"oof/fold_boundaries.csv",parse_dates=["preprocessor_fit_cutoff"])
    checked=oof.merge(bounds[["imputation_id","fold_id","preprocessor_fit_cutoff"]],on=["imputation_id","fold_id"],validate="many_to_one")
    assert len(checked)==len(oof) and (checked.preprocessor_fit_cutoff<checked.timestamp).all()
    p=pd.read_parquet(OUT/"evaluation/all_predictions.parquet")
    np.testing.assert_allclose(p.squared_error,(p.y_true-p.y_pred_raw.clip(lower=0))**2)
    metrics=pd.read_csv(OUT/"evaluation/model_metrics.csv").set_index("experiment_id")
    np.testing.assert_allclose(np.sqrt(p.groupby("experiment_id").squared_error.mean()),metrics.sort_index().rmse)
    print("Verified",len(m),"manifest records;",m.status.value_counts().to_dict())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.verify or (OUT/"manifest.csv").exists():
        verify()
        return
    OUT.mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    with tempfile.TemporaryDirectory(dir=OUT) as tmp, threadpool_limits(limits=4):
        a=Audit(Path(tmp))
        a.index_sources()
        data_tables(a)
        imputation_tables(a)
        feature_tables(a)
        baseline_tables(a)
        a.finish(perf_counter()-start)
        if originals()!=a.snapshot: raise RuntimeError("Upstream files changed during audit; retry on a stable snapshot")
        paths=sorted((p for p in a.tmp.rglob("*") if p.is_file()),key=lambda p:p.name=="manifest.csv")
        for p in paths:
            dest=OUT/p.relative_to(a.tmp)
            if dest.exists() and digest(dest)!=digest(p): raise FileExistsError(dest)
        for p in paths:
            dest=OUT/p.relative_to(a.tmp)
            dest.parent.mkdir(exist_ok=True,parents=True)
            if not dest.exists(): os.link(p,dest)
    verify()


if __name__=="__main__":
    main()
