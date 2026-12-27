"""Index the versioned 8.1 handoff without changing the sealed stage-seven files."""
from pathlib import Path
import csv as csvlib
import json

from core_formal_inputs import OUT, ROOT, csv, digest, pd, read, rel, require
import pyarrow.parquet as pq
from stage2 import save_json
from src.evaluation.retention import scores

DEST=ROOT/"outputs/stage8_core"
REPORT=ROOT/"docs/stage8_core_validation.md"
UNIT="µg/m³"
TYPES={"浓度与预测":"时间序列折线","折边界":"时间区间图","消融比较":"分组柱状图","模型差异":"变化率柱状图",
       "分组误差":"分组柱状图","固定示例窗口":"时间序列折线","实际折边界":"时间区间图","模型误差":"分组柱状图",
       "高浓度误差":"分组柱状图","训练耗时":"分组柱状图","残差修正效果":"计数柱状图","折外残差拟合":"散点图",
       "残差学习曲线":"折线图","残差特征重要性":"排序条形图","训练及早停":"双折线图","折外预报":"时间序列折线"}


def residual_statistics():
    from core_formal_inputs import VERSIONS, np
    from core_formal_models import directory
    from importlib import import_module
    measure=import_module("10_validate_core").measure
    rows=[]
    for v in [*VERSIONS,"ensemble"]:
        for a in (["A3"] if v=="mean" else ["A2","A3"]):
            src=(OUT/"predictions"/f"core_full_ensemble_{a}.csv" if v=="ensemble" else directory(v,a.lower())/"predictions.csv")
            table=pd.read_csv(src,float_precision="round_trip")
            for split,f in table.groupby("split"):
                stats={**measure(f.y_true,f.y_pred),**{"residual_"+k:x for k,x in measure(f.residual_true,f.residual_pred).items()},
                       "std_error":f.error.std(ddof=1),"mean_error":f.error.mean(),"n":len(f),
                       "improved_count":int((f.abs_error_reduction>0).sum()),"worsened_count":int((f.abs_error_reduction<0).sum()),
                       "unchanged_count":int((f.abs_error_reduction==0).sum())}
                if v!="ensemble":
                    original=pd.read_csv(src.with_name("residual_summary.csv")).set_index("split").loc[split]
                    np.testing.assert_allclose([original[k] for k in stats],list(stats.values()),atol=1e-10,rtol=0)
                rows.append(dict(imputation_id=v,model_variant=a,split=split,**stats))
    csv(DEST/"residual_summary.csv",pd.DataFrame(rows))


def layout(path):
    if path.suffix==".csv":
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader=csvlib.reader(f)
            cols=next(reader)
            if path.parent==ROOT/"data/raw":
                return [f"csv_column_{i}" for i in range(1,len(cols)+1)],1+sum(1 for _ in reader)
            return cols,sum(1 for _ in reader)
    if path.suffix==".parquet":
        p=pq.ParquetFile(path)
        return p.schema_arrow.names,p.metadata.num_rows
    return [],None


def generate():
    audit=read(DEST/"audit.json")
    cfg=audit["config_id"]
    vdir=ROOT/"outputs/visualization_data"
    seal=read(OUT/"delivery.json")
    require(cfg==seal["config_id"],"Inconsistent delivery identity")
    residual_statistics()
    shared=read(OUT/"preparation/shared_sha256.json")
    frozen=read(OUT/"preparation/freeze.json")
    paths={}
    def include(path,role):
        paths[rel(path) if isinstance(path,Path) else path]=role
    for path in shared: include(path,"共享输入及其生产依据")
    for path in frozen["source"]: include(path,"冻结训练与评价源码")
    for path in seal["files"]: include(path,"阶段七正式证据")
    for path in [OUT/"delivery.json",OUT/"progress.csv",OUT/"partner_verification.json",*sorted((OUT/"supervision").glob("*.json")),
                 *sorted((OUT/"supervision").glob("*.log")),*(OUT/"tasks").glob("*/*/state.json"),*(OUT/"tasks").glob("*/*/run.log")]:
        include(path,"本端执行、核验与交付凭据")
    for path in [vdir/"field_dictionary.json",vdir/"audit_report.md",*sorted((vdir/"data").glob("*")),
                 *sorted((vdir/"features").glob("*")),ROOT/"docs/stage7_core.md",ROOT/"scripts/supervise_core_formal.py",
                 ROOT/"scripts/10_validate_core.py",Path(__file__).resolve(),REPORT,*sorted((ROOT/"tests").glob("test_stage[567]*.py"))]:
        include(path,"关联字典、审计或复现说明")
    for path in sorted(DEST.iterdir()):
        if path.is_file() and path.name not in ("manifest.csv","chart_catalog.csv","handoff.json","field_schema.json"):
            include(path,"阶段8.1独立核验与结果表")
    old=pd.read_csv(OUT/"manifest.csv").set_index("file_path")
    require(old.index.is_unique and set(old.index)<=paths.keys(),"Original manifest keys")
    for p in old.field_description_path.dropna().unique(): require((ROOT/p).is_file(),p)
    schema={}; rows=[]
    for p,role in sorted(paths.items()):
        file=ROOT/p
        sha=digest(file)
        for ref in (shared,frozen["source"],seal["files"]):
            if p in ref: require(sha==ref[p],"Hash changed: "+p)
        cols,n=layout(file)
        schema[p]=cols
        source=old.loc[p] if p in old.index else None
        if source is not None:
            require(source.file_sha256==sha,p)
            if pd.notna(source.row_count): require(int(source.row_count)==n,"Row count: "+p)
        rows.append(dict(file_path=p,role=role,purpose=source.purpose if source is not None else file.stem,
            size_bytes=file.stat().st_size,row_count=n,file_sha256=sha,status="completed",shared_id=audit["shared_id"],
            formal_config_id=cfg,source_generator=source.generator if source is not None else role,
            field_schema="outputs/stage8_core/field_schema.json",field_description_path=rel(REPORT)))
    save_json(DEST/"field_schema.json",dict(columns_by_project_path=schema,description=rel(REPORT),
             measurement_units=read(vdir/"field_dictionary.json")["units"],feature_definitions=rel(vdir/"features/feature_dictionary.csv")))
    cat=pd.read_csv(OUT/"chart_catalog.csv").to_dict("records")
    for c in cat:
        c["chart_type"]=TYPES[c["title"]]
        name=Path(c["data_file"]).name
        if "ensemble" in name:
            c["aggregation"]="同一时刻五套成员最终预测的算术均值；按 split 作图"
        elif name=="epoch_history.parquet":
            c["aggregation"]="每折或最终模型各画一条曲线；训练损失按样本加权，验证为整段 MSE"
        elif name=="tree_importance.csv":
            c["aggregation"]="按版本、模型和 importance_type 分面；gain 与 split 单独排序"
        elif name=="residual_training_features.parquet":
            c["aggregation"]="每个 OOF 时刻一行；残差估计为 LightGBM 训练内拟合"
        elif name.endswith("metrics.csv") or name in ("peak_diagnostics.csv","error_groups.csv"):
            c["aggregation"]="按模型、版本和 split 筛选已计算指标；保留样本数"
        else:
            c["aggregation"]="按表中既有样本、统计组或迭代顺序作图；单套与集成分面"
    def chart(title,file,x,y,unit,kind,aggregation):
        path=rel(file)
        cat.append(dict(chart_id=digest_string(title+path),title=title,data_file=path,filters="按版本、model_variant 和 split 筛选适用列",
            x=x,y=y,unit=unit,chart_type=kind,aggregation=aggregation,ppt_use=title,priority="核心",limitation="限本端实验；测试集仅供事后评价"))
    for path in [*(OUT/"tasks").glob("*/a[23]/predictions.csv"),*(OUT/"predictions").glob("*_A[23].csv")]:
        chart("实际残差与预测残差",path,"residual_true","residual_pred",UNIT,"散点图","每时刻一个点；绘制 y=x 参考线")
        chart("融合前后浓度",path,"timestamp","y_true,y_pred_base_raw,y_pred",UNIT,"时间序列折线","基础线为原始输出；评价前基础、融合均采用各自非负输出")
        chart("逐时误差改善",path,"timestamp","abs_error_reduction",UNIT,"有符号柱状图","原绝对误差减修正后绝对误差，保留负值")
    for name,title,x,y,u,kind,agg in [
            ("mice_hourly_spread.parquet","成员预测离散","timestamp","minimum,mean,maximum",UNIT,"折线与范围带","相同时间戳五成员，范围带表示 min–max"),
            ("mice_metric_spread.csv","五套指标离散","model_variant","member_mean,sample_sd","见 metric，R² 无量纲","带误差棒点图","同 split、同指标五成员样本标准差，ddof=1"),
            ("changes_vs_informer.csv","相对独立模型的变化","imputation_id","mae_change_pct,rmse_change_pct","%","分组柱状图","(修正−基础)/基础×100；负值表示误差下降"),
            ("residual_error_changes.csv","改善与恶化计数","imputation_id","improved,worsened,unchanged","小时","分组柱状图","每个有效时刻计数一次"),
            ("model_timing.csv","训练轮数与最佳轮","imputation_id","actual_epochs,best_epoch","epoch","分组柱状图","最终与各折分别展示，树模型无 epoch")]:
        chart(title,DEST/name,x,y,u,kind,agg)
    charts=pd.DataFrame(cat)
    require(charts.chart_id.is_unique,"Chart id collision")
    for c in cat:
        cols=schema[c["data_file"]]
        require(set((c["x"]+","+c["y"]).split(","))<=set(cols),f"Chart axes: {c['data_file']} {c['x']} {c['y']}")
    csv(DEST/"chart_catalog.csv",charts)
    for name in ("field_schema.json","chart_catalog.csv"):
        p=DEST/name
        rows.append(dict(file_path=rel(p),role="阶段8.1索引",purpose=p.stem,size_bytes=p.stat().st_size,row_count=layout(p)[1],
                    file_sha256=digest(p),status="completed",formal_config_id=cfg,shared_id=audit["shared_id"],
                    field_description_path=rel(REPORT),source_generator=rel(Path(__file__).resolve())))
    df=pd.DataFrame(rows)
    csv(DEST/"manifest.csv",df)
    inventory=dict(zip(df.file_path,df.file_sha256))
    inventory[rel(DEST/"manifest.csv")]=digest(DEST/"manifest.csv")
    save_json(DEST/"handoff.json",dict(scope="stage8.1 core",config_id=cfg,shared_id=audit["shared_id"],
        partner_status=read(OUT/"partner_verification.json")["status"],merge_keys=["experiment_id","imputation_id","split","timestamp"],
        path_base="project root",files=inventory))
    print("Verified handoff files:",len(inventory),"chart entries:",len(cat))


def digest_string(s):
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()[:16]


if __name__=="__main__":
    generate()
