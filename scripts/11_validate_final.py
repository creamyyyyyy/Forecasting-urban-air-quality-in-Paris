"""Read only sealed artifacts. Run from the project root with Python 3.12."""
import hashlib
import json
import os
import sys
import tempfile
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / ".stage2-deps" / f"cp{sys.version_info.major}{sys.version_info.minor}"))
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from stage8_final_report import report

CORE = Path("outputs/core_formal")
LOCAL = Path("outputs/stage8_core")
IMP = Path("outputs/imputation")
PARTNER, = Path("partner_delivery").glob("*/outputs/e2_baselines")
PRE = PARTNER.parent / "baseline_preflight"
E1 = PRE / "visualization_data/imputation"
MICE = [f"mice_{i:02}" for i in range(1, 6)]
VERSIONS = ["mean", *MICE, "ensemble"]
METRICS = ["mae", "rmse", "r2"]
BASES = ["Persistence", "Seasonal Persistence", "Random Forest", "Gradient Boosting", "Stacking", "LightGBM", "LSTM"]
NAMES = {"RF": BASES[2], "GBM": BASES[3]}
VARIANTS = {"A1": "Informer", "A2": "Informer-LightGBM-base-only", "A3": "Informer-LightGBM"}
FINAL = Path("outputs/stage8_final")
recon, checks = [], []


def read(path):
    return pd.read_csv(path)


def obj(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


@cache
def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def same(a, b, label):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10, equal_nan=False, err_msg=str(label))


def save(name, frame):
    frame.to_csv(OUT / (name + ".csv"), index=False)


def compare(source, calculated, keys, metrics, original=None):
    old = read(source) if original is None else original
    joined = old.merge(calculated, on=keys, suffixes=("_old", "_new"), validate="one_to_one", how="outer", indicator=True)
    require(joined._merge.eq("both").all(), str(source))
    for metric in metrics:
        rows = joined[keys].copy()
        rows["source_file"] = source.as_posix()
        rows["metric"] = metric
        rows["original"] = joined[metric + "_old"]
        rows["recomputed"] = joined[metric + "_new"]
        rows["delta"] = rows.recomputed - rows.original
        same(rows.original, rows.recomputed, (source, metric))
        rows["status"] = "pass"
        recon.append(rows)


def fingerprints():
    entries = []
    for directory, filename in [(PARTNER, "delivery_files.csv"), (PRE, "delivery_files.csv")]:
        entries.extend((directory / r.path, r.sha256, filename) for r in read(directory / filename).itertuples())
    for directory, filename in [(CORE, "delivery.json"), (LOCAL, "handoff.json")]:
        entries.extend((Path(p), h, filename) for p, h in obj(directory / filename)["files"].items())
    entries.extend((Path(r.path), r.sha256, "shared") for r in read(PARTNER / "configs/source_files_sha256.csv").itertuples())
    for path, expected, origin in entries:
        actual = sha(path.as_posix())
        match = actual == expected
        docs_only = path == Path("README.md") and origin == "shared"
        checks.append(dict(source=origin, path=path.as_posix(), expected=expected, actual=actual,
                           status="pass" if match else "documentation_difference"))
        require(match or docs_only, f"sealed input changed: {path}")


def e1(clean):
    keys = ["scenario", "timestamp", "variable"]
    detail = read(IMP / "imputation_predictions.csv")
    detail["timestamp"] = pd.to_datetime(detail.timestamp)
    masked = pd.read_parquet(E1 / "mask_details.parquet").rename(columns={"scenario_id":"scenario"})
    masked["timestamp"] = pd.to_datetime(masked.timestamp)
    truth = masked.set_index(keys).true_value.sort_index()
    require(truth.index.is_unique, "duplicate E1 masks")
    require(masked.groupby("scenario").size().to_dict() == {"block_12h":360,"random_5pct":656,"random_10pct":1312}, "scenario counts")
    for scenario, group in masked.groupby("scenario"):
        mask = pd.read_parquet(IMP / f"mask_{scenario}.parquet")
        require((clean.loc[mask.index,"split"] == "validation").all(), "E1 split")
        cells = mask.stack()
        cells = cells[cells].index
        observed = group.set_index(["timestamp","variable"]).sort_index()
        require(observed.index.equals(cells.sort_values()), "E1 positions")
        if scenario == "block_12h":
            hours = group.timestamp.drop_duplicates().sort_values()
            require(hours.groupby(hours.diff().ne(pd.Timedelta(hours=1)).cumsum()).size().tolist()==[12]*3, "block lengths")
        for var, g in group.groupby("variable"):
            same(clean.loc[g.timestamp,var], g.true_value, var)
            if scenario.startswith("random"):
                fraction = 0.05 if scenario=="random_5pct" else 0.10
                require(len(g)==round(clean.loc[mask.index,var].count()*fraction),"mask fraction "+var)
    # Artificially removed observations must still be present in each forecasting input.
    for path in [IMP/"mean_imputed.parquet",*sorted(IMP.glob("mice_imputed_*.parquet"))]:
        history = pd.read_parquet(path)
        for var,g in masked.groupby("variable"):
            same(history.loc[g.timestamp,var],g.true_value,path)
    full = detail.pivot(index=keys, columns="imputation_id", values="y_imputed").sort_index()
    require(set(full)==set(VERSIONS) and full.index.equals(truth.index) and np.isfinite(full).all().all(), "E1 coverage")
    labels = detail.pivot(index=keys, columns="imputation_id", values="y_true").sort_index()
    for v in VERSIONS:
        same(labels[v],truth,v)
    same(full[MICE].mean(axis=1),full.ensemble,"E1 ensemble")
    detail.loc[detail.imputation_id.eq("ensemble"),"y_imputed"] = full[MICE].mean(axis=1).reindex(pd.MultiIndex.from_frame(detail.loc[detail.imputation_id.eq("ensemble"),keys])).values
    cells = pd.read_parquet(E1 / "imputed_cells.parquet").query("is_artificial_mask").rename(columns={"scenario_id":"scenario"})
    cells.timestamp = pd.to_datetime(cells.timestamp)
    comparison = cells.pivot(index=keys,columns="imputation_id",values="imputed_value").sort_index()
    require(comparison.index.equals(full.index), "partner E1 cells")
    same(comparison[VERSIONS[:-1]],full[VERSIONS[:-1]],"partner E1 members")
    ensemble = pd.read_parquet(E1/"cell_ensemble.parquet").rename(columns={"scenario_id":"scenario"})
    ensemble.timestamp = pd.to_datetime(ensemble.timestamp)
    ensemble = ensemble[ensemble.scenario.ne("natural")].set_index(keys).sort_index()
    require(ensemble.index.equals(full.index),"partner E1 ensemble coverage")
    same(ensemble[MICE],full[MICE],"partner E1 draws")
    same(ensemble["mean"],full.ensemble,"partner E1 ensemble")
    detail["error"] = detail.y_true-detail.y_imputed
    detail["abs_error"] = detail.error.abs()
    detail["squared_error"] = detail.error**2
    detail["split"] = "validation"
    groupkeys = ["scenario","variable","imputation_id"]
    m = detail.groupby(groupkeys).agg(n=("error","size"),mae=("abs_error","mean"),mse=("squared_error","mean")).reset_index()
    m["rmse"] = np.sqrt(m.pop("mse"))
    partner = read(E1/"metrics.csv").rename(columns={"scenario_id":"scenario"})
    compare(E1/"metrics.csv",m,groupkeys,["mae","rmse","n"],partner)
    compare(IMP/"imputation_metrics.csv",m,groupkeys,["mae","rmse","n"],read(IMP/"imputation_metrics.csv").rename(columns={"n_samples":"n"}))
    m = m.merge(partner[groupkeys+["unit","method","config_id","split"]],on=groupkeys)
    m["experiment_id"] = "E1_"+m.scenario+"_"+m.imputation_id
    m["source_file"] = (E1/"metrics.csv").as_posix()
    m["imputation_method"] = m.method
    mean = m.query("imputation_id=='mean'").set_index(groupkeys[:2])
    for col in ["mae","rmse"]:
        base = mean[col].reindex(pd.MultiIndex.from_frame(m[groupkeys[:2]])).values
        m[col+"_change_pct_vs_mean"] = 100*(m[col]-base)/base
    save("e1_imputation_metrics",m)
    detail["source_file"] = (IMP/"imputation_predictions.csv").as_posix()
    detail.merge(m[groupkeys+["unit","config_id","experiment_id","imputation_method"]],on=groupkeys).to_parquet(OUT/"e1_imputation_details.parquet",index=False)
    return m


def score(frame):
    error = frame.y_true-frame.y_pred
    return dict(n=len(frame),mae=error.abs().mean(),rmse=np.sqrt((error**2).mean()),
                r2=1-(error**2).sum()/((frame.y_true-frame.y_true.mean())**2).sum())


def predictions(ref):
    frozen = obj(PARTNER/"configs/frozen.json")
    local = obj(LOCAL/"handoff.json")
    require(frozen["config"]==obj(IMP/"run_config.json")["config"], "experiment configuration")
    files = [*PARTNER.glob("predictions/*.csv"),*CORE.glob("tasks/*/*/predictions.csv"),*CORE.glob("predictions/*.csv")]
    groups = {}
    for path in files:
        f = read(path)
        partner = path.is_relative_to(PARTNER)
        f["model_name"] = f.model_name.replace(NAMES)
        model, = f.model_name.unique()
        v, = f.imputation_id.unique()
        require(f["mode"].eq("formal" if partner else "full").all() and f.seed.eq(42).all()
                and f.config_id.eq((frozen if partner else local)["config_id"]).all(),"run identity "+str(path))
        require(f.imputation_method.eq("Mean" if v=="mean" else "MICE").all(), "method")
        if v in MICE:
            require(f.imputation_seed.eq(42+MICE.index(v)).all(),"seed")
        f.timestamp = pd.to_datetime(f.timestamp)
        f.forecast_origin = pd.to_datetime(f.forecast_origin)
        f = f.set_index("timestamp").sort_index()
        require(f.index.equals(ref.index) and f.split.equals(ref.split) and f.forecast_origin.equals(ref.forecast_origin)
                and f.is_observed.eq(True).all(), "target alignment "+str(path))
        same(f.y_true,ref.y_true,path)
        require(np.isfinite(f[["y_true","y_pred_raw","y_pred"]]).all().all(),"nonfinite")
        if v!="ensemble":
            same(f.y_pred,np.maximum(f.y_pred_raw,0),path)
            if model in BASES[:2]:
                rule = obj(PARTNER/"checkpoints"/v/model.replace(" ","_")/"rule.json")
                lag = 1 if model==BASES[0] else 168
                require(rule["lag_hours"]==lag,"persistence rule")
                history = pd.read_parquet(rule["source_file"]).PM2_5
                same(f.y_pred_raw,history.loc[f.index-pd.Timedelta(hours=lag)],path)
        same(f.error,f.y_true-f.y_pred,path)
        same(f.abs_error,f.error.abs(),path)
        same(f.squared_error,f.error**2,path)
        f["source_file"] = path.as_posix()
        if partner:
            f["model_variant"] = "baseline"
        else:
            require(f.model_variant.eq(next(k for k,x in VARIANTS.items() if x==model)).all(),"variant")
        require((model,v) not in groups, "duplicate configuration")
        groups[model,v] = f
    expected = {(m,v) for m in BASES+list(VARIANTS.values()) for v in VERSIONS if (m,v)!=(VARIANTS["A2"],"mean")}
    require(set(groups)==expected,"missing or extra model configuration")
    for model in BASES+list(VARIANTS.values()):
        ens = groups[model,"ensemble"]
        for col in ["y_pred","y_pred_raw"]:
            values = pd.concat([groups[model,v][col] for v in MICE],axis=1).mean(axis=1)
            same(values,ens[col],model+" "+col)
            ens[col] = values
        ens["error"] = ens.y_true-ens.y_pred
        ens["abs_error"] = ens.error.abs()
        ens["squared_error"] = ens.error**2
    for (m,v),f in groups.items():
        if m in [VARIANTS["A2"],VARIANTS["A3"]]:
            same(f.y_pred_base_raw,groups[VARIANTS["A1"],v].y_pred_raw,"shared base "+v)
            same(f.y_pred_raw,f.y_pred_base_raw+f.residual_pred,"residual")
    allrows = pd.concat(groups.values()).reset_index()
    allrows.to_parquet(OUT/"predictions.parquet",index=False)
    cols = ["experiment_id","model_name","model_variant","imputation_method","imputation_id","split","config_id","source_file"]
    config_map = allrows[cols[:5]].drop_duplicates()
    require(len(config_map)==len(expected) and config_map.experiment_id.is_unique,"experiment ID collision")
    scores = [dict(zip(cols,key),**score(frame)) for key,frame in allrows.groupby(cols)]
    result = pd.DataFrame(scores)
    return result


def tables(all_scores):
    e2 = all_scores.query("model_variant!='A2'")
    summary = e2[e2.imputation_id.isin(["mean","ensemble"])].copy()
    single = e2.query("imputation_id!='ensemble'")
    e3 = all_scores.query("model_variant!='baseline' and imputation_id!='mean'")
    require((len(summary),len(single),len(e3))==(36,108,36),"E2/E3 coverage")
    keys = ["imputation_id","split","model_variant"]
    partner = e2.model_variant.eq("baseline")
    for path, data in [
        (PARTNER/"results/model_metrics.csv", e2[partner]),
        (PARTNER/"results/main_comparison.csv", summary.query("model_variant=='baseline'")),
        (CORE/"results/model_metrics.csv", e2[~partner]),
        (CORE/"results/e2_summary.csv", summary.query("model_variant!='baseline'")),
        (CORE/"results/ablation_metrics.csv", e3),
        (LOCAL/"e2_summary.csv",summary.query("model_variant!='baseline'")),
        (LOCAL/"e2_single.csv",single.query("model_variant!='baseline'")),
        (LOCAL/"e3_ablation.csv",e3)]:
        old = read(path)
        if "n" not in old:
            old["n"] = old.n_samples
        if path.is_relative_to(PARTNER):
            old.model_name = old.model_name.replace(NAMES)
            k = ["imputation_id","split","model_name"]
        else:
            k = keys
        compare(path,data,k,METRICS+["n"],old)
    for path in CORE.glob("tasks/*/*/model_metrics.csv"):
        old = read(path)
        if path.parent.name in ("base","a2","a3"):
            calc = all_scores[all_scores.source_file.eq((path.parent/"predictions.csv").as_posix())]
            compare(path,calc,keys,METRICS+["n"],old)
    for col in METRICS:
        summary[col+"_rank"] = summary.groupby(["imputation_id","split"])[col].rank(method="min",ascending=col!="r2").astype(int)
    save("e2_summary",summary)
    save("e2_single",single)
    save("e3_ablation",e3)
    rows = []
    def delta(a,b,comparison):
        for col in METRICS:
            d = a[col]-b[col]
            rows.append(dict(comparison=comparison,split=a.split,experiment_id=a.experiment_id,
                             comparator=b.experiment_id,metric=col,absolute_change=d,
                             pct_change=100*d/b[col] if col!="r2" and b[col] else None))
    for _,g in summary.groupby(["model_name","split"]):
        v = g.set_index("imputation_id")
        delta(v.loc["ensemble"],v.loc["mean"],"MICE vs Mean")
    for _,g in summary.groupby(["imputation_id","split"]):
        v = g.set_index("model_name")
        others = v.drop(VARIANTS["A3"])
        for m,b in others.iterrows():
            delta(v.loc[VARIANTS["A3"]],b,"hybrid vs "+m)
        for col in METRICS:
            best = others[col].max() if col=="r2" else others[col].min()
            for _,b in others[others[col]==best].iterrows():
                delta(v.loc[VARIANTS["A3"]],b,"hybrid vs best non-hybrid by "+col)
    for _,g in e3.groupby(["imputation_id","split"]):
        v = g.set_index("model_variant")
        for a,b in [("A2","A1"),("A3","A1"),("A3","A2")]:
            delta(v.loc[a],v.loc[b],a+" vs "+b)
    save("comparison_changes",pd.DataFrame(rows))
    long = all_scores.melt(id_vars=["model_name","imputation_id","split"],value_vars=METRICS,var_name="metric")
    by = ["model_name","split","metric"]
    spread = long[long.imputation_id.isin(MICE)].groupby(by).value.agg(["mean","std","min","max","count"])
    spread["ensemble"] = long.query("imputation_id=='ensemble'").set_index(by).value
    save("mice_metric_spread",spread.reset_index())
    return summary,e3


def protocol():
    clean = read("data/processed/hourly_cleaned.csv")
    clean.timestamp = pd.to_datetime(clean.timestamp)
    clean = clean.set_index("timestamp")
    samples = pd.read_parquet("outputs/features/samples.parquet")
    eligible = clean.iloc[24:].query("target_observed")
    require(samples.index.equals(eligible.index) and eligible.split.equals(samples.split), "eligible targets")
    same(samples.y_true,eligible.y_true,"raw labels")
    require(samples.split.value_counts().to_dict()=={"train":5467,"validation":1355,"test":1723},"sample counts")
    require((samples.index-samples.forecast_origin==pd.Timedelta(hours=1)).all() and
            (samples.index-samples.window_start==pd.Timedelta(hours=24)).all(),"window")
    ref = samples.query("split!='train'")[["split","forecast_origin","y_true"]]
    saved = read(LOCAL/"evaluation_timestamps.csv")
    require(pd.DatetimeIndex(saved.timestamp).equals(ref.index),"8.1 evaluation times")
    same(saved.y_true,ref.y_true,"8.1 labels")
    save("evaluation_timestamps",ref.reset_index())
    for path in [CORE/"results/fold_boundaries.csv",PARTNER/"visualization_data/oof/fold_boundaries.csv"]:
        folds = read(path)
        require(set(zip(folds.imputation_id,folds.fold_id))=={(v,i) for v in VERSIONS[:-1] for i in (1,2,3)} and len(folds)==18,"folds")
        require((folds.preprocessor_fit_cutoff<=folds.fit_end).all() and (folds.fit_end<folds.prediction_start).all()
                and (pd.to_datetime(folds.prediction_end)<=eligible.query("split=='train'").index.max()).all(),"OOF order")
        if path.is_relative_to(CORE):
            require(((folds.fit_end<folds.internal_val_start)&(folds.internal_val_end<folds.prediction_start)).all(),"early stopping")
        else:
            points = pd.read_parquet(PARTNER/"visualization_data/oof/predictions.parquet")
            for fold in folds.itertuples():
                expected = samples.loc[fold.prediction_start:fold.prediction_end]
                actual = points[(points.fold_id==fold.fold_id)&(points.imputation_id==fold.imputation_id)]
                require(set(actual.base_model)=={"RF","GBM"} and len(expected)==fold.n_oof_valid,"OOF coverage")
                for _,g in actual.groupby("base_model"):
                    g = g.set_index("timestamp").sort_index()
                    require(g.index.equals(expected.index) and g.split.eq("train").all(),"OOF alignment")
                    same(g.y_true,expected.y_true,"OOF labels")
                    require(np.isfinite(g.y_pred_base_raw).all(),"OOF finite")
        checks.append(dict(source="OOF",path=path.as_posix(),status="pass",detail="18 folds; fit cutoff < OOF within train"))
    return clean,ref


def catalog():
    catalogs = []
    for base in [LOCAL, PARTNER/"visualization_data", PRE/"visualization_data",Path("outputs/visualization_data")]:
        f = read(base/"chart_catalog.csv").rename(columns={"filter":"filters","limitations":"limitation"})
        if base in [PRE/"visualization_data",Path("outputs/visualization_data")]:
            f = f[f.data_file.str.match("shared:|[.][.]/|data/|features/|imputation/")].copy()
        def resolve(value):
            if value.startswith("shared:"):
                return value[7:]
            if base==LOCAL:
                return value
            return (base/value).resolve().relative_to(ROOT).as_posix()
        f.data_file = f.data_file.map(resolve)
        f["source_catalog"] = (base/"chart_catalog.csv").as_posix()
        f["chart_id"] = ("local_" if base==LOCAL else base.parent.name+"_")+f.chart_id
        catalogs.append(f)
    finalrows = []
    for name,title,x,y,unit,filters,agg,kind in [
        ("e1_imputation_details.parquet","人工遮蔽与恢复","timestamp","y_true,y_imputed","依 variable.unit","variable,scenario,imputation_id","逐遮蔽单元","散点图"),
        ("e1_imputation_metrics.csv","各变量插补质量","imputation_id","mae,rmse","unit","variable,scenario","同变量同场景","分组柱状图"),
        ("predictions.parquet","模型逐时对比","timestamp","y_true,y_pred","µg/m³","model_name,imputation_id,split,timestamp","逐时读取","折线图"),
        ("e2_summary.csv","九模型排名","model_name","mae,rmse,r2","µg/m³；R² 无量纲","split,imputation_method","单一指标","分组柱状图"),
        ("e3_ablation.csv","消融对比","model_variant","mae,rmse,r2","µg/m³；R² 无量纲","split,imputation_id","单一指标","分组柱状图"),
        ("mice_metric_spread.csv","成员离散与集成","model_name","mean,std,min,max,ensemble","按 metric","split,metric","成员样本标准差 ddof=1","误差棒图"),
        ("comparison_changes.csv","配对变化","comparator","absolute_change,pct_change","按 metric 或 %","split,comparison,metric","同口径差值","条形图")]:
        finalrows.append(dict(chart_id="final_"+name.split(".")[0],title=title,data_file=(FINAL/name).as_posix(),
                              x=x,y=y,unit=unit,filters=filters,aggregation=agg,chart_type=kind,limitation="描述性统计",source_catalog="stage8_final"))
    cat = pd.concat([*catalogs,pd.DataFrame(finalrows)],ignore_index=True)
    cat["chart_type"] = cat.chart_type.fillna(cat.x.map(lambda x:"折线图" if x in ["epoch","timestamp","iteration"] else "分组统计图"))
    cat["status"] = "available"
    save("chart_catalog",cat)
    return cat


def index_files(cat):
    files = {Path(row["path"]) for row in checks if row["source"]!="protocol"}
    files.update(p for directory in [LOCAL,CORE,PARTNER,PRE] for p in directory.rglob("*") if p.is_file())
    files.update(Path(p) for p in cat.data_file)
    files.update(Path(p) for p in read(LOCAL/"manifest.csv").file_path)
    files.update([Path("scripts/11_validate_final.py"),Path("scripts/stage8_final_report.py")])
    files.update(FINAL/p.name for p in OUT.iterdir() if p.is_file())
    schema, manifest = {}, []
    for path in sorted(files):
        actual = OUT/path.name if path.parent==FINAL else path
        require(actual.is_file(),"missing indexed file "+str(path))
        cols = []
        if path.suffix==".parquet":
            cols = pq.ParquetFile(actual).schema_arrow.names
        elif path.suffix==".csv" and not path.is_relative_to("data/raw"):
            cols = pd.read_csv(actual,nrows=0).columns.tolist()
        if cols:
            schema[path.as_posix()] = cols
        manifest.append(dict(file_path=path.as_posix(),source=("partner" if path.is_relative_to("partner_delivery") else "merged" if path.parent==FINAL else "local"),
                             source_scope=("preflight (E1 full; model training/evaluation smoke)" if path.is_relative_to(PRE)
                                           else "formal E2 baselines" if path.is_relative_to(PARTNER) else "smoke" if "smoke" in path.parts else "shared/core/final"),
                             size_bytes=actual.stat().st_size,sha256=sha(actual.as_posix()),
                             status="available",data_version="Zenodo 17167030 v1"))
    for item, status, reason in [
        ("天然缺失位置的观测真值","unavailable","原发布数据没有观测值；人工遮蔽真值单列"),
        ("逐优化步梯度与权重轨迹","unavailable","仅保存逐 epoch 日志及检查点"),
        ("树残差模型逐轮外部验证损失","not_applicable","冻结流程仅记录训练 L1"),
        ("各次 MICE 内部后验抽样路径","unavailable","只保存五套最终插补值及插补器")]:
        manifest.append(dict(source="retention",item=item,status=status,reason=reason))
    save("manifest",pd.DataFrame(manifest))
    dump(OUT/"field_schema.json",dict(columns_by_project_path=schema,units={"timestamp":"source hour, unknown UTC offset","y_true":"µg/m³ for E2/E3; variable unit for E1","y_pred":"µg/m³, clipped member or mean of clipped members","mae":"target unit","rmse":"target unit","r2":"dimensionless","error":"observed minus predicted","pct_change":"100*(candidate-reference)/reference","std":"sample standard deviation, ddof=1"},dictionaries=["outputs/visualization_data/field_dictionary.json",(PARTNER/"visualization_data/field_dictionary.csv").as_posix(),(PRE/"visualization_data/field_dictionary.csv").as_posix()]))


def run():
    fingerprints()
    clean,ref = protocol()
    imputation = e1(clean)
    scores = predictions(ref)
    summary,ablation = tables(scores)
    reconciliation = pd.concat(recon,ignore_index=True)
    save("metric_reconciliation",reconciliation)
    for test,path,detail in [
        ("target alignment",LOCAL/"evaluation_timestamps.csv","69 prediction series x 3078 observed labels; 24h -> 1h"),
        ("seeds and design",PARTNER/"configs/frozen.json","model 42; MICE 42..46; shared split and feature inputs"),
        ("mask isolation",E1/"mask_details.parquet","2328 observed cells; present unchanged in six forecasting inputs"),
        ("E1 matched cells",E1/"imputed_cells.parquet","all six member estimates match shared E1 records"),
        ("persistence",PARTNER/"checkpoints","s-1 and s-168; corresponding complete imputed history"),
        ("ensemble and clipping",FINAL/"predictions.parquet","five aligned member outputs clipped before averaging"),
        ("E2/E3 reuse",CORE/"results/ablation_metrics.csv","A1/A3 share hourly records; A2/A3 base equals A1"),
        ("independent metrics",FINAL/"metric_reconciliation.csv","absolute tolerance 1e-10")]:
        checks.append(dict(source="protocol",path=path.as_posix(),detail=test+" | "+detail,status="pass"))
    save("cross_end_validation",pd.DataFrame(checks))
    frozen = obj(PARTNER/"configs/frozen.json")
    dump(OUT/"environment_summary.json",dict(local=obj(CORE/"preparation/environment.json"),partner={k:frozen[k] for k in ["environment","hardware"]}))
    cfg = scores.drop_duplicates("experiment_id").copy()
    cfg = cfg[["experiment_id","model_name","model_variant","imputation_id","config_id","source_file"]]
    cfg["config_file"] = [(PARTNER/"configs/frozen.json" if v=="baseline" else CORE/"preparation/freeze.json").as_posix() for v in cfg.model_variant]
    cfg["model_seed"] = 42
    cfg["imputation_seed"] = cfg.imputation_id.map(dict(zip(MICE,range(42,47))))
    cfg["lookback_hours"],cfg["horizon_hours"] = 24,1
    e1_cfg = imputation[["experiment_id","scenario","imputation_method","imputation_id","config_id","source_file"]].drop_duplicates()
    e1_cfg["config_file"] = (IMP/"run_config.json").as_posix()
    e1_cfg["mask_seed"] = 42
    e1_cfg["imputation_seed"] = e1_cfg.imputation_id.map(dict(zip(MICE,range(42,47))))
    save("experiment_configs",pd.concat([cfg,e1_cfg],ignore_index=True))
    timing = read(PARTNER/"visualization_data/training/run_summary.csv").rename(columns={"train_time_sec":"train_sec","validation_inference_sec":"validation_infer_sec","test_inference_sec":"test_infer_sec"})
    timing.model_name = timing.model_name.replace(NAMES)
    save("model_timing",pd.concat([timing.assign(source="partner"),read(LOCAL/"model_timing.csv").assign(source="local")],ignore_index=True))
    audit = dict(status="passed",evaluation_samples=len(ref),E1_masked_cells=2328,E1_metric_rows=len(imputation),
                 E2_summary_rows=len(summary),E2_single_rows=108,E3_rows=len(ablation),prediction_rows=int(scores.n.sum()),
                 reconciliation_rows=len(reconciliation),max_abs_delta=reconciliation.delta.abs().max(),absolute_tolerance=1e-10)
    dump(OUT/"audit.json",audit)
    cat = catalog()
    index_files(cat)
    paths = {(FINAL/p.name).as_posix():sha(p.as_posix()) for p in sorted(OUT.iterdir())}
    report_path = OUT/"stage8_final_validation.md"
    report_path.write_text(report(OUT),encoding="utf-8")
    paths["docs/"+report_path.name] = sha(report_path.as_posix())
    dump(OUT/"delivery.json",dict(status="passed",data_version="Zenodo v1",path_base="project root",files=paths))
    return audit


if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir="outputs",prefix=".stage8_final_") as temp:
        OUT = Path(temp)
        audit = run()
        FINAL.mkdir(exist_ok=True)
        for file in sorted(OUT.iterdir(),key=lambda p:p.name=="delivery.json"):
            destination = Path("docs") if file.name=="stage8_final_validation.md" else FINAL
            file.replace(destination/file.name)
        for path, expected in obj(FINAL/"delivery.json")["files"].items():
            require(sha(path)==expected,"delivery readback: "+path)
        print(json.dumps(audit))

