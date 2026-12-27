"""Export and verify the annual observations and imputation figures (C01, C03–C07)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPLORATION = "01_data_exploration/"
IMPUTATION = "02_imputation/"
CLEAN = EXPLORATION + "hourly_cleaned.csv"
MASK = EXPLORATION + "observed_mask.csv"
ACF = EXPLORATION + "stage9/data_analysis/acf_by_lag.csv"
DETAILS = IMPUTATION + "e1_imputation_details.parquet"
E1 = IMPUTATION + "e1_imputation_metrics.csv"
IMPROVEMENT = IMPUTATION + "stage9/imputation_analysis/imputation_relative_improvement.csv"
DECOMPOSITION = IMPUTATION + "e5/ensemble_analysis/ensemble_benefit_decomposition.csv"
MAIN = "04_model_performance/all_pollutants_summary_v2.csv"
SINGLE = "04_model_performance/all_pollutants_single_v2.csv"
TARGETS = ["PM2.5", "PM10", "NO", "NO2", "CO"]
SCENARIOS = ["random_5pct", "random_10pct", "block_12h"]
UNIT = "PM2.5、PM10、NO、NO2 使用 µg/m³；CO 的来源单位待确认"


def raw(target):
    return "PM2_5" if target == "PM2.5" else target


def display(variable):
    return "PM2.5" if variable == "PM2_5" else variable


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assert_near(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=False)


def missing_runs(mask):
    missing = ~mask.to_numpy(dtype=bool)
    boundaries = np.flatnonzero(np.diff(np.r_[False, missing, False])).reshape(-1, 2)
    return [[int(start), int(stop - 1)] for start, stop in boundaries]


def read_hourly(root):
    clean = pd.read_csv(root / CLEAN, index_col="timestamp")
    mask = pd.read_csv(root / MASK, index_col="timestamp")
    assert clean.index.equals(mask.index)
    assert pd.to_datetime(clean.index).equals(pd.date_range("2023-01-01", periods=8760, freq="h"))
    assert mask.equals(clean[mask.columns].notna())
    return clean, mask


def map_row(id_, title, source, fields, filters, aggregation, unit, scope, output):
    return dict(id=id_, page="研究总览" if id_ == "C01" else "数据与插补", title=title,
                source=source, fields=fields, filters=filters, aggregation=aggregation, unit=unit,
                scope=scope, output=output, status="已核验")


def prepare(root: Path, out: Path):
    clean, mask = read_hourly(root)
    main = pd.read_csv(root / MAIN).query("split == 'test'")
    stats = dict(hours=len(clean), pollutants=main.target_pollutant.nunique(), models=main.model_name.nunique(),
                 configurations=len(main.drop_duplicates(["target_pollutant", "model_name", "imputation_id"])))
    assert list(stats.values()) == [8760, 5, 10, 100]
    assert set(main.target_pollutant) == set(TARGETS) and set(main.imputation_id) == {"mean", "ensemble"}
    header = {"start": str(clean.index[0]), "hours": len(clean)}
    values = {t: clean[raw(t)].astype(object).where(mask[raw(t)], None).tolist() for t in TARGETS}
    put(out / "overview/annual.json", dict(**header, stats=stats, values=values))
    runs = {display(v): missing_runs(mask[v]) for v in mask.columns}
    put(out / "imputation/mask.json", dict(**header, missing=runs))

    acf = pd.read_csv(root / ACF).query("split == 'train' and imputation_id == 'observed'")
    points = pd.read_parquet(root / DETAILS).query("split == 'validation' and imputation_id in ['mean','ensemble']")
    benefits = pd.read_csv(root / DECOMPOSITION).query("split == 'test' and metric == 'rmse'")
    benefit_fields = ["model_name", "M0", "M1", "M2", "G_member", "G_ensemble", "G_total"]
    for t in TARGETS:
        a = acf[acf.target_pollutant == t].sort_values("lag")
        b = benefits[benefits.target_pollutant == t][benefit_fields]
        cases = {}
        for scenario, g in points[points.variable == raw(t)].groupby("scenario"):
            wide = g.pivot(index=["timestamp", "y_true"], columns="imputation_id", values="y_imputed")
            cases[scenario] = [[ts.isoformat(), true, row["mean"], row["ensemble"]] for (ts, true), row in wide.iterrows()]
        put(out / f"imputation/{t.replace('.', '')}.json", {
            "acf": [[int(v.lag), v.acf, int(v.n)] for v in a.itertuples()],
            "cases": cases, "benefits": b.to_dict("records")})

    metrics = pd.read_csv(root / E1).query("split == 'validation' and imputation_id in ['mean','ensemble']")
    improvement = []
    for (variable, scenario), g in metrics.groupby(["variable", "scenario"]):
        g = g.set_index("imputation_id", verify_integrity=True)
        row = {"variable": display(variable), "scenario": scenario, "unit": g.at["mean", "unit"], "n": int(g.at["mean", "n"])}
        for metric in ("rmse", "mae"):
            mean, ensemble = g.at["mean", metric], g.at["ensemble", metric]
            row.update({f"mean_{metric}":mean, f"ensemble_{metric}":ensemble, f"{metric}_pct":100 * (1 - ensemble / mean)})
        improvement.append(row)
    put(out / "imputation/improvement.json", improvement)
    part = "imputation/{PM25,PM10,NO,NO2,CO}.json"
    return [
        map_row("C01","五污染物年度浓度缩略图",f"{CLEAN}；{MASK}；{MAIN}","小时主键 timestamp；PM2_5→PM2.5，PM10/NO/NO2/CO 同名；stats 来自 test 主配置去重","2023 全年；原始观测掩码适用","完整时间网格按源小时排列，缺失保留 null",UNIT,"每目标 8,760 个小时","overview/annual.json"),
        map_row("C03","全年缺失矩阵",MASK,"timestamp 与十个布尔变量列；missing[变量]=闭区间小时索引对","全年原始掩码","游程编码无损表示缺失位置；其余小时为有效观测","布尔状态","2023 年 8,760 小时 × 10 个变量","imputation/mask.json"),
        map_row("C04","污染物自相关",ACF,"target_pollutant/lag/acf/n→同目标 [lag,acf,n]；lag 与目标构成筛选后唯一键","split=train；imputation_id=observed","读取冻结结果，n 为两端均有原始观测的配对数","lag 为小时，ACF 无量纲","五目标训练段，lag 1–168",part),
        map_row("C05","人工缺失恢复",DETAILS,"scenario/variable/timestamp/imputation_id 唯一；y_true、y_imputed 展宽为 [timestamp,y_true,mean,ensemble]","validation；mean、ensemble；五个污染物，三种场景","逐点展示全部被遮蔽小时，不连接非相邻记录",UNIT,"E1 验证段被人工遮蔽且真实值已知的位置",part),
        map_row("C06","E1 插补改善率",f"{E1}；{IMPROVEMENT}","variable/scenario/imputation_id、n、unit、mae、rmse；改善率与 *_reduction_pct 核对","validation；mean 与 ensemble；全十个 E1 变量","100 × (1 − ensemble指标/mean指标)","改善率 %；悬浮值按 variable 的来源单位","10 变量 × 3 场景 × 2 指标","imputation/improvement.json"),
        map_row("C07","MICE 预测收益拆分",f"{DECOMPOSITION}；{MAIN}；{SINGLE}","target_pollutant/model_name 筛选后唯一；M0/M1/M2、G_member/G_ensemble/G_total","test；metric=rmse","读取冻结分解并验证五成员指标均值 M1、逐时集成指标 M2 及加法恒等式",UNIT,"5 个污染物 × 10 模型",part),
    ]


def validate(root: Path, out: Path):
    clean, mask = read_hourly(root)
    annual = get(out / "overview/annual.json")
    missing = get(out / "imputation/mask.json")["missing"]
    for v in mask:
        decoded = np.ones(len(mask), dtype=bool)
        for start, last in missing[display(v)]:
            decoded[start:last+1] = False
        np.testing.assert_array_equal(decoded, mask[v])
    for t in TARGETS:
        x = np.asarray(annual["values"][t], dtype=float)
        observed = mask[raw(t)].values
        np.testing.assert_array_equal(~np.isnan(x), observed)
        assert_near(x[observed], clean.loc[observed, raw(t)])
    orig = pd.read_parquet(root / DETAILS).query("split=='validation'")
    assert not orig.duplicated(["variable","scenario","timestamp","imputation_id"]).any()
    imp = pd.DataFrame(get(out / "imputation/improvement.json")).set_index(["variable","scenario"],verify_integrity=True)
    ref = pd.read_csv(root / IMPROVEMENT).query("imputation_id=='ensemble'").set_index(["variable","scenario"])
    for (v,sc,ver),g in orig.groupby(["variable","scenario","imputation_id"]):
        if ver not in ("mean","ensemble"):
            continue
        r = imp.loc[display(v),sc]; assert len(g) == r.n
        np.testing.assert_allclose(clean.loc[g.timestamp.dt.strftime("%Y-%m-%dT%H:%M:%S"),v],g.y_true)
        for metric,value in [("mae",abs(g.y_true-g.y_imputed).mean()),("rmse",np.mean((g.y_true-g.y_imputed)**2)**0.5)]:
            assert_near(r[f"{ver}_{metric}"],value)
            assert_near(r[f"{metric}_pct"],ref.loc[(v,sc),metric+"_reduction_pct"])
    assert len(imp)==30
    summary=pd.read_csv(root / MAIN).query("split=='test'").set_index(["target_pollutant","model_name","imputation_id"],verify_integrity=True)
    members=pd.read_csv(root / SINGLE).query("split=='test' and imputation_id!='mean'").groupby(["target_pollutant","model_name"]).rmse
    acf=pd.read_csv(root/ACF).query("split=='train' and imputation_id=='observed'")
    e1_count=0
    for t in TARGETS:
        data=get(out / f"imputation/{t.replace('.', '')}.json")
        assert_near(data["acf"],acf.loc[acf.target_pollutant==t,["lag","acf","n"]].sort_values("lag"))
        assert [v[0] for v in data["acf"]] == list(range(1,169))
        assert set(data["cases"])==set(SCENARIOS)
        for sc,values in data["cases"].items():
            g=orig[(orig.variable==raw(t)) & (orig.scenario==sc) & orig.imputation_id.isin(["mean","ensemble"])]
            pivot=g.pivot(index=["timestamp","y_true"],columns="imputation_id",values="y_imputed").reset_index()
            assert [r[0] for r in values] == [ts.isoformat() for ts in pivot.timestamp]
            assert_near([r[1:] for r in values],pivot[["y_true","mean","ensemble"]])
            e1_count+=len(values)
        assert len(data["benefits"])==10
        for r in data["benefits"]:
            model=r["model_name"]; m0,m1,m2=(r[f"M{i}"] for i in range(3))
            member_values=members.get_group((t,model)); assert len(member_values)==5
            assert_near([m0,m1,m2],[summary.at[(t,model,"mean"),"rmse"],member_values.mean(),summary.at[(t,model,"ensemble"),"rmse"]])
            assert_near([r["G_member"],r["G_ensemble"],r["G_total"]],[m0-m1,m1-m2,m0-m2])
    return {"grid_hours":len(clean),"exact_mask_cells":int(mask.size),"observed_concentrations":int(mask[[raw(t) for t in TARGETS]].sum().sum()),
            "acf_lags_verified":5*168,"artificially_masked_pollutant_cells":e1_count,"improvement_cells_verified":len(imp),"decomposition_groups":50}
