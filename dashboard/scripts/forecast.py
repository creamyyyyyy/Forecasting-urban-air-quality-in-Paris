"""Publish and verify the two formal imputations, retaining the complete split grid."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PERF = "04_model_performance"
SUMMARY = f"{PERF}/all_pollutants_summary_v2.csv"
SKILL = f"{PERF}/skill_scores_v2.csv"
HOURLY = "01_data_exploration/hourly_cleaned.csv"
MASK = "01_data_exploration/observed_mask.csv"
CASES = "06_peak_analysis/stage9/peak_analysis/peak_case_catalog.csv"
TARGETS = ["PM2.5", "PM10", "NO", "NO2", "CO"]
MODELS = ["Persistence", "Seasonal Persistence", "Random Forest", "Gradient Boosting",
          "LightGBM", "Stacking", "LSTM", "LSTM-LightGBM", "Informer", "Informer-LightGBM"]
KEY = ["target_pollutant", "model_name", "imputation_id", "split"]
PRED_FILES = f"{PERF}/predictions/{{PM25,PM10,NO,NO2,CO}}.parquet"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tables(root):
    main = pd.read_csv(root / SUMMARY)
    scores = pd.read_csv(root / SKILL)
    result = main.merge(scores[KEY + ["rmse_skill"]], on=KEY, validate="one_to_one")
    assert len(main) == len(scores) == len(result) == 200
    assert set(result.model_name) == set(MODELS) and set(result.target_pollutant) == set(TARGETS)
    assert set(result.imputation_id) == {"mean", "ensemble"} and set(result.split) == {"validation", "test"}
    selected = result[KEY + ["unit", "n", "experiment_id", "mae", "rmse", "r2", "rmse_skill"]]
    return selected.rename(columns={"target_pollutant": "pollutant", "model_name": "model",
                                    "imputation_id": "imputation", "rmse_skill": "skill"})


def shard_path(out, target, version, split):
    return out / "performance/predictions" / f"{target.replace('.', '')}_{version}_{split}.json"


def values(series):
    return [None if pd.isna(value) else float(value) for value in series]


def box(error):
    array = error.dropna().to_numpy()
    q1, median, q3 = np.quantile(array, [0.25, 0.5, 0.75])
    radius = 1.5 * (q3 - q1)
    return [array[array >= q1-radius].min(), q1, median, q3, array[array <= q3+radius].max()]


def matrix(grid, records):
    assert not records.duplicated(["timestamp", "model_name"]).any()
    return records.pivot(index="timestamp", columns="model_name", values="y_pred").reindex(index=grid, columns=MODELS)


def prepare(root: Path, out: Path):
    metrics = tables(root)
    config = dict(pollutants=TARGETS, models=MODELS, limit=float(metrics.skill.abs().max()))
    write(out / "performance/metrics.json", {**config, "rows": metrics.to_dict("records")})
    home = metrics.query("imputation == 'ensemble' and split == 'test'")
    write(out / "overview/skill.json", {**config, "rows": home.to_dict("records")})
    hourly = pd.read_csv(root/HOURLY, parse_dates=["timestamp"]).set_index("timestamp")
    events = pd.read_csv(root/CASES).query("selection == 'peak_1'").set_index("target_pollutant")
    for target in TARGETS:
        p = root / PERF / "predictions" / f"{target.replace('.', '')}.parquet"
        records = pd.read_parquet(p, columns=["imputation_id", "split", "timestamp", "model_name", "y_pred"],
                                  filters=[("imputation_id", "in", ["mean", "ensemble"])])
        for (version, split), data in records.groupby(["imputation_id", "split"]):
            observed = hourly.loc[hourly.split.eq(split), target.replace(".", "_")]
            preds = matrix(observed.index, data)
            window = [0, min(71, len(observed)-1)]
            if split == "test" and target in events.index:
                window = [int(observed.index.get_loc(pd.Timestamp(events.at[target, field]))) for field in ["start", "end"]]
            unit = metrics.loc[metrics.pollutant.eq(target), "unit"].iloc[0]
            write(shard_path(out, target, version, split), {
                "pollutant": target, "imputation": version, "split": split, "unit": unit,
                "timestamps": observed.index.strftime("%Y-%m-%d %H:%M").tolist(), "observed": values(observed),
                "predictions": {m: values(preds[m]) for m in MODELS},
                "boxes": {m: box(observed-preds[m]) for m in MODELS}, "defaultWindow": window,
            })
    shards = "performance/predictions/{污染物}_{mean|ensemble}_{test|validation}.json"
    common = "五污染物、十模型；以污染物原始有效观测为评价范围。CO 沿用待确认的原数据源单位。"
    docs = [
        ("C02", "研究总览", "综合 Skill 矩阵", SKILL+"；"+SUMMARY,
         "target_pollutant→行，model_name→列，rmse_skill→Skill，rmse→提示", "ensemble，test",
         "每格一条正式记录，色域与 C10 同为全库最大绝对 Skill 的对称区间", "Skill 无量纲；RMSE 为目标单位", "overview/skill.json"),
        ("C08", "预测性能", "真实观测与多模型预测", "；".join([PRED_FILES, HOURLY, MASK, CASES]),
         "timestamp→时间，y_true→observed，model_name/y_pred→逐模型曲线，start/end→初始窗", "mean 或 ensemble，test 或 validation",
         "按划分完整小时网格左对齐，掩码缺失处保留 null。PM2.5/NO 测试使用冻结 peak_1 案例，其余用该划分前 72 小时", "目标浓度单位", shards),
        ("C09", "预测性能", "十模型动态排行榜", SUMMARY+"；"+SKILL,
         "model_name→类别，mae/rmse/r2/rmse_skill→排序值，n→样本数", "单污染物、单方案、单划分",
         "全划分正式指标，误差升序，R²/Skill 降序", "MAE/RMSE 为目标单位，R²/Skill 无量纲", "performance/metrics.json"),
        ("C10", "预测性能", "跨污染物 Skill", SKILL+"；"+SUMMARY,
         "target_pollutant/model_name→矩阵坐标，rmse_skill→色值，rmse→提示", "单方案、单划分",
         "与 C02 同色域。按相同配置的 Persistence 归一化", "Skill 无量纲", "performance/metrics.json"),
        ("C11", "预测性能", "观测与预测散点", PRED_FILES+"；"+HOURLY,
         "timestamp→配对键，y_true/y_pred→横/纵坐标", "单模型、单污染物、单方案、单划分",
         "仅逐时有效观测，等范围横纵轴", "目标浓度单位", shards),
        ("C12", "预测性能", "误差分布箱线图", PRED_FILES,
         "timestamp/y_true/y_pred/model_name→按模型统计 y_true−y_pred", "单污染物、单方案、全划分有效时刻",
         "线性插值计算 Q1、中位数和 Q3；须线为落在 Q1−1.5 IQR、Q3+1.5 IQR 内的最小和最大实测误差", "目标浓度单位", shards),
    ]
    return [dict(id=i, page=page, title=title, source=src, fields=fields, filters=filt, aggregation=agg,
                 unit=unit, scope=common, output=dest, status="完整") for i,page,title,src,fields,filt,agg,unit,dest in docs]


def validate(root: Path, out: Path):
    original = tables(root)
    exported = pd.DataFrame(read(out/"performance/metrics.json")["rows"])
    pd.testing.assert_frame_equal(original, exported)
    home = read(out/"overview/skill.json")
    assert home["rows"] == original.query("imputation == 'ensemble' and split == 'test'").to_dict("records")
    errors = {metric: 0.0 for metric in ["mae", "rmse", "r2", "skill"]}
    hourly = pd.read_csv(root/HOURLY, parse_dates=["timestamp"]).set_index("timestamp")
    mask = pd.read_csv(root/MASK, parse_dates=["timestamp"]).set_index("timestamp")
    assert hourly.index.is_unique and mask.index.equals(hourly.index)
    groups = 0
    for target in TARGETS:
        var = target.replace(".", "_")
        cols = ["model_name", "imputation_id", "split", "timestamp", "observed", "y_true", "y_pred"]
        frame = pd.read_parquet(root/PERF/"predictions"/f"{target.replace('.', '')}.parquet", columns=cols)
        assert not frame.duplicated(["model_name", "imputation_id", "split", "timestamp"]).any()
        for (version, split), formal in original.loc[original.pollutant.eq(target)].groupby(["imputation", "split"]):
            shard = read(shard_path(out, target, version, split))
            grid = hourly.loc[hourly.split.eq(split), var]
            assert pd.DatetimeIndex(shard["timestamps"]).equals(grid.index)
            np.testing.assert_allclose(np.array(shard["observed"], dtype=float), grid.values, rtol=0, atol=0, equal_nan=True)
            assert np.array_equal(mask.loc[grid.index, var], grid.notna())
            scope = frame[(frame.imputation_id==version) & (frame.split==split)]
            assert scope.observed.all()
            np.testing.assert_allclose(scope.y_true, hourly.loc[scope.timestamp,var], rtol=0, atol=1e-12)
            source = matrix(grid.index, scope)
            true = grid.dropna()
            baseline = np.array(shard["predictions"]["Persistence"], dtype=float)[grid.notna()]
            persist_rmse = np.sqrt(np.mean(np.square(true-baseline)))
            if version == "ensemble":
                members = frame[frame.imputation_id.str.startswith("mice_") & frame.split.eq(split)]
                grouped = members.groupby(["timestamp","model_name"]).y_pred
                assert (grouped.size()==5).all()
                ensemble = grouped.mean().unstack().reindex(index=grid.index, columns=MODELS)
                np.testing.assert_allclose(ensemble, source, rtol=1e-12, atol=1e-12, equal_nan=True)
            for row in formal.itertuples():
                prediction = np.array(shard["predictions"][row.model], dtype=float)
                assert np.array_equal(np.isfinite(prediction), grid.notna()) and len(true)==row.n
                np.testing.assert_allclose(source[row.model], prediction, rtol=0, atol=0, equal_nan=True)
                error = true-prediction[grid.notna()]
                np.testing.assert_allclose(shard["boxes"][row.model], box(error), rtol=0, atol=1e-12)
                rmse = np.sqrt(np.mean(error**2))
                for metric,value in dict(mae=np.mean(abs(error)), rmse=rmse,
                                         r2=1-np.sum(error**2)/np.sum((true-true.mean())**2),
                                         skill=1-rmse/persist_rmse).items():
                    delta = abs(value-getattr(row,metric))
                    assert delta < 1e-9, (target,version,split,row.model,metric,delta)
                    errors[metric] = max(errors[metric],float(delta))
                groups += 1
    return {"formal_groups_checked":groups, "test_groups_checked":100, "prediction_shards":20,
            "max_absolute_difference":errors, "tolerance":1e-9, "observed_mask_and_hourly_grid":"passed",
            "ensemble_equals_five_member_prediction_mean":"passed","box_whiskers":"passed"}
