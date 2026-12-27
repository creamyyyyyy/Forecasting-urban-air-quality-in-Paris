"""Read-only discovery of signed formal inputs for the E5 supplement."""
from functools import cache
from importlib.metadata import version
import platform

from e4_models import (ROOT, PM, E4, FEAT, FROZEN, SUPPORTED_TARGETS, VERSIONS, UNITS,
                       csv, read, rel, key, torch, np, pd, require, labels, raw, foldprep,
                       joblib, digest, save_json, lightgbm)
from src.data.features import calendar, windows
from src.models import baselines
from stage2 import yaml

OUT = ROOT / "outputs/stage9_5_e5_lstm_lightgbm"
AUD = OUT / "preflight"
TARGETS = list(SUPPORTED_TARGETS)
POLICY = yaml.safe_load((ROOT / "configs/core.yaml").read_bytes())["experiment"]
HOUR = pd.Timedelta(hours=1)
FINAL = E4 / "final/all_pollutants_predictions.parquet"
BOUNDS = ("fit_start", "fit_end", "internal_val_start", "internal_val_end", "prediction_start", "prediction_end")
fingerprint = cache(digest)
frame = cache(raw)


@cache
def sample(t):
    return labels(frame(), t)


def partner(t):
    delivery = ROOT / "partner_delivery"
    return (delivery / "pm2-5-mean-mice-e1-mean-15/outputs/e2_baselines"
            if t == "PM2.5" else delivery / t)


def checkpoints(t, v):
    return partner(t) / "checkpoints" / v / "LSTM"


def a3(t, v, task):
    root = PM if t == "PM2.5" else E4 / "core" / t
    return root / "tasks" / v / task


def treefile(t, v):
    return (FEAT if t == "PM2.5" else partner(t) / "features") / v / "tree.parquet"


def base_prediction(t, v):
    f = pd.read_parquet(checkpoints(t, v) / "predictions.parquet")
    if "timestamp" in f.columns:
        f = f.set_index("timestamp")
    return f.sort_index()


def official(t, v, model):
    return pd.read_parquet(FINAL, filters=[("target_pollutant", "=", t), ("imputation_id", "=", v),
                                           ("model_name", "=", model)]).set_index("timestamp").sort_index()


def fold_source(t, v, i):
    task = f"fold{i}"
    prep = foldprep(v, task)
    manifest = read(prep.parent / "manifest.json")
    dest = a3(t, v, task)
    if t == "PM2.5":
        return manifest["summary"], prep, ROOT / manifest["features"]
    meta = read(dest / "settings.json")
    require(all(meta[k] == manifest["summary"][k] for k in BOUNDS), "E4/PM boundaries differ")
    return meta, prep, dest / "residual_inputs.parquet"


def aligned(f, g):
    require(f.index.is_unique and f.index.equals(g.index), "Timestamp coverage differs")
    for name in ("y_true", "forecast_origin", "split"):
        np.testing.assert_array_equal(f[name], g[name])


def check(path, expected):
    require(fingerprint(path) == expected, f"SHA-256 mismatch: {path}")


def preflight():
    AUD.mkdir(exist_ok=True, parents=True)
    save_json(AUD / "preflight_audit.json", dict(passed=False, status="running"))
    inputs = {}
    def register(path, expected=None):
        if expected is not None:
            check(path, expected)
        inputs[rel(path)] = fingerprint(path)
        return rel(path)

    for path in ["configs/core.yaml", "scripts/e5_preflight.py", "scripts/16_e5_lstm_lightgbm.py",
                 "scripts/e4_models.py", "src/models/baselines.py", "src/data/features.py",
                 "src/data/imputation.py", "data/processed/hourly_cleaned.csv",
                 "data/processed/observed_mask.csv","outputs/core_formal/preparation/freeze.json"]:
        register(ROOT / path)
    register(FINAL)
    require(torch.__version__ == FROZEN["torch"] and lightgbm.__version__ == FROZEN["lightgbm"]
            and platform.python_version() == FROZEN["python"], "Frozen runtime mismatch")
    for package, ver in FROZEN["versions"].items():
        require(version(package) == ver, package)
    inv, reuse, matrix, folds, mapping = [], [], [], [], []
    tree_seconds = 0.
    for t in TARGETS:
        config = partner(t) / "configs/frozen.json"
        cfg = read(config)
        register(config)
        check(ROOT / "src/models/baselines.py", cfg["model_code_sha256"])
        require(POLICY == cfg["config"]["experiment"], "LSTM policy")
        for v in VERSIONS:
            ck = checkpoints(t, v)
            stamp = read(ck / "complete.json")
            require(stamp["keys"] == [v, "LSTM", "final"] and stamp["config_id"] == cfg["config_id"], "Final LSTM identity")
            register(ck / "complete.json")
            for name, sha in stamp["files"].items():
                register(ck / name, sha)
            base = base_prediction(t, v)
            observed = sample(t).query("split != 'train'")
            aligned(base, observed)
            ref = official(t, v, "LSTM")
            aligned(base, ref)
            require(base.is_observed.all() and np.isfinite(base.y_pred_raw).all(), "Observed raw predictions")
            np.testing.assert_array_equal(base.y_pred, base.y_pred_raw.clip(lower=0))
            np.testing.assert_allclose(base[["y_pred_raw","y_pred"]], ref[["y_pred_raw","y_pred"]], rtol=0, atol=1e-10)
            xs = FEAT / v / "input_scaler.joblib"
            ys = treefile(t, v).with_name("target_scaler.joblib")
            schema_path = a3(t, v, "a3") / "settings.json"
            reg = read(schema_path)
            register(schema_path, read(schema_path.parent/"done.json")["files"][rel(schema_path)])
            require(reg["parameters"] == FROZEN["residual_params"], "Residual parameters")
            tree_seconds += read(schema_path.parent / "done.json")["train_sec"]
            for j, col in enumerate(reg["features"]):
                mapping.append(dict(target=t,version=v,position=j,a3=col,e5=col,
                                    source={"y_pred_base_raw":"raw LSTM", "predicted_change":"raw LSTM - lag1"}.get(col,"frozen A3")))
            train_src = (partner(t) if t=="PM2.5" else ROOT/"partner_delivery")/"reproduce/train.py"
            sources = dict(config=rel(config), implementation=rel(ROOT/"src/models/baselines.py"),
                           training_source=register(train_src), final_weight=rel(ck/"model.pt"),
                           input_scaler=register(xs), target_scaler=register(ys),
                           validation_test_raw=rel(ck/"predictions.parquet"), epoch_log=rel(ck/"epochs.csv"),
                           final_tree=register(treefile(t,v)))
            for asset, path in sources.items():
                reuse.append(dict(target=t,version=v,asset=asset,status="可直接复用",source=path))
            require(not list(ck.parent.glob("fold*/**/*LSTM*")), "Review possible historical LSTM OOF assets")
            for asset, state in [("OOF predictions and weights","需要新增训练"),("A3 residual fit","需要新增训练"),
                                 ("LSTM fold windows","可通过已有资产推导"),("train fitted predictions","缺失且无法恢复" if not (ck/"model.pt").exists() else "可通过已有资产推导")]:
                reuse.append(dict(target=t,version=v,asset=asset,status=state,source=sources["final_weight"] if asset.startswith("train fitted") else "见 fold_inventory.csv"))
            inv.append(dict(target=t,version=v,**sources,n_validation=sum(base.split=="validation"),
                            n_test=sum(base.split=="test"),raw_negative=int((base.y_pred_raw<0).sum()),
                            train_predictions_saved=False,oof_weights_saved=False,oof_predictions_saved=False))
            previous_end = None
            hours = frame().query("split=='train'").index
            for i in (1,2,3):
                meta, prep, feat = fold_source(t,v,i)
                a,b,c,d,e,f = [pd.Timestamp(meta[k]) for k in BOUNDS]
                require(a==hours[0] and a<b and b+HOUR==c<=d and d+HOUR==e<=f<=hours[-1]
                        and (i!=3 or f==hours[-1]) and (previous_end is None or previous_end+HOUR==e), "Fold boundaries")
                previous_end = f
                shared = read(prep.parent/"manifest.json")
                imp, sx, _ = joblib.load(prep)
                require(imp.fit_start==a and imp.fit_end==b and imp.seed==FROZEN["settings"][v]["imputation_seed"]
                        and sx.n_samples_seen_==len(hours[(hours>=a)&(hours<=b)]), "Fold preprocessing scope")
                record_file = (prep.parent/"manifest.json" if t=="PM2.5" else a3(t,v,f"fold{i}")/"settings.json")
                register(record_file)
                hashes = read(a3(t,v,f"fold{i}")/"done.json")["files"]
                register(prep,shared["files"][rel(prep)])
                register(feat,hashes[rel(feat)])
                features = pd.read_parquet(feat)
                require(features.index.equals(sample(t).loc[e:f].index) and list(features)==reg["features"], "OOF A3 alignment")
                fit_n=len(sample(t).loc[a:b])
                folds.append(dict(target=t,version=v,fold=i,preprocessor=rel(prep),a3_matrix=rel(feat),
                                  split_record=rel(record_file),**{k:meta[k] for k in BOUNDS}, n_fit=fit_n,
                                  n_internal=len(sample(t).loc[c:d]), n_oof=len(features),
                                  historical_cpu_sec=stamp["train_time_sec"]*fit_n/stamp["n_train"]))
            matrix.append(dict(target=t,version=v,main=v=="mean",train_oof=3,train_residual=1,final_lstm=0))
        matrix.append(dict(target=t,version="ensemble",main=True,train_oof=0,train_residual=0,final_lstm=0))
    for name, rows in [("preflight/lstm_asset_inventory",inv),("preflight/reuse_plan",reuse),
                       ("preflight/fold_inventory",folds),("preflight/a3_feature_mapping",mapping),("experiment_matrix",matrix)]:
        csv(OUT/(name+".csv"),pd.DataFrame(rows))
    freeze=dict(inputs=inputs,policy=POLICY,lstm=cfg["model_specs"]["lstm"],residual=reg["parameters"],
                environment=dict(python=platform.python_version(),torch=torch.__version__,lightgbm=lightgbm.__version__),
                units=UNITS,folds=folds,aggregation="timestamp mean after per-member clipping")
    save_json(OUT/"freeze.json",freeze)
    estimate=sum(r["historical_cpu_sec"] for r in folds)+tree_seconds
    msg=(f"# E5.1 前置审计\n\n30 组正式 LSTM 的权重、配置、Scaler、逐轮日志和验证及测试原始预测已定位。"
         f"逐时标签、起报时刻、截断值及正式预测通过核验。三折边界取自原 A3 回执。"
         f"18 套折内输入预处理器跨目标共享，90 份目标级 A3 矩阵按顺序核验。\n\n"
         f"缺少 LSTM OOF 权重和预测；伙伴 Stacking 的折内模型为 RF、GBM。训练内拟合预测未单独保存，E5 无需生成。"
         f"正式预算为 90 次折内 LSTM、0 次最终 LSTM、30 次残差 LightGBM。按每个伙伴 LSTM 实际训练时间乘折内有效训练样本比例，"
         f"加原 30 次 A3 残差拟合耗时，串行预计 {estimate/60:.1f} 分钟，不含 I/O 与审计，早停轮数及机器速度会影响实际耗时。\n\n"
         f"采用 24×26 输入（10 项测量、6 项日历、10 项缺失标记），显式输出 Dropout 0.2。"
         f"两个基础预测相关列保留 A3 通用列名，替换基础预测并重算变化量。CO 保留源单位待定标记。"
         f"\n\n矩阵列出 30 个单版本及 5 个集成；主比较使用 mean 和 ensemble。"
         f"Smoke 使用 PM2.5 mean 完整三折，隔离于 smoke/，通过后等待人工确认。\n")
    (AUD/"preflight_report.md").write_text(msg,encoding="utf8")
    save_json(AUD/"preflight_audit.json",dict(passed=True,freeze_sha256=digest(OUT/"freeze.json"),
             combinations=len(inv),folds=len(folds),train_seconds_estimate=estimate))
    print(f"Preflight passed: {len(inv)} final baselines, {len(folds)} folds; estimated {estimate/60:.1f} minutes.")

