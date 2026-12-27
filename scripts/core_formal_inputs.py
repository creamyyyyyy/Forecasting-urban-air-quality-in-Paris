"""Full-data contract shared by the stage-seven runner and its read-only preflight."""
from dataclasses import asdict
import hashlib
import importlib
from importlib.metadata import version as package_version
import json
import platform
import sys

from stage2 import ROOT, digest, joblib, np, pd, publish, save_json, yaml
from stage4_runtime import lightgbm, torch
from src.data.features import samples as build_samples
from src.models.informer import InformerConfig
from src.training.hybrid import expanding_blocks, regressor_params

hybrid = importlib.import_module("07_train_hybrid")
base = hybrid.base_pipeline
read = base.read_json
rel = hybrid.relative
OUT = ROOT/"outputs/core_formal"
CFG = ROOT/"configs/core.yaml"
FEAT = ROOT/"outputs/features"
IMP = ROOT/"outputs/imputation"
VERSIONS = ["mean"] + [f"mice_{i:02}" for i in range(1, 6)]
MODELS = {"A1":"Informer", "A2":"Informer-LightGBM-base-only", "A3":"Informer-LightGBM"}


def key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    publish(path, lambda p: frame.to_csv(p, index=False, encoding="utf-8", date_format="%Y-%m-%dT%H:%M:%S"))


def raw_frame():
    return pd.read_csv(ROOT/"data/processed/hourly_cleaned.csv", index_col="timestamp", parse_dates=True)


def tasks():
    return [(v, t) for v in VERSIONS for t in ["base","fold1","fold2","fold3","a3"]+
            (["a2"] if v != "mean" else [])]


def settings(core, info, version):
    return dict(model=asdict(InformerConfig(enc_in=len(info["measurement_channels"]), dec_in=len(info["measurement_channels"]))),
                model_seed=42, epoch_cap=30, batch_size=32, lr=.001, optimizer="Adam", loss="MSE",
                calendar_month_divisor=12, channels=info["measurement_channels"], experiment=core["experiment"],
                mode="full", imputation_id=version, imputation_seed=None if version=="mean" else 41+int(version[-2:]))


def inspect():
    core = yaml.safe_load(CFG.read_bytes())
    exp = core["experiment"]
    require(exp == dict(lookback_hours=24, horizon_hours=1, split_fractions=[.64,.16,.20], model_seed=42,
            imputation_seeds=list(range(42,47)), oof_folds=3, max_epochs=30, patience=5,
            device="cpu", max_threads=4, dataloader_workers=0), "Frozen experiment mismatch")
    prior, info = read(IMP/"run_config.json"), read(FEAT/"summary.json")
    require(prior["mode"] == info["mode"] == "full" and set(info["versions"]) == set(VERSIONS), "Full inputs required")
    frame = raw_frame()
    manifest, counts = build_samples(frame)
    pd.testing.assert_frame_equal(manifest, pd.read_parquet(FEAT/"samples.parquet"))
    require(counts == info["counts"], "Sample counts disagree")
    paths = [CFG, FEAT/"samples.parquet", FEAT/"summary.json", IMP/"run_config.json", IMP/"observed_mask.parquet",
             ROOT/"outputs/data_audit/split_indices.json", ROOT/"data/processed/observed_mask.csv",
             ROOT/"data/processed/hourly_cleaned.csv", FEAT/"sequence_context.npz"]
    for r in read(ROOT/"outputs/data_audit/source_check.json")["files"]:
        p = ROOT/"data/raw"/r["file"]
        require(hashlib.md5(p.read_bytes()).hexdigest()==core["data"]["published_md5"][p.name]
                and digest(p)==r["sha256"], f"Raw file changed: {p}")
        paths.append(p)
    for p in paths:
        if p.name in prior["sha256"]:
            require(digest(p)==prior["sha256"][p.name], str(p))
    for file in [ROOT/"src/data/features.py",ROOT/"scripts/04_build_features.py",ROOT/"src/data/imputation.py",
                 ROOT/"scripts/stage2.py",IMP/"observed_mask.parquet"]:
        require(digest(file)==(info["inputs"] | prior["sha256"])[file.name], str(file))
        paths.append(file)
    observed = frame[info["measurement_channels"]].notna()
    pd.testing.assert_frame_equal(observed, pd.read_parquet(IMP/"observed_mask.parquet"))
    pd.testing.assert_frame_equal(observed, pd.read_csv(ROOT/"data/processed/observed_mask.csv",index_col=0,parse_dates=True))
    bounds = read(ROOT/"outputs/data_audit/split_indices.json")["splits"]
    train = frame[frame.split=="train"]
    require(len(train)==prior["fit_rows"] and str(train.index[0])==prior["fit_first"] and
            str(train.index[-1])==prior["fit_last"], "Fit interval mismatch")
    splits = []
    for split, group in frame.groupby("split", sort=False):
        b = bounds[split]
        require(group.index.equals(frame.index[b["start_index"]:b["stop_index_exclusive"]]), "Split mismatch")
        idx = manifest.index[manifest.split.eq(split)]
        splits.append(dict(split=split, start=str(group.index[0]), end=str(group.index[-1]),
                           hours=len(group), observed=group.y_true.count(), effective=len(idx),
                           eligible_timestamp_sha256=hashlib.sha256("\n".join(idx.astype(str)).encode()).hexdigest()))
    folds = []
    for fid, interval in enumerate(expanding_blocks(train.index), 1):
        row = dict(fold_id=fid)
        for name, hours in zip(["fit","internal_val","oof"], interval):
            row.update({name+"_start":str(hours[0]), name+"_end":str(hours[-1]),
                        "n_"+name:int(manifest.index.isin(hours).sum())})
        folds.append(row)
    for v in VERSIONS:
        _, _, _, _, _, checked = base.audited_inputs(core, CFG, "full", v)
        stamp = read(FEAT/v/"manifest.json")
        cache = IMP/"checkpoints"/info["stage2_key"]
        ck = read(cache/(v+".json"))
        require(ck["key"]==info["stage2_key"] and stamp["provenance"]["seed"]==prior["seeds"][v]
                ==settings(core,info,v)["imputation_seed"], "Invalid imputation identity")
        imputer = joblib.load(cache/(v+".joblib"))
        require(imputer.fit_start==train.index[0] and imputer.fit_end==train.index[-1] and
                imputer.seed==prior["seeds"][v], "Imputer fit or seed mismatch")
        for name, sha in ck["files"].items():
            p = (cache if name.endswith(".joblib") else IMP)/name
            require(digest(p)==sha, str(p))
            paths.append(p)
            if name.endswith(".parquet"):
                filled = pd.read_parquet(p)
                pd.testing.assert_index_equal(filled.index, observed.index)
                np.testing.assert_array_equal(filled.to_numpy()[observed], frame[observed.columns].to_numpy()[observed])
        tree = pd.read_parquet(FEAT/v/"tree.parquet")
        pd.testing.assert_index_equal(tree.index, manifest.index)
        require(list(tree)==stamp["tree_columns"] and digest(FEAT/v/"tree.parquet")==stamp["outputs"]["tree.parquet"],
                f"Tree schema or digest mismatch: {v}")
        paths.extend([ROOT/p for p in checked] + [FEAT/v/"tree.parquet",FEAT/v/"manifest.json",cache/(v+".json")])
    return hybrid.hashes(sorted(set(paths))), pd.DataFrame(splits), pd.DataFrame(folds)


def freeze(shared):
    scripts = ["06_train_informer.py","07_train_hybrid.py","stage4_runtime.py","08_core_formal.py",
               "core_formal_inputs.py","core_formal_models.py","core_formal_results.py"]
    source = [ROOT/"scripts"/n for n in scripts] + [ROOT/"src/training/hybrid.py",ROOT/"src/evaluation/retention.py",
              ROOT/"src/models/informer.py", *sorted((ROOT/"src/models/informer2020").glob("*.py"))]
    versions = {n:package_version(n) for n in ("numpy","pandas","scipy","scikit-learn","joblib","pyarrow","pyyaml")}
    return dict(mode="full", shared_id=key(shared), source=hybrid.hashes(source), versions=versions,
                python=platform.python_version(), torch=str(torch.__version__), lightgbm=lightgbm.__version__,
                residual_params=regressor_params(42,4), settings={v:settings(yaml.safe_load(CFG.read_bytes()),
                read(FEAT/"summary.json"),v) for v in VERSIONS}, fold_policy="last fifth internal validation, keep best without refit")


def prepare(partner=None):
    shared, splits, folds = inspect()
    if partner:
        require(read(partner)==shared, "Partner and local shared fingerprints differ")
    frozen = freeze(shared)
    dest = OUT/"preparation"
    dest.mkdir(parents=True, exist_ok=True)
    lock = dest/"freeze.json"
    if lock.exists() and any((OUT/"tasks").glob("*/*/state.json")):
        require(read(lock)==frozen, "Existing formal tasks have a different freeze")
    save_json(lock, frozen)
    save_json(dest/"shared_sha256.json",shared)
    save_json(dest/"environment.json",dict(platform=platform.platform(), cpu=platform.processor(), executable=sys.executable,
                                          threads=4, workers=0, device="cpu", config_id=key(frozen)))
    csv(dest/"sample_counts.csv", splits)
    csv(dest/"oof_plan.csv",folds)
    csv(dest/"task_list.csv", pd.DataFrame(tasks(), columns=["imputation_id","task"]))
    print("shared_id",key(shared),"files",len(shared),"config_id",key(frozen))
    print(splits.to_string(index=False), folds.to_string(index=False), sep="\n")
    return frozen
