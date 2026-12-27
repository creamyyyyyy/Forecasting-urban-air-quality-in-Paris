"""Train one Informer version using frozen stage-three artifacts, with per-epoch resume."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

from stage2 import ROOT, digest, joblib, np, pd, publish, save_json, threadpool_limits, yaml
from stage4_runtime import torch
from src.data.features import calendar
from src.evaluation.retention import RunRecorder, scores
from src.models.informer import Informer, InformerConfig


def read_json(path):
    return json.loads(path.read_bytes())


def audited_inputs(core, config_file, mode, version):
    sub = "smoke" if mode == "smoke" else ""
    inputs = ROOT / "outputs/features" / sub
    imputation = ROOT / "outputs/imputation" / sub
    info = read_json(inputs/"summary.json")
    prior = read_json(imputation/"run_config.json")
    if prior["config"] != core or info["stage2_key"] != hashlib.sha256(
            json.dumps(prior, sort_keys=True).encode()).hexdigest():
        raise ValueError("Feature and imputation configurations disagree")
    bundle = inputs / version
    stamp = read_json(bundle/"manifest.json")
    if stamp["provenance"]["key"] != info["feature_key"]:
        raise ValueError("Feature version mismatch")
    stem = "mean_imputed" if version == "mean" else version.replace("mice_", "mice_imputed_")
    values_file = imputation / (stem+".parquet")
    cleaned = ROOT / core["data"]["processed_dir"] / "hourly_cleaned.csv"
    checks = {bundle / name: sha for name, sha in stamp["outputs"].items() if name != "tree.parquet"}
    checks.update({inputs/"samples.parquet": info["inputs"]["samples.parquet"],
                   values_file: stamp["provenance"]["imputed_sha256"], cleaned:prior["sha256"][cleaned.name],
                   config_file:prior["sha256"][config_file.name]})
    for p, sha in checks.items():
        if digest(p) != sha:
            raise ValueError(f"Upstream digest mismatch: {p}")
    samples = pd.read_parquet(inputs/"samples.parquet")
    frame = pd.read_csv(cleaned, index_col="timestamp", parse_dates=True)
    values = pd.read_parquet(values_file)
    indices = samples.target_position.to_numpy()
    raw_labels = frame.loc[samples.index]
    assert samples.index.is_unique and samples.index.is_monotonic_increasing
    assert raw_labels.target_observed.all() and raw_labels.split.equals(samples.split)
    np.testing.assert_array_equal(raw_labels.y_true, samples.y_true)
    np.testing.assert_array_equal(values.index[indices], samples.index)
    assert list(values) == info["measurement_channels"] and list(values)[info["target_channel"]] == "PM2_5"
    xs, ys = (joblib.load(bundle / (name+"_scaler.joblib")) for name in ("input","target"))
    fit = values.loc[prior["fit_first"]:prior["fit_last"]]
    assert (frame.loc[fit.index,"split"] == "train").all() and fit.index[-1] < samples[samples.split=="validation"].index.min()
    np.testing.assert_allclose(xs.data_min_, fit.min())
    np.testing.assert_allclose(xs.data_max_, fit.max())
    fit_labels = frame.loc[fit.index,"y_true"].dropna()
    np.testing.assert_allclose([ys.data_min_[0],ys.data_max_[0]], [fit_labels.min(),fit_labels.max()])
    assert xs.n_samples_seen_ == len(fit) and ys.n_samples_seen_ == len(fit_labels)
    with np.load(bundle/"sequence.npz") as seq, np.load(inputs/"sequence_context.npz") as context:
        x, y = seq["x"], seq["y_scaled"]
        h, target = context["history_calendar"], context["target_calendar"]
    scaled = xs.transform(values).astype(np.float32)
    marks = calendar(values.index).to_numpy(np.float32)
    for lag in range(1,25):
        assert ((samples.index-values.index[indices-lag]) == pd.Timedelta(hours=lag)).all()
        np.testing.assert_array_equal(x[:,-lag], scaled[indices-lag])
        np.testing.assert_allclose(h[:,-lag], marks[indices-lag])
    np.testing.assert_allclose(target, marks[indices])
    np.testing.assert_allclose(ys.inverse_transform(y).ravel(), samples.y_true, atol=1e-5)
    h[:,:,4] /= 12
    target[:,4] /= 12
    assert all(np.isfinite(v).all() for v in (x,h,target,y))
    checks[inputs/"sequence_context.npz"] = digest(inputs/"sequence_context.npz")
    return (samples, tuple(torch.from_numpy(a) for a in (x,h,target,y[:,:,None])), ys, info, prior,
            {p.relative_to(ROOT).as_posix():sha for p,sha in checks.items()})


def predict(model, arrays, ids, seed):
    model.eval()
    results = []
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        for batch in ids.split(32):
            # Hold the ProbSparse sampling pattern fixed across batches and validation epochs.
            torch.manual_seed(seed)
            results.append(model(*(a[batch] for a in arrays[:3])))
    return torch.cat(results)


def preflight(config, arrays, train_ids, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Informer(config)
        batch = train_ids[:4]
        x, h, target, y = (a[batch] for a in arrays)
        dec, marks = model.decoder_inputs(x,h,target)
        assert torch.equal(dec[:,:12],x[:,-12:]) and not dec[:,12:].any()
        assert torch.equal(marks[:,12],target)
        out = model(x,h,target)
        assert out.shape == y.shape == (4,1,1)
        loss = (out-y).square().mean()
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in gradients)
        norm = float(torch.sqrt(sum(g.square().sum() for g in gradients)))
        assert norm > 0
        # Replace the target and later measurement rows while keeping calendars fixed.
        # The production input signature contains only the 24 preceding rows.
        timeline = torch.cat([x, torch.ones_like(x[:,:3])],dim=1)
        history = (timeline[:,:24],h,target,y)
        ids = torch.arange(len(x))
        before = predict(model,history,ids,seed)
        timeline[:,24:] = -99999
        after = predict(model,(timeline[:,:24],h,target,-99999*y),ids,seed)
        torch.testing.assert_close(before,after,rtol=0,atol=0)
        return dict(encoder=list(x.shape), decoder=list(dec.shape), output=list(out.shape),
                    gradient_l2=norm, mse=float(loss.detach()), future_perturbation_max_abs_delta=float((before-after).abs().max()))


def train(args):
    config_file = ROOT / args.config
    core = yaml.safe_load(config_file.read_bytes())
    policy = core["experiment"]
    mode = "smoke" if args.smoke else "full"
    seed = policy["model_seed"]
    samples, arrays, ys, info, prior, hashes = audited_inputs(core,config_file,mode,args.imputation_id)
    config = InformerConfig(enc_in=arrays[0].shape[-1],dec_in=arrays[0].shape[-1])
    assert (config.seq_len,config.pred_len) == (policy["lookback_hours"],policy["horizon_hours"])
    epochs = 5 if args.smoke else policy["max_epochs"]
    train_ids, val_ids = [torch.from_numpy(np.flatnonzero(samples.split == split)) for split in ("train","validation")]
    torch.set_num_threads(policy["max_threads"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    source = ROOT/"src/models"
    files = [Path(__file__),source/"informer.py",ROOT/"src/evaluation/retention.py",
             *sorted((source/"informer2020").glob("*.py"))]
    settings = dict(model=asdict(config), experiment=policy, mode=mode, imputation_id=args.imputation_id,
                    imputation_seed=prior["seeds"][args.imputation_id], feature_key=info["feature_key"],
                    model_seed=seed, batch_size=32, lr=.001, optimizer="Adam", loss="MSE",epoch_cap=epochs,
                    upstream_commit="29f2a739226a509202a092b464163da81fa74960", torch=str(torch.__version__),
                    calendar=info["calendar"],calendar_month_divisor=12,channels=info["measurement_channels"],
                    target_channel=info["target_channel"], inputs=hashes,
                    source_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files})
    key = hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    out = ROOT/"outputs/informer"/mode/args.imputation_id/key[:16]
    out.mkdir(parents=True,exist_ok=True)
    manifest = out/"manifest.json"
    if manifest.exists() and args.resume:
        cache = read_json(manifest)
        if cache["config_id"] != key or any(digest(ROOT/p)!=v for p,v in cache["files"].items()):
            raise ValueError("Completed checkpoint checksum mismatch")
        print("verified completed run",out.relative_to(ROOT))
        return
    if manifest.exists():
        raise FileExistsError(f"Completed run exists. Use --resume to verify {out}")
    proof = preflight(config,arrays,train_ids,seed)
    save_json(out/"preflight.json", proof)
    save_json(out/"hyperparameters.json",settings)
    tags = dict(run_id="stage5_"+mode+"_"+key[:16],experiment_id=mode+"_"+args.imputation_id+"_Informer",
                model_name="Informer",imputation_method="Mean" if args.imputation_id=="mean" else "MICE",
                imputation_id=args.imputation_id,imputation_seed=settings["imputation_seed"],seed=seed,
                fold_id=None,split="validation",config_id=key,mode=mode)
    rec = RunRecorder(ROOT/"outputs/visualization_data",**tags)
    model = Informer(config)
    opt = torch.optim.Adam(model.parameters(),lr=settings["lr"])
    statefile = out/"last.pt"
    history, best, best_epoch = [], float("inf"), 0
    started = datetime.now(timezone.utc).isoformat()
    if statefile.exists():
        if not args.resume:
            raise FileExistsError("Partial run exists. Resume with --resume")
        state=torch.load(statefile,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        history,best,best_epoch,best_weights,started=(state[k] for k in ("history","best","best_epoch","best_weights","started"))
    for epoch in range(len(history)+1,epochs+1):
        if history and len(history)-best_epoch >= policy["patience"]:
            break
        timer = perf_counter()
        model.train()
        total = 0.
        for batch in train_ids[torch.randperm(len(train_ids))].split(32):
            opt.zero_grad(set_to_none=True)
            estimate=model(*(a[batch] for a in arrays[:3]))
            loss=(estimate-arrays[3][batch]).square().mean()
            loss.backward()
            opt.step()
            total += float(loss.detach())*len(batch)
        val_loss=float((predict(model,arrays,val_ids,seed)-arrays[3][val_ids]).square().mean())
        if not np.isfinite([total,val_loss]).all():
            raise ValueError("Nonfinite epoch loss")
        if val_loss < best:
            best, best_epoch, best_weights = val_loss, epoch, deepcopy(model.state_dict())
        history.append(dict(epoch=epoch,train_loss=total/len(train_ids),val_loss=val_loss,
                            loss_name="MSE",loss_scale="target_train_MinMax",learning_rate=opt.param_groups[0]["lr"],
                            epoch_time_sec=perf_counter()-timer,n_train=len(train_ids),n_val=len(val_ids)))
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),history=history,
                   best=best,best_epoch=best_epoch,best_weights=best_weights,started=started)
        publish(statefile,lambda p: torch.save(state,p))
        rec.epochs(history)
        print(epoch,history[-1]["train_loss"],val_loss,history[-1]["epoch_time_sec"],flush=True)
    best_path=out/"best.pt"
    publish(best_path,lambda p:torch.save(dict(model=best_weights,epoch=best_epoch,config_id=key,model_config=asdict(config)),p))
    model.load_state_dict(torch.load(best_path,map_location="cpu",weights_only=True)["model"])
    t=perf_counter()
    scaled=predict(model,arrays,val_ids,seed)
    raw=ys.inverse_transform(scaled.numpy().reshape(-1,1)).ravel()
    infer_sec=perf_counter()-t
    np.testing.assert_allclose(float((scaled-arrays[3][val_ids]).square().mean()),best,rtol=1e-6)
    rows=samples.iloc[val_ids.numpy()][["forecast_origin","y_true"]].assign(y_pred_raw=raw,is_observed=True)
    pred_path=rec.evaluation(rows)
    pred=pd.read_parquet(pred_path)
    np.testing.assert_allclose(pred.y_true,rows.y_true)
    stats=scores(pred.y_true,pred.y_pred)
    stopped=len(history)-best_epoch>=policy["patience"]
    summary=dict(**tags,stage="final",training_started_utc=started,training_finished_utc=datetime.now(timezone.utc).isoformat(),
                 actual_epochs=len(history),best_epoch=best_epoch,early_stop_epoch=len(history) if stopped else None,
                 stop_reason="patience" if stopped else "epoch_cap",best_val_mse_scaled=best,
                 train_time_sec=sum(r["epoch_time_sec"] for r in history),inference_time_sec=infer_sec,
                 timing_scope="epoch sum including validation; excludes preprocessing, persistence and preflight",
                 fit_start=prior["fit_first"],fit_end=prior["fit_last"],validation_start=prior["validation_first"],
                 validation_end=prior["validation_last"],n_train=len(train_ids),n_val=len(val_ids),
                 parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),device="cpu",
                 threads=torch.get_num_threads(),workers=0,unit="µg/m³",model_file=str(best_path.relative_to(ROOT)),
                 config_file=str((out/"hyperparameters.json").relative_to(ROOT)),**stats)
    save_json(out/"run_summary.json",summary)
    outputs=[out/"preflight.json",out/"hyperparameters.json",statefile,best_path,out/"run_summary.json",
             rec.epochs(history),pred_path,rec.root/"model_metrics.parquet"]
    save_json(manifest,dict(config_id=key,files={p.relative_to(ROOT).as_posix():digest(p) for p in outputs}))
    print(out.relative_to(ROOT),stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/core.yaml")
    parser.add_argument("--imputation-id",default="mice_01",choices=["mean"]+[f"mice_{i:02}" for i in range(1,6)])
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--resume",action="store_true")
    with threadpool_limits(limits=4):
        train(parser.parse_args())
