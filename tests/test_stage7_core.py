"""Stage-seven interface checks. No estimator fitting and no writes to formal results."""
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import core_formal_inputs as inputs
import core_formal_models as models
import core_formal_results as results
from stage2 import np, pd

runner=importlib.import_module("08_core_formal")


class RecordingRegressor:
    """Interface double to inspect fit arguments without running an optimizer."""
    def __init__(self,**params):
        self.params=params

    def fit(self,x,y,**kwargs):
        self.names=list(x)
        self.booster_=self
        self.targets=y.to_numpy()
        return self

    def feature_name(self):
        return self.names

    def feature_importance(self,kind):
        return np.zeros(len(self.names))

    def predict(self,x,validate_features):
        assert validate_features and list(x)==self.names
        return np.zeros(len(x))


class CoreInterface(unittest.TestCase):
    def test_scheduler_and_formal_settings(self):
        tasks=runner.selected("all","all")
        self.assertEqual(len(tasks),35)
        self.assertEqual(len(set(tasks)),35)
        self.assertEqual(runner.selected("mice_05","fold3"),[("mice_05","fold3")])
        self.assertEqual([t for _,t in runner.selected("mice_02","a2")],["base","fold1","fold2","fold3","a2"])
        with self.assertRaises(ValueError):
            runner.selected("mean","a2")
        for v in inputs.VERSIONS:
            f=inputs.settings(inputs.yaml.safe_load(inputs.CFG.read_bytes()),inputs.read(inputs.FEAT/"summary.json"),v)
            self.assertEqual((f["mode"],f["epoch_cap"],f["experiment"]["patience"]),("full",30,5))

    def test_existing_smoke_receipts_read_only(self):
        for kind in ("informer","hybrid"):
            receipts=list((inputs.ROOT/"outputs"/kind/"smoke/mice_01").glob("*/manifest.json"))
            self.assertTrue(receipts)
            for p in receipts:
                inputs.hybrid.verify(inputs.read(p)["files"])
        for v in ("mean","mice_01"):
            directory=inputs.ROOT/"outputs/baselines/smoke"/v
            for name,h in inputs.read(directory/"manifest.json")["files"].items():
                self.assertEqual(inputs.digest(directory/name),h)

    def test_full_feature_inference_signature(self):
        s,arrays,_,_,_,_=inputs.base.audited_inputs(inputs.yaml.safe_load(inputs.CFG.read_bytes()),inputs.CFG,"full","mice_05")
        self.assertEqual((arrays[0].shape[1:],arrays[-1].shape[1:]),((24,10),(1,1)))
        self.assertEqual((s.split=="test").sum(),1723)

    def test_fusion_csv_alignment_and_ensemble_clipping(self):
        # Isolated arithmetic fixture exercises different clipping outcomes among the five members.
        labels=pd.DataFrame({"y_true":[1.,8.]},index=pd.date_range("2000-01-01",periods=2,freq="h",name="timestamp"))
        labels["forecast_origin"]=labels.index-pd.Timedelta(hours=1)
        parts={}
        for i,v in enumerate(inputs.VERSIONS[1:]):
            b=np.array([-2.1234567+i,5.],dtype=np.float32)
            f=models.prediction(labels,b,models.tags(v,"A3","fixture"),"test",[0.,i])
            parts[v]=f
            with TemporaryDirectory() as folder:
                models.save_predictions(Path(folder),[f])
                saved=models.read_predictions(Path(folder))
                np.testing.assert_array_equal(saved.y_pred_base_raw,b.astype("float64"))
                results.check_prediction(saved,labels.assign(split="test"),f.assign(y_pred_raw=b))
        ident={**models.tags("mice_01","A3","fixture"),"imputation_id":"ensemble","imputation_seed":None}
        combined=results.ensemble(parts,ident)
        np.testing.assert_array_equal(combined.y_pred,np.mean([f.y_pred for f in parts.values()],axis=0))
        self.assertGreater(combined.y_pred.iloc[0],max(0,combined.y_pred_raw.iloc[0]))
        with self.assertRaises(ValueError):
            results.ensemble(dict(list(parts.items())[:4]),ident)
        parts["mice_03"]=parts["mice_03"].iloc[::-1]
        with self.assertRaises(AssertionError):
            results.ensemble(parts,ident)

    def test_publish_validate_roundtrip_without_fit(self):
        # An ephemeral, 35-receipt interface fixture, never published as experiment data.
        with TemporaryDirectory(dir=inputs.ROOT/"tests") as tmp:
            root=Path(tmp)
            feat=root/"features"
            prep=root/"preparation"
            feat.mkdir();prep.mkdir()
            dates=pd.date_range("2000-01-01",periods=240,freq="h",name="timestamp")
            frame=pd.DataFrame(dict(PM2_5=np.arange(240.)%40,split=["train"]*30+["validation"]*24+["test"]*186),index=dates)
            frame["y_true"]=frame.PM2_5
            frame["forecast_origin"]=dates-pd.Timedelta(hours=1)
            frame.to_parquet(feat/"samples.parquet")
            frozen={"settings":{"mean":{"channels":["PM2_5"]}}}
            cfg=inputs.key(frozen)
            intervals=[dict(fold_id=i,n_fit=1,n_internal_val=1,n_oof=1,oof_start=dates[i],oof_end=dates[i]) for i in (1,2,3)]
            inputs.csv(prep/"oof_plan.csv",pd.DataFrame(intervals))
            records={}
            def dest(v,t):
                return root/"tasks"/v/t
            for v,t in inputs.tasks():
                d=dest(v,t)
                d.mkdir(parents=True)
                files=[]
                if t.startswith("fold"):
                    folder=d/("fold_"+t[-1]);folder.mkdir()
                    f=frame.loc[[dates[int(t[-1])]],["y_true"]]
                    p=d/"oof_predictions.parquet";f.reset_index().to_parquet(p)
                    inputs.save_json(folder/"manifest.json",dict(summary={"fold_id":int(t[-1])},predictions=inputs.rel(p)))
                    files.append(p)
                else:
                    rows=[]
                    variant="A1" if t=="base" else t.upper()
                    for s,g in frame[frame.split.ne("train")].groupby("split"):
                        rows.append(models.prediction(g,np.floor(g.y_true*.8),models.tags(v,variant,cfg),s,
                                                      None if t=="base" else np.ones(len(g))))
                    models.save_predictions(d,rows)
                    files.append(d/"predictions.csv")
                    if t=="base":
                        p=d/"run_summary.json";inputs.save_json(p,{});files.append(p)
                    else:
                        inputs.save_json(d/"settings.json",dict(features=["y_pred_base_raw"]))
                inputs.save_json(d/"done.json",{})
                records[v,t]=dict(task=t,train_sec=.1,infer_sec={"validation":.01,"test":.01},files=inputs.hybrid.hashes(files))
            from unittest.mock import MagicMock
            reg=MagicMock()
            reg.booster_.feature_name.return_value=["y_pred_base_raw"]
            with (patch.object(results,"OUT",root),patch.object(results,"FEAT",feat),
                  patch.object(results,"raw_frame",return_value=frame),patch.object(results,"directory",side_effect=dest),
                  patch.object(results,"completed",side_effect=lambda v,t,c:records[v,t]),patch.object(results,"verify_neural"),
                  patch.object(results.joblib,"load",return_value=reg)):
                results.collect(frozen)
                summary=pd.read_csv(root/"results/e2_summary.csv")
                self.assertEqual((len(summary),set(summary.imputation_id)),(8,{"mean","ensemble"}))
                self.assertEqual(len(pd.read_csv(root/"results/ablation_metrics.csv")),36)
                results.collect(frozen,validate=True)

    def test_corrupt_cache_rejected(self):
        with TemporaryDirectory(dir=inputs.ROOT/"tests") as tmp:
            p=Path(tmp)/"sample"
            p.write_bytes(b"before")
            h=inputs.hybrid.hashes([p])
            p.write_bytes(b"after")
            with self.assertRaisesRegex(ValueError,"Checksum"):
                inputs.hybrid.verify(h)

    def test_residual_workers_share_saved_oof_and_base(self):
        # Reuse the stage-six OOF files as read-only fixtures for both worker interfaces.
        v="mice_01"
        smoke=next((inputs.ROOT/"outputs/hybrid/smoke"/v).glob("*/manifest.json")).parent
        stage5=inputs.read(inputs.ROOT/inputs.read(smoke/"settings.json")["base_manifest"])
        path=next(inputs.ROOT/p for p in stage5["files"] if Path(p).name=="evaluation_predictions.parquet")
        original=pd.read_parquet(path).set_index("timestamp")
        cfg="interface-fixture"
        with TemporaryDirectory(dir=inputs.ROOT/"tests") as tmp:
            def dest(version,t):
                return Path(tmp)/t
            for i in (1,2,3):
                sub=dest(v,f"fold{i}")/f"fold_{i}"
                sub.mkdir(parents=True)
                inputs.save_json(sub/"manifest.json",inputs.read(smoke/f"fold_{i}"/"manifest.json"))
            dest(v,"base").mkdir()
            tables=[models.prediction(g,g.y_pred_raw,models.tags(v,"A1",cfg),s) for s,g in
                    [("validation",original.iloc[:120]),("test",original.iloc[120:])]]
            models.save_predictions(dest(v,"base"),tables)
            raw=inputs.raw_frame().loc["2023-08-02 14:00":"2023-08-22 13:00"]
            f={"settings":{v:{"channels":inputs.read(smoke/"settings.json")["informer"]["channels"]}},
               "residual_params":inputs.read(smoke/"settings.json")["regressor"]}
            def history(curves):
                curves["oof_train"]={"l1":[1.]}
                return None
            with (patch.object(models,"directory",side_effect=dest),patch.object(models,"raw_frame",return_value=raw),
                  patch.object(models,"FEAT",inputs.FEAT/"smoke"),patch.object(models.lightgbm,"LGBMRegressor",RecordingRegressor),
                  patch.object(models.lightgbm,"record_evaluation",side_effect=history)):
                for task,count in (("a2",1),("a3",202)):
                    d=dest(v,task);d.mkdir()
                    models.residual(v,task,cfg,f,d)
                    model=models.joblib.load(d/"residual.joblib")
                    self.assertEqual(len(model.names),count)
                    self.assertEqual(len(model.targets),235)
                    if task=="a2":
                        self.assertEqual(model.names,["y_pred_base_raw"])
                    result=models.read_predictions(d)
                    np.testing.assert_array_equal(result.y_pred_base_raw,original.y_pred_raw)
                    np.testing.assert_allclose(result.residual_true,original.y_true-original.y_pred_raw)
