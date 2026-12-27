"""Read-only model, prediction and retention checks for the completed stage-five smoke."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from stage2 import digest, joblib, np, pd
from stage4_runtime import torch
from src.data.features import calendar
from src.models.informer import Informer, InformerConfig
from src.models.informer2020.attn import ProbAttention
from src.models.informer2020.encoder import ConvLayer


class TestInformerSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features = ROOT/"outputs/features/smoke"
        cls.bundle = cls.features/"mice_01"
        cls.manifest = max((ROOT/"outputs/informer/smoke/mice_01").glob("*/manifest.json"),
                           key=lambda p:p.stat().st_mtime_ns)
        paths = json.loads(cls.manifest.read_bytes())["files"]
        cls.files = {Path(k).name:ROOT/k for k in paths}
        for name, sha in paths.items():
            if digest(ROOT/name) != sha:
                raise ValueError(f"Bad artifact hash: {name}")
        cls.record = json.loads(cls.files["run_summary.json"].read_bytes())
        cls.ckpt = torch.load(cls.files["best.pt"],weights_only=True,map_location="cpu")
        cls.model = Informer(InformerConfig(**cls.ckpt["model_config"]))
        cls.model.load_state_dict(cls.ckpt["model"])
        cls.model.eval()
        torch.set_num_threads(4)

    def test_architecture_and_checkpoint_history(self):
        m = self.model
        self.assertIsInstance(m.encoder.attn_layers[0].attention.inner_attention,ProbAttention)
        self.assertIsInstance(m.encoder.conv_layers[0],ConvLayer)
        self.assertTrue(m.decoder.layers[0].self_attention.inner_attention.mask_flag)
        self.assertEqual((len(m.encoder.attn_layers),len(m.decoder.layers)),(2,1))
        history = pd.read_parquet(self.files["epoch_history.parquet"])
        self.assertEqual(history.epoch.tolist(),list(range(1,6)))
        self.assertTrue(np.isfinite(history[["train_loss","val_loss","learning_rate","epoch_time_sec"]]).all().all())
        self.assertTrue((history.learning_rate==.001).all())
        self.assertTrue((history.epoch_time_sec>0).all())
        self.assertEqual(self.ckpt["epoch"],history.loc[history.val_loss.idxmin(),"epoch"])
        self.assertEqual(self.record["best_epoch"],self.ckpt["epoch"])
        self.assertEqual(self.record["stop_reason"],"epoch_cap")
        self.assertIsNone(self.record["early_stop_epoch"])
        np.testing.assert_equal(history.is_best.astype(bool),history.val_loss.eq(history.val_loss.cummin()).to_numpy())

    def test_predictions_and_labels_from_disk(self):
        p = pd.read_parquet(self.files["evaluation_predictions.parquet"]).set_index("timestamp")
        samples = pd.read_parquet(self.features/"samples.parquet")
        valid = samples.split.eq("validation").to_numpy()
        pd.testing.assert_index_equal(p.index,samples.index[valid])
        self.assertEqual(len(p),234)
        self.assertTrue((p.forecast_origin == p.index-pd.Timedelta(hours=1)).all())
        cleaned = pd.read_csv(ROOT/"data/processed/hourly_cleaned.csv",index_col="timestamp",parse_dates=True)
        self.assertTrue(cleaned.target_observed.loc[p.index].all())
        np.testing.assert_array_equal(p.y_true,cleaned.y_true.loc[p.index])
        scaler=joblib.load(self.bundle/"target_scaler.joblib")
        with np.load(self.bundle/"sequence.npz") as seq, np.load(self.features/"sequence_context.npz") as ctx:
            x=torch.from_numpy(seq["x"][valid])
            h=torch.from_numpy(ctx["history_calendar"][valid])
            t=torch.from_numpy(ctx["target_calendar"][valid])
            h[:,:,4]/=12
            t[:,4]/=12
            results=[]
            with torch.no_grad():
                for i in range(0,len(x),32):
                    torch.manual_seed(42)
                    results.append(self.model(x[i:i+32],h[i:i+32],t[i:i+32]))
            scaled=torch.cat(results).numpy().reshape(-1,1)
            np.testing.assert_allclose(((scaled-seq["y_scaled"][valid])**2).mean(),self.record["best_val_mse_scaled"])
        raw=scaler.inverse_transform(scaled).ravel()
        np.testing.assert_allclose(raw,p.y_pred_raw,atol=1e-6)
        y=np.maximum(raw,0)
        error=p.y_true.to_numpy()-y
        np.testing.assert_allclose(error,p.error)
        np.testing.assert_allclose(error**2,p.squared_error)
        np.testing.assert_allclose([abs(error).mean(),np.sqrt((error**2).mean()),1-(error**2).sum()/((p.y_true-p.y_true.mean())**2).sum()],
                                   [self.record[k] for k in ("mae","rmse","r2")])

    def test_future_observation_perturbation(self):
        filled=pd.read_parquet(ROOT/"outputs/imputation/smoke/mice_imputed_01.parquet")
        p=pd.read_parquet(self.files["evaluation_predictions.parquet"]).iloc[0]
        scaler=joblib.load(self.bundle/"input_scaler.joblib")
        def one(frame):
            rows=frame.loc[p.timestamp-pd.Timedelta(hours=24):p.forecast_origin]
            x=torch.from_numpy(scaler.transform(rows).astype(np.float32))[None]
            marks=calendar(rows.index.append(pd.DatetimeIndex([p.timestamp]))).to_numpy(np.float32)
            marks[:,4]/=12
            h,t=torch.from_numpy(marks[:24])[None],torch.from_numpy(marks[-1])[None]
            d,dm=self.model.decoder_inputs(x,h,t)
            torch.testing.assert_close(d[:,:12],x[:,-12:])
            self.assertFalse(bool(d[:,12:].any()))
            torch.testing.assert_close(dm[:,-1],t)
            with torch.no_grad():
                torch.manual_seed(42)
                return self.model(x,h,t)
        base=one(filled)
        filled.loc[p.timestamp:]=1.e6
        torch.testing.assert_close(one(filled),base,rtol=0,atol=0)
