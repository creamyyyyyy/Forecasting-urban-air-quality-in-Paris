"""Read back all seven baseline forecasts and verify temporal stacking on real data."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stage2 import joblib, np, pd, threadpool_limits
from stage4_runtime import torch
from sklearn.base import clone
from src.data.features import tree_features
from src.models.baselines import LSTMRegressor, sequence_input, predict_lstm


class StageFour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.out = ROOT / "outputs/baselines/smoke"
        cls.features = ROOT / "outputs/features/smoke"
        cls.inputs = ROOT / "outputs/imputation/smoke"
        cls.samples = pd.read_parquet(cls.features / "samples.parquet")
        cls.val = cls.samples[cls.samples.split == "validation"]
        cls.info = json.loads((cls.features / "summary.json").read_bytes())
        frame = pd.read_csv(ROOT / "data/processed/hourly_cleaned.csv", index_col="timestamp", parse_dates=True)
        cls.frame = frame.loc[cls.info["fit_first"]:cls.info["fit_last"], cls.info["measurement_channels"]]

    def test_all_scores_and_checkpoints(self):
        metrics = pd.read_csv(self.out / "model_metrics.csv")
        self.assertEqual(len(metrics), 14)
        for name in ("mean", "mice_01"):
            dest = self.out / name
            bundle = self.features / name
            fname = "mean_imputed.parquet" if name == "mean" else "mice_imputed_01.parquet"
            series = pd.read_parquet(self.inputs / fname).PM2_5
            preds = pd.read_csv(dest / "predictions.csv", parse_dates=["timestamp","forecast_origin"])
            tree = pd.read_parquet(bundle / "tree.parquet").loc[self.val.index]
            expected = {}
            for label, lag in [("Persistence", 1), ("Seasonal Persistence", 168)]:
                expected[label] = series.loc[self.val.index-pd.Timedelta(hours=lag)].to_numpy()
            for label in ("RF", "GBM", "LightGBM"):
                model = joblib.load(dest / (label+".joblib"))
                expected[label] = model.predict(tree)
            bases = pd.DataFrame({k: expected[k] for k in ("RF", "GBM")}, index=tree.index)
            meta = joblib.load(dest/"stack_meta.joblib")
            expected["Stacking"] = meta.predict(bases)
            oof = pd.read_csv(dest/"stack_oof.csv", converters=dict(RF=float, GBM=float, y_true=float))
            check_meta = clone(meta).fit(oof[["RF", "GBM"]], oof.y_true)
            np.testing.assert_allclose(check_meta.predict(bases), expected["Stacking"])
            ckpt = torch.load(dest/"lstm.pt", map_location="cpu", weights_only=True)
            model = LSTMRegressor(ckpt["channels"])
            model.load_state_dict(ckpt["state_dict"])
            ids = (self.samples.split == "validation").to_numpy()
            with np.load(bundle/"sequence.npz") as seq, np.load(self.features/"sequence_context.npz") as ctx:
                x = sequence_input(seq["x"][ids], ctx["history_calendar"][ids], ctx["history_missing"][ids])
            scaler = joblib.load(bundle/"target_scaler.joblib")
            expected["LSTM"] = scaler.inverse_transform(predict_lstm(model, x)).ravel()
            epochs = pd.read_csv(dest/"lstm_epochs.csv")
            self.assertEqual(ckpt["best_epoch"], epochs.loc[epochs.validation_mse_scaled.idxmin(), "epoch"])
            self.assertLessEqual(len(epochs), 30)
            for label, raw in expected.items():
                rows = preds[preds.model_name == label]
                np.testing.assert_array_equal(rows.timestamp, self.val.index)
                np.testing.assert_array_equal(rows.forecast_origin, self.val.forecast_origin)
                np.testing.assert_allclose(rows.y_true, self.val.y_true)
                self.assertEqual(set(rows.split), {"validation"})
                np.testing.assert_allclose(rows.y_pred_raw, raw, atol=1e-6)
                np.testing.assert_allclose(rows.y_pred, np.maximum(0, raw), atol=1e-6)
                error = self.val.y_true.to_numpy()-rows.y_pred.to_numpy()
                np.testing.assert_allclose(rows.error, error, atol=1e-8)
                metric = metrics[(metrics.model_name == label) & (metrics.imputation_id == name)].iloc[0]
                self.assertEqual(metric.lookback, 168 if label == "Seasonal Persistence" else 24)
                np.testing.assert_allclose([metric.n_samples, metric.mae, metric.rmse, metric.r2],
                                           [len(rows), abs(error).mean(), np.sqrt(np.mean(error**2)),
                                            1-(error**2).sum()/((rows.y_true-rows.y_true.mean())**2).sum()])

    def test_fold_models_reproduce_strictly_forward_oof(self):
        with threadpool_limits(limits=4):
            for name in ("mean", "mice_01"):
                dest = self.out / name
                oof = pd.read_csv(dest/"stack_oof.csv", parse_dates=["timestamp", "fit_last"]).set_index("timestamp")
                targets = self.samples[(self.samples.split == "train") &
                                       (self.samples.target_position >= len(self.frame)//2)]
                pd.testing.assert_index_equal(oof.index, targets.index)
                self.assertTrue(oof.index.is_unique and (oof.fit_last < oof.index).all())
                np.testing.assert_allclose(oof.y_true, targets.y_true)
                for fold, block in zip((1, 2, 3), np.array_split(np.arange(len(self.frame)//2, len(self.frame)), 3)):
                    folder = dest / f"fold_{fold}"
                    params = json.loads((folder/"manifest.json").read_bytes())
                    imputer = joblib.load(folder/"imputer.joblib")
                    history = self.frame.iloc[:block[0]]
                    self.assertEqual(imputer.fit_start, history.index[0])
                    self.assertEqual(imputer.fit_end, history.index[-1])
                    self.assertEqual(params["fit_samples"], int((self.samples.target_position < block[0]).sum()))
                    pd.testing.assert_series_equal(history.mean(), imputer.means)
                    target = targets[targets.target_position.isin(block)]
                    source = self.frame.iloc[:block[-1]+1]
                    filled = imputer.transform(source).drop(columns=imputer.empty)
                    x = tree_features(filled, source[filled.columns].notna(), target)
                    group = oof[oof.fold == fold]
                    pd.testing.assert_index_equal(group.index, target.index)
                    for base in ("RF", "GBM"):
                        pred = joblib.load(folder/(base+".joblib")).predict(x)
                        np.testing.assert_allclose(group[base], pred)
