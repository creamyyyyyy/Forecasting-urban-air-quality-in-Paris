"""Read-only acceptance checks against the completed stage-six MICE smoke run."""
import importlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from stage2 import ROOT, joblib, np, pd, threadpool_limits
from stage4_runtime import torch
from src.data.features import calendar, tree_features, windows
from src.evaluation.retention import residual_frame
from src.models.informer import Informer, InformerConfig
from src.training.hybrid import residual_features

pipeline = importlib.import_module("07_train_hybrid")


class StageSix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        matches = list((ROOT/"outputs/hybrid/smoke/mice_01").glob("*/manifest.json"))
        cls.folder = max(matches, key=lambda f: f.stat().st_mtime_ns).parent
        cls.spec = pipeline.read(cls.folder/"settings.json")
        cls.settings = cls.spec["informer"]
        cls.files = pipeline.read(cls.folder/"manifest.json")["files"]
        cls.bounds = pd.read_csv(cls.folder/"fold_boundaries.csv")
        cls.raw = pd.read_csv(ROOT/"data/processed/hourly_cleaned.csv", index_col="timestamp", parse_dates=True)
        cls.reg = joblib.load(cls.folder/"residual.joblib")

    def one(self, name, files=None):
        paths = [ROOT/p for p in (self.files if files is None else files) if Path(p).name == name]
        self.assertEqual(len(paths), 1)
        return pd.read_parquet(paths[0]).set_index("timestamp")

    def test_boundaries_scalers_and_epoch_selection(self):
        all_times = []
        for row in self.bounds.itertuples():
            fold = self.folder/f"fold_{row.fold_id}"
            imp, xs, ys = joblib.load(fold/"preprocessors.joblib")
            fit = self.raw.loc[row.fit_start:row.fit_end]
            self.assertLess(imp.fit_end, pd.Timestamp(row.internal_val_start))
            self.assertEqual(imp.fit_end, pd.Timestamp(row.preprocessor_fit_cutoff))
            self.assertLess(pd.Timestamp(row.internal_val_end), pd.Timestamp(row.prediction_start))
            np.testing.assert_allclose(imp.means, fit[self.settings["channels"]].mean())
            self.assertEqual(xs.n_samples_seen_, len(fit))
            self.assertEqual(ys.n_samples_seen_, fit.y_true.count())
            np.testing.assert_array_equal([ys.data_min_[0], ys.data_max_[0]], [fit.y_true.min(), fit.y_true.max()])
            cache = pipeline.read(fold/"manifest.json")
            hist_path = next(ROOT/p for p in cache["files"] if p.endswith("epoch_history.parquet"))
            hist = pd.read_parquet(hist_path)
            self.assertEqual(hist.loc[hist.val_loss.idxmin(), "epoch"], row.best_epoch)
            out = self.one("oof_predictions.parquet", cache["files"])
            expected = self.raw.loc[row.prediction_start:row.prediction_end, "y_true"].dropna()
            pd.testing.assert_index_equal(out.index, expected.index)
            np.testing.assert_array_equal(out.residual_true, expected-out.y_pred_base_raw)
            all_times.extend(out.index)
        first = pd.Timestamp(self.bounds.iloc[0].fit_start)
        last = pd.Timestamp(self.bounds.iloc[-1].prediction_end)
        training = self.raw.loc[first:last]
        self.assertEqual(all_times, list(training.iloc[len(training)//2:].y_true.dropna().index))

    def test_future_perturbation_with_reloaded_fold_artifacts(self):
        for row in self.bounds.itertuples():
            folder = self.folder/f"fold_{row.fold_id}"
            cache = pipeline.read(folder/"manifest.json")
            retained = pd.read_parquet(ROOT/cache["features"])
            truth = self.one("oof_predictions.parquet", cache["files"])
            target = truth.index[0]
            raw = self.raw.loc[row.fit_start:row.prediction_end, self.settings["channels"]]
            imp, xs, ys = joblib.load(folder/"preprocessors.joblib")
            state = torch.load(folder/"best.pt", weights_only=True)
            self.assertEqual(state["epoch"], row.best_epoch)
            model = Informer(InformerConfig(**state["model_config"]))
            model.load_state_dict(state["model"])
            # Replay the original first inference batch so floating point kernels match.
            ts = truth.index[:32]
            positions = raw.index.get_indexer(ts)
            marks = calendar(raw.index).to_numpy(np.float32)
            marks[:, 4] /= 12
            altered = raw.copy()
            altered.loc[target:] = -12345.
            for frame in (raw, altered):
                with threadpool_limits(limits=4):
                    filled = imp.transform(frame)
                args = [windows(xs.transform(filled).astype(np.float32), positions), windows(marks, positions), marks[positions]]
                base = pipeline.original_scale(model, tuple(map(torch.from_numpy, args)), torch.arange(len(ts)), ys, 42)
                np.testing.assert_allclose(base[0], truth.loc[target, "y_pred_base_raw"], atol=1e-5, rtol=0)
                tree = tree_features(filled, frame.notna(), pd.DataFrame({"target_position":positions}, index=ts))
                features = residual_features(tree, pd.Series(base, index=ts), self.settings["channels"])
                self.assertEqual(list(features), list(retained))
                np.testing.assert_allclose(features.iloc[0], retained.loc[target], rtol=1e-6, atol=1e-5)
                np.testing.assert_allclose(self.reg.predict(features.iloc[:1]), self.reg.predict(retained.iloc[:1]))

    def test_validation_fusion_and_residual_replay(self):
        stage5 = pipeline.read(ROOT/self.spec["base_manifest"])
        base = self.one("evaluation_predictions.parquet", stage5["files"])
        pred = self.one("residual_evaluation.parquet")
        pd.testing.assert_index_equal(base.index, pred.index)
        np.testing.assert_array_equal(pred.y_pred_base_raw, base.y_pred_raw)
        tree = pd.read_parquet(ROOT/"outputs/features/smoke/mice_01/tree.parquet").loc[base.index]
        features = residual_features(tree, base.y_pred_raw, self.settings["channels"])
        np.testing.assert_array_equal(pred.residual_pred, self.reg.predict(features, validate_features=True))
        np.testing.assert_array_equal(pred.residual_true, base.y_true-base.y_pred_raw)
        np.testing.assert_array_equal(pred.y_pred_hybrid, np.maximum(0, base.y_pred_raw+pred.residual_pred))
        np.testing.assert_array_equal(pred.abs_error_reduction, abs(base.y_true-base.y_pred)-abs(pred.y_true-pred.y_pred_hybrid))
        negative = pred.iloc[:1][["y_true","is_observed"]].assign(y_pred_base_raw=-2., residual_pred=1.)
        self.assertEqual(residual_frame(negative).y_pred_hybrid_raw.iloc[0], -1.)
        self.assertEqual(residual_frame(negative).y_pred_hybrid.iloc[0], 0.)

    def test_train_artifact_alignment_and_feature_schema(self):
        f = self.one("residual_training_features.parquet")
        columns = self.reg.booster_.feature_name()
        self.assertTrue(f.prediction_scope.eq("in_sample").all())
        self.assertFalse({"y_true","residual_true","residual_pred_train","fold_id"}.intersection(columns))
        self.assertEqual(self.reg.get_params()["objective"], "regression_l1")
        self.assertEqual(self.reg.get_params()["n_estimators"], 300)
        np.testing.assert_array_equal(f.residual_pred_train, self.reg.predict(f[columns], validate_features=True))
        with self.assertRaises(ValueError):
            residual_features(f, f.y_pred_base_raw.iloc[::-1], self.settings["channels"])

    def test_blind_test_period_shared_base(self):
        # Use the real held-out input windows for identity checks only. No test labels or scores.
        saved = ROOT/self.spec["base_manifest"]
        independent = torch.load(saved.with_name("best.pt"), weights_only=True)
        standalone, hybrid_base = [Informer(InformerConfig(**independent["model_config"])) for _ in range(2)]
        for model in (standalone, hybrid_base):
            model.load_state_dict(independent["model"])
        channels = self.settings["channels"]
        test_hours = self.raw.index[self.raw.split.eq("test")]
        observed = self.raw.loc[test_hours, "target_observed"]
        targets = test_hours[observed]
        source = self.raw.loc[test_hours[0]-pd.Timedelta(hours=48):test_hours[-1], channels]
        features_dir = ROOT/"outputs/features/smoke/mice_01"
        info = pipeline.read(features_dir.parent/"summary.json")
        cache = ROOT/"outputs/imputation/smoke/checkpoints"/info["stage2_key"]
        meta = pipeline.read(cache/"mice_01.json")
        pipeline.verify({pipeline.relative(cache/"mice_01.joblib"):meta["files"]["mice_01.joblib"]})
        imp = joblib.load(cache/"mice_01.joblib")
        xs, ys = [joblib.load(features_dir/(name+"_scaler.joblib")) for name in ("input","target")]
        with threadpool_limits(limits=4):
            filled = imp.transform(source)
        positions = source.index.get_indexer(targets)
        marks = calendar(source.index).to_numpy(np.float32)
        marks[:, 4] /= 12
        arrays = tuple(map(torch.from_numpy, [windows(xs.transform(filled).astype(np.float32), positions),
                                              windows(marks, positions), marks[positions]]))
        ids = torch.arange(len(targets))
        predictions = pipeline.base_pipeline.predict(standalone, arrays, ids, 42)
        reference = ys.inverse_transform(predictions.numpy().reshape(-1, 1)).ravel()
        actual = pipeline.original_scale(hybrid_base, arrays, ids, ys, 42)
        np.testing.assert_array_equal(actual, reference)
        tree = tree_features(filled, source.notna(), pd.DataFrame({"target_position":positions}, index=targets))
        features = residual_features(tree, pd.Series(actual, index=targets), channels)
        np.testing.assert_array_equal(features.y_pred_base_raw, reference)
        fused = np.maximum(0, actual+self.reg.predict(features, validate_features=True))
        self.assertTrue(np.isfinite(fused).all())
        print(f"Blind test-period identity: {len(targets)} timestamps, max delta {max(abs(actual-reference))}")
