"""Causality regression checks and independent read-back of formal E1 outputs."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stage2 import FoldImputer, np, pd, threadpool_limits


class StageTwo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = ROOT / "outputs/imputation"
        cls.config = json.loads((cls.out / "run_config.json").read_bytes())
        frame = pd.read_csv(ROOT / "data/processed/hourly_cleaned.csv", index_col="timestamp", parse_dates=True)
        cls.frame = frame[cls.config["columns"]]
        cls.valid = cls.frame.loc[frame.split == "validation"]
        cls.train = cls.frame.loc[frame.split == "train"]

    def test_fold_cutoff_hidden_truth_and_future_perturbation(self):
        history = self.train.iloc[:360].copy()
        # Exercise a fit boundary that excludes both early stopping and OOF targets.
        history["temperature"] = 2.
        history["NO"] = np.nan
        with threadpool_limits(limits=1):
            model = FoldImputer(42, [1, 3, 6, 12, 24], 10).fit(history)
            self.assertEqual(model.fit_end, history.index[-1])
            self.assertIn("NO", model.empty)
            self.assertIn("temperature", model.constant)
            pd.testing.assert_series_equal(model.means, history.mean())
            future = self.frame.iloc[336:440].copy()
            hidden = future.index[30:42]
            altered = future.copy()
            altered.loc[hidden, "PM2_5"] = 98765.
            for view in (future, altered):
                view.loc[hidden, "PM2_5"] = np.nan
            np.testing.assert_equal(model.design(future), model.design(altered))
            col = model.active.index("PM2_5")
            for j, lag in enumerate(model.lags, 1):
                matrix = model.design(future)
                self.assertEqual(matrix[30+lag, j*len(model.active)+col], model.means["PM2_5"])
            base = model.transform(future)
            alternate = future.copy()
            alternate.iloc[60:] = np.nan
            np.testing.assert_allclose(model.transform(alternate).iloc[:60], base.iloc[:60], atol=1e-9)
            np.testing.assert_allclose(model.transform(future.iloc[:60]), base.iloc[:60], atol=1e-9)
            np.testing.assert_allclose(model.transform(altered), base)
            self.assertTrue(base.loc[hidden, "PM2_5"].notna().all())

    def test_main_outputs(self):
        mask = pd.read_parquet(self.out / "observed_mask.parquet")
        pd.testing.assert_frame_equal(mask, self.frame.notna())
        means = self.train.mean()
        pd.testing.assert_frame_equal(pd.read_parquet(self.out / "mean_imputed.parquet"), self.frame.fillna(means))
        draws = []
        for i in range(1, 6):
            filled = pd.read_parquet(self.out / f"mice_imputed_{i:02}.parquet")
            self.assertTrue(np.isfinite(filled).to_numpy().all())
            pd.testing.assert_frame_equal(filled.where(mask), self.frame)
            draws.append(filled.PM2_5[~mask.PM2_5].to_numpy().tobytes())
        self.assertEqual(len(set(draws)), 5)

    def test_all_e1_masks_predictions_and_metrics(self):
        preds = pd.read_csv(self.out / "imputation_predictions.csv", parse_dates=["timestamp"])
        metrics = pd.read_csv(self.out / "imputation_metrics.csv")
        self.assertEqual(len(metrics), 3*7*len(self.frame.columns))
        reference = self.valid.stack().dropna()
        for scenario, rows in preds.groupby("scenario"):
            mask = pd.read_parquet(self.out / f"mask_{scenario}.parquet")
            pd.testing.assert_index_equal(mask.index, self.valid.index)
            self.assertFalse((mask & self.valid.isna()).to_numpy().any())
            if scenario == "block_12h":
                active = mask.all(axis=1)
                self.assertTrue(mask.eq(active, axis=0).to_numpy().all())
                self.assertEqual(active[active].groupby((~active).cumsum()).size().tolist(), [12]*3)
            else:
                frac = {"random_5pct": .05, "random_10pct": .10}[scenario]
                np.testing.assert_equal(mask.sum().to_numpy(), np.rint(self.valid.count()*frac).to_numpy())
            wide = rows.pivot(index=["timestamp", "variable"], columns="imputation_id", values="y_imputed")
            expected = mask.stack()
            self.assertEqual(set(wide.index), set(expected[expected].index))
            self.assertTrue(wide.notna().to_numpy().all())
            np.testing.assert_allclose(wide.ensemble, wide[[f"mice_{i:02}" for i in range(1, 6)]].mean(axis=1))
            idx = pd.MultiIndex.from_frame(rows[["timestamp", "variable"]])
            np.testing.assert_allclose(rows.y_true, reference.reindex(idx))
        index = ["scenario", "variable", "method", "imputation_id"]
        for key, rows in preds.groupby(index):
            errors = rows.y_true - rows.y_imputed
            saved = metrics.set_index(index).loc[key]
            np.testing.assert_allclose([saved.n_samples, saved.mae, saved.rmse],
                                       [len(rows), np.mean(abs(errors)), np.sqrt(np.mean(errors**2))])
