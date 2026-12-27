"""Independent checks against the hourly source and the saved final-training bundles."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stage2 import digest, joblib, np, pd, threadpool_limits
from src.data.features import samples, tree_features, windows


class StageThree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = ROOT / "outputs/features"
        cls.imputed = ROOT / "outputs/imputation"
        cls.report = json.loads((cls.out / "summary.json").read_bytes())
        cls.frame = pd.read_csv(ROOT / "data/processed/hourly_cleaned.csv",
                                index_col="timestamp", parse_dates=True)
        cls.manifest = pd.read_parquet(cls.out / "samples.parquet")
        cls.mask = pd.read_parquet(cls.imputed / "observed_mask.parquet")

    def test_shared_labels_boundaries_and_weekly_rule(self):
        source = self.frame
        expected = []
        for pos, (stamp, row) in enumerate(source[["split", "y_true"]].iterrows()):
            enough = pos >= (24 if row.split == "train" else 168)
            if enough and pd.notna(row.y_true):
                expected.append((stamp, pos))
        m = self.manifest
        self.assertEqual(list(zip(m.index, m.target_position)), expected)
        pd.testing.assert_frame_equal(m[["split", "y_true"]], source.loc[m.index, ["split", "y_true"]])
        self.assertTrue((m.window_start == m.index - pd.Timedelta(hours=24)).all())
        self.assertTrue((m.forecast_origin == m.index - pd.Timedelta(hours=1)).all())
        for split in ("validation", "test"):
            first = m[m.split == split].iloc[0]
            self.assertEqual(first.name, source[source.split == split].index[0])
            self.assertNotEqual(source.at[first.forecast_origin, "split"], split)
        # Reuse real rows with a deliberately short history to exercise the exclusion.
        short = source.iloc[:190].copy()
        short["split"] = "validation"
        chosen, counts = samples(short)
        self.assertEqual(counts["validation"]["short_week_extra"], int(short.y_true.iloc[24:168].count()))
        self.assertTrue((chosen.target_position >= 168).all())

    def test_six_bundles_scalers_and_independent_window_statistics(self):
        m = self.manifest
        expected_versions = ["mean"] + [f"mice_{i:02}" for i in range(1, 6)]
        self.assertEqual(sorted(self.report["versions"]), expected_versions)
        # Replay every sequence by lag, and all 306 tree features at split endpoints.
        endpoints = sorted(set(i for ids in m.groupby("split").indices.values() for i in (ids[0], ids[-1])))
        p = m.target_position.to_numpy()
        for name in expected_versions:
            with self.subTest(version=name):
                bundle = self.out / name
                meta = json.loads((bundle / "manifest.json").read_bytes())
                file = "mean_imputed" if name == "mean" else name.replace("mice_", "mice_imputed_")
                values = pd.read_parquet(self.imputed / (file + ".parquet"))
                train = values.loc[self.frame.split == "train"]
                xt = joblib.load(bundle / "input_scaler.joblib")
                yt = joblib.load(bundle / "target_scaler.joblib")
                targets = self.frame.y_true.loc[train.index].dropna()
                for scaler, data in ((xt, train), (yt, targets.to_frame())):
                    self.assertEqual(scaler.n_samples_seen_, len(data))
                    np.testing.assert_allclose(scaler.data_min_, data.min())
                    np.testing.assert_allclose(scaler.data_max_, data.max())
                with np.load(bundle / "sequence.npz") as seq:
                    x, y = seq["x"], seq["y_scaled"]
                self.assertEqual(x.shape, (len(m), 24, len(values.columns)))
                self.assertTrue(np.isfinite(x).all() and np.isfinite(y).all())
                scaled = xt.transform(values).astype(np.float32)
                for lag in range(1, 25):
                    np.testing.assert_array_equal(x[:, -lag], scaled[p-lag])
                np.testing.assert_allclose(yt.inverse_transform(y).ravel(), m.y_true, atol=1e-5)
                tree = pd.read_parquet(bundle / "tree.parquet")
                pd.testing.assert_index_equal(tree.index, m.index)
                self.assertEqual(list(tree), meta["tree_columns"])
                self.assertTrue(np.isfinite(tree.to_numpy()).all())
                for i in endpoints:
                    h = values.iloc[p[i]-24:p[i]]
                    missing = ~self.mask.iloc[p[i]-24:p[i]]
                    checks = {"missing_count24": missing.sum()}
                    for lag in (1, 2, 3, 6, 12, 24):
                        checks[f"lag{lag}"] = h.iloc[-lag]
                        checks[f"missing_lag{lag}"] = missing.iloc[-lag]
                    for width in (3, 6, 12, 24):
                        checks[f"mean{width}"] = h.tail(width).mean()
                        checks[f"std{width}"] = h.tail(width).std(ddof=0)
                        if width >= 6:
                            checks[f"min{width}"] = h.tail(width).min()
                            checks[f"max{width}"] = h.tail(width).max()
                    for lag in (1, 3, 6):
                        checks[f"change{lag}"] = h.iloc[-1] - h.iloc[-1-lag]
                    expected = {f"{field}_{suffix}": float(v) for suffix, series in checks.items()
                                for field, v in series.items()}
                    expected.update(dict(zip(self.report["calendar"], self.calendar_row(m.index[i]))))
                    self.assertEqual(set(tree), set(expected))
                    np.testing.assert_allclose(tree.iloc[i][list(expected)], list(expected.values()), atol=1e-10)
                for file, checksum in meta["outputs"].items():
                    self.assertEqual(digest(bundle / file), checksum)

    @staticmethod
    def calendar_row(t):
        hour = t.hour * np.pi / 12
        day = t.weekday() * 2*np.pi / 7
        return (np.sin(hour), np.cos(hour), np.sin(day), np.cos(day), t.month, int(t.weekday() >= 5))

    def test_calendar_and_missingness_only_from_history(self):
        p = self.manifest.target_position.to_numpy()
        marks = np.array([self.calendar_row(t) for t in self.frame.index], dtype=np.float32)
        with np.load(self.out / "sequence_context.npz") as context:
            target = context["target_calendar"]
            history, missing = context["history_calendar"], context["history_missing"]
        np.testing.assert_allclose(target, marks[p], atol=1e-6)
        for lag in range(1, 25):
            np.testing.assert_allclose(history[:, -lag], marks[p-lag], atol=1e-6)
            np.testing.assert_array_equal(missing[:, -lag], ~self.mask.to_numpy()[p-lag])

    def test_future_perturbation_including_target_hour(self):
        # Use a real validation window containing missing history. The fixed readouts
        # exercise inference alignment without fitting any stage-four model.
        cols = self.report["measurement_channels"]
        val = self.frame[self.frame.split == "validation"]
        targets = self.manifest[self.manifest.split == "validation"].index
        missing_history = val.PM2_5.isna().shift(1, fill_value=False)
        s = targets.intersection(val.index[missing_history])[0]
        raw = self.frame.loc[s-pd.Timedelta(hours=60):s+pd.Timedelta(hours=4), cols]
        pos = raw.index.get_loc(s)
        subset = self.manifest.loc[[s]].assign(target_position=pos)
        changed = raw.copy()
        changed.loc[s:] = 123.0
        changed.loc[s:, "wind_speed"] = np.nan
        for name in ("mean", "mice_01"):
            model = joblib.load(self.imputed / "checkpoints" / self.report["stage2_key"] / (name+".joblib"))
            scaler = joblib.load(self.out / name / "input_scaler.joblib")
            def readout(frame):
                with threadpool_limits(limits=1):
                    filled = model.transform(frame)
                tree = tree_features(filled, frame.notna(), subset).to_numpy()
                seq = windows(scaler.transform(filled), [pos])
                return tree, seq, tree.mean(axis=1), seq.mean(axis=(1, 2))
            for a, b in zip(readout(raw), readout(changed)):
                np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-9)
