"""E4 label and feature contracts against shared observed data and the NO smoke chain."""
import os
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from e4_models import *


class TargetContracts(unittest.TestCase):
    def test_target_labels_and_withheld_history(self):
        d=raw()
        observed=masks()
        for t,col in SUPPORTED_TARGETS.items():
            f=labels(d,t)
            times=d.index[observed[col] & (np.arange(len(d))>=24)]
            self.assertTrue(f.index.equals(times))
            np.testing.assert_array_equal(f.y_true,d.loc[times,col])
            self.assertTrue((f.index-f.forecast_origin==pd.Timedelta(hours=1)).all())
        self.assertFalse(labels(d,"PM10").index.equals(labels(d,"PM2.5").index))

    def test_target_residual_features_and_pm25_compatibility(self):
        d=raw()
        filled=pd.read_parquet(imputed_file("mean"))
        channels=filled.columns.tolist()
        f=labels(d,"NO").iloc[50:58]
        def x(hist,t):
            tree=tree_features(hist,masks(),f)
            base=pd.Series(np.arange(len(f),dtype=float),index=f.index)
            result=residual_inputs(tree,base,channels,t)
            if t=="PM2.5":
                pd.testing.assert_frame_equal(result,hybrid.residual_features(tree,base,channels))
            return result
        for t,col in SUPPORTED_TARGETS.items():
            result=x(filled,t)
            np.testing.assert_array_equal(result[f"{col}_lag1"],filled.loc[f.forecast_origin,col])
            np.testing.assert_array_equal(result.predicted_change,result.y_pred_base_raw-result[f"{col}_lag1"])
            self.assertIn(f"{col}_change1",result)
            self.assertIn("PM2_5_mean3",result)
            if t!="PM2.5": self.assertNotIn("PM2_5_change1",result)
            changed=filled.copy()
            changed.loc[f.index[0]:]=0
            pd.testing.assert_series_equal(x(changed,t).iloc[0],result.iloc[0])

    def test_smoke_checkpoint_and_oof(self):
        out=E4/"smoke"
        if not (out/"audit.json").is_file():
            self.skipTest("Run NO smoke before checking its artifacts")
        for fold in ["fold1","fold2","fold3"]:
            path=taskdir(out,"NO","mean",fold)
            meta=read(path/"settings.json")
            self.assertLess(meta["fit_end"],meta["internal_val_start"])
            self.assertLess(meta["internal_val_end"],meta["prediction_start"])
        base=pd.read_parquet(taskdir(out,"NO","mean","base")/"predictions.parquet").set_index("timestamp")
        a3=pd.read_parquet(taskdir(out,"NO","mean","a3")/"predictions.parquet").set_index("timestamp")
        np.testing.assert_array_equal(base.y_pred_raw,a3.y_pred_base_raw)
        np.testing.assert_array_equal(a3.y_pred,(a3.y_pred_base_raw+a3.residual_pred).clip(lower=0))
        np.testing.assert_array_equal(a3.y_true,raw().loc[a3.index,"NO"])

