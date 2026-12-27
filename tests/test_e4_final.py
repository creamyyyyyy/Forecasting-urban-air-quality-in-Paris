"""Read-back tests for the five-target publication. No fitting or writes."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from e4_final_io import *

class FinalPublication(unittest.TestCase):
    def test_matrix_and_source_partition(self):
        m=pd.read_csv(OUT/"all_pollutants_all_metrics.csv")
        self.assertEqual(set(map(tuple,m[KEY].values)),{(t,b,v,s) for t in TARGETS for b in MODELS for v in VERSIONS for s in ["test","validation"]})
        self.assertEqual(len(m),630)
        for prefix,targets in [("e4",E4),("all_pollutants",TARGETS)]:
            data=OUT/(prefix+"_predictions.parquet")
            self.assertEqual(pq.ParquetFile(data).metadata.num_rows,m[m.target_pollutant.isin(targets)].n.sum())
            for t in targets:
                f=pd.read_parquet(data,filters=[("target_pollutant","=",t)])
                expected=pd.read_parquet(OUT/"validated"/t/"predictions.parquet")
                pd.testing.assert_frame_equal(f.reset_index(drop=True),expected.reset_index(drop=True))
                self.assertFalse(f.duplicated(KEY+["timestamp"]).any())

    def test_common_timestamp_and_skill(self):
        from e4_final_validation import reference
        f=pd.read_csv(OUT/"common_timestamp_metrics.csv")
        for s in ["test","validation"]:
            dates=set.intersection(*(set(reference(t).loc[lambda f:f.split.eq(s)].index) for t in TARGETS))
            for t in TARGETS:
                data=pd.read_parquet(OUT/"all_pollutants_predictions.parquet",filters=[("target_pollutant","=",t),("split","=",s),("imputation_id","in",["mean","ensemble"])])
                for v,block in data[data.timestamp.isin(dates)].groupby("imputation_id"):
                    rmse=block.groupby("model_name").error.apply(lambda x:np.sqrt(np.mean(x*x))).sort_index()
                    saved=f.query("target_pollutant==@t and split==@s and imputation_id==@v").set_index("model_name").sort_index()
                    self.assertTrue(saved.n.eq(len(dates)).all())
                    np.testing.assert_allclose(saved.rmse,rmse,atol=TOL,rtol=0)
                    np.testing.assert_allclose(saved.rmse_skill,1-rmse/rmse.Persistence,atol=TOL,rtol=0)
                    np.testing.assert_array_equal(saved.rmse_rank,rmse.rank(method="min"))

    def test_catalog_and_critical_assets(self):
        catalog=pd.read_csv(OUT/"chart_catalog.csv")
        manifest=pd.read_csv(OUT/"manifest.csv")
        schemas=obj(OUT/"field_schema.json")["fields_by_project_path"]
        self.assertTrue(manifest.relative_path.is_unique)
        self.assertTrue(catalog.chart_id.is_unique)
        self.assertTrue(set(catalog.source_file)<=set(manifest.relative_path))
        for r in catalog.itertuples():
            self.assertIn(r.x_field,schemas[r.source_file])
            self.assertIn(r.y_field,schemas[r.source_file])
        critical=pd.read_csv(AUD/"data_asset_completeness.csv").query("required_for_acceptance")
        self.assertTrue(critical.availability_status.eq("available").all())

