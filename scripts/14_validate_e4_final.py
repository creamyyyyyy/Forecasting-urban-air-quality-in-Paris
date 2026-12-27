"""Stage 8.5 offline acceptance. All outputs are derived from sealed forecasts."""
import argparse
import unittest
from e4_final_io import *
from e4_final_validation import validate
from e4_final_results import merge,analyze
from e4_final_assets import configs,assets
from e4_final_report import publish

def scan_gate():
    source=obj(AUD/"source_audit.json")
    require(all(r["source_path"]=="README.md" and r["source_manifest"].endswith("/configs/source_files_sha256.csv") for r in source["differences"]),"unexpected signed-source difference")
    return source

def tests():
    torch_site=Path("D:/torchvenv/Lib/site-packages")
    if torch_site.is_dir():
        os.environ.setdefault("PM25_TORCH_SITE",str(torch_site))
    import warnings
    loader=unittest.TestLoader()
    suite=unittest.TestSuite()
    # These historical suites inspect existing outputs. Exclude legacy tests
    # which explicitly fit an imputer or a cloned estimator in memory.
    for pattern in ["test_stage1_outputs.py","test_stage3_outputs.py","test_stage5_informer.py","test_stage6_hybrid.py","test_stage7_core.py","test_e4_core.py","test_e4_final.py"]:
        suite.addTests(loader.discover("tests",pattern=pattern))
    suite.addTests(loader.loadTestsFromNames([
        "test_stage2_outputs.StageTwo.test_main_outputs",
        "test_stage2_outputs.StageTwo.test_all_e1_masks_predictions_and_metrics",
        "test_stage4_outputs.StageFour.test_fold_models_reproduce_strictly_forward_oof"]))
    with (AUD/"acceptance_tests.log").open("w",encoding="utf8") as log,warnings.catch_warnings():
        warnings.simplefilter("ignore",FutureWarning)
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    return dict(run=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped))

def accept():
    source=scan_gate()
    require(pd.read_csv(AUD/"validation_errors.csv").empty,"forecast validation failures")
    configs()
    assets()
    result=tests()
    dump(AUD/"acceptance_tests.json",result)
    require(result["run"]>=3 and not any(result[x] for x in ["errors","failures","skipped"]),result)
    before=pd.read_csv(AUD/"source_inventory.csv")
    digest.cache_clear()
    for row in before.itertuples():
        require(digest(Path(row.relative_path))==row.sha256,"frozen file changed: "+row.relative_path)
    for r in pd.read_csv(OUT/"manifest.csv").itertuples():
        require(digest(Path(r.relative_path))==r.sha256,"manifest digest: "+r.relative_path)
    ledger=pd.read_csv(AUD/"metric_reconciliation.csv")
    require(ledger.validation_status.eq("pass").all(),"score reconciliation")
    metrics=pd.read_csv(OUT/"all_pollutants_all_metrics.csv")
    from e4_final_io import score
    pred=OUT/"all_pollutants_predictions.parquet"
    for t in TARGETS:
        f=pd.read_parquet(pred,filters=[("target_pollutant","=",t)])
        saved=metrics[metrics.target_pollutant==t].set_index(KEY)
        for k,g in f.groupby(KEY):
            for name,value in score(g).items():
                np.testing.assert_allclose(value,saved.loc[k,name],rtol=0,atol=TOL)
    audit=dict(status="有条件通过",source_files=len(before),source_comparisons=source["comparisons"],source_hash_differences=source["differences"],
        tests=result,metric_checks=len(ledger),max_metric_difference=ledger.absolute_difference.max(),
        predictions=pq.ParquetFile(pred).metadata.num_rows,assets=len(pd.read_csv(OUT/"manifest.csv")),charts=len(pd.read_csv(OUT/"chart_catalog.csv")),
        formal_artifacts_changed=0,known_limitations=["CO physical unit unresolved","Two legacy regression cases fit temporary in-memory objects during initial full-suite runs.","Single city/year/split and model seed"])
    dump(OUT/"audit.json",audit)
    publish(audit)
    report=Path("docs/stage8_5_final_validation.md")
    files=[p for p in OUT.rglob("*") if p.is_file() and p!=OUT/"delivery.json"]+[report]
    dump(OUT/"delivery.json",dict(status=audit["status"],path_base="project root",files={p.as_posix():digest(p) for p in sorted(files)}))
    print(audit["status"],result,audit["predictions"],flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["scan","validate","merge","analyze","accept","all"])
    parser.add_argument("--target",choices=TARGETS,help="revalidate a single target partition")
    args=parser.parse_args()
    if args.target and args.stage!="validate":
        parser.error("--target applies to validate only")
    stages=["scan","validate","merge","analyze","accept"] if args.stage=="all" else [args.stage]
    for stage in stages:
        if stage=="scan":
            scan()
            scan_gate()
        elif stage=="validate":
            scan_gate()
            validate([args.target] if args.target else TARGETS)
        elif stage=="merge":
            scan_gate()
            merge()
        elif stage=="analyze":
            analyze()
        else:
            accept()

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        dump(OUT/"audit.json",dict(status="不通过",error=str(exc)))
        raise

