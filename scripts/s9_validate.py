from s9_common import *
from time import perf_counter
from s9_bootstrap import differences,block_sums,registry
from s9_summary import tab

def validate():
    start=perf_counter(); checks=[]
    def check(name,ok,detail=""):
        checks.append(dict(check=name,passed=bool(ok),detail=str(detail)))
        require(ok,name+" "+str(detail))
    def close(name,a,b):
        x,y=np.asarray(a),np.asarray(b)
        ok=np.allclose(x,y,atol=TOL,rtol=0,equal_nan=True)
        check(name,ok,np.nanmax(np.abs(x-y)) if x.size and np.isfinite(x-y).any() else "NA")
    try:
        protected=snapshot()
        check("pre/post signed input hashes",protected==obj(DEST/"frozen_inputs.json"),len(protected))
        states=pd.read_csv(DEST/"execution_status.csv")
        check("11 completed modules",len(states)==11 and states.status.eq("completed").all())
        import importlib
        runner=importlib.import_module("15_stage9_analysis")
        for name in states.module:
            r=obj(DEST/"receipts"/(name+".json"))
            check(name+" current code and input key",runner.fingerprint(name)==r["input_config_code_hash"])
            check(name+" output hashes",all(digest(Path(p))==h for p,h in r["outputs"].items()))
        manifest=read(DEST/"manifest.csv")
        check("manifest paths",manifest.relative_path.is_unique and all(Path(r.relative_path).is_file() and digest(Path(r.relative_path))==r.sha256 for r in manifest.itertuples()),len(manifest))
        catalog=read(DEST/"chart_catalog.csv"); schema=obj(DEST/"field_schema.json")["columns_by_path"]
        check("catalog IDs and sources",catalog.chart_id.is_unique and set(catalog.source_file)<=set(manifest.relative_path))
        for c in catalog.itertuples():
            cols=schema[c.source_file];dims=c.filter_dimensions.split(",") if pd.notna(c.filter_dimensions) else []
            check(c.chart_id+" fields",{c.x_field,c.y_field,*dims}<=set(cols))
        for r in read(DEST/"analysis_findings.csv").itertuples():
            f=read(Path(r.evidence_file)).query(r.evidence_filter)
            check(r.finding_id+" evidence",len(f)>0 and np.isclose(f[r.metric],r.metric_value,atol=TOL,rtol=0).any() and r.chart_id in set(catalog.chart_id))
        scores=read(OUT/"all_pollutants_all_metrics.csv")
        check("experimental scope",len(scores)==630 and scores[GROUP[:-1]].drop_duplicates().shape[0]==315 and set(scores.model_name)==set(MODELS))
        dec=tab("ensemble_analysis","ensemble_benefit_decomposition")
        close("MICE additive benefit",dec.G_total,dec.G_member+dec.G_ensemble)
        identity=tab("ensemble_analysis","mse_ensemble_identity")
        close("five-member MSE equality",identity.average_member_mse,identity.ensemble_mse+identity.diversity)
        true_counts=read(OUT/"all_pollutants_summary.csv").set_index(GROUP).n.sort_index()
        for name,gcol in [("concentration_strata_metrics","concentration_group"),("rapid_change_metrics","change_group")]:
            f=tab("peak_analysis",name)
            check(name+" unique groups",not f.duplicated(GROUP+[gcol]).any())
            close(name+" coverage",f.groupby(GROUP).n.sum().reindex(true_counts.index),true_counts)
        det=tab("peak_analysis","high_concentration_detection").set_index(GROUP).reindex(true_counts.index)
        close("P95 confusion totals",det[["tp","fp","tn","fn"]].sum(axis=1),true_counts)
        times=read(OUT/"evaluation_timestamps.csv"); times.timestamp=pd.to_datetime(times.timestamp)
        rc=read(DEST/"residual_analysis/residual_error_changes.parquet")
        for t in TARGETS:
            p=points(t); rr=raw()[col(t)]
            check(t+" observed predictions",p.observed.all() and p.y_true.notna().all() and not p.duplicated(GROUP+["timestamp"]).any())
            close(t+" raw labels",p.y_true,rr.reindex(p.timestamp))
            check(t+" complete time grid",p.timestamp.nunique()==len(times[times.target_pollutant==t]))
            hy=p[p.model_name=="Informer-LightGBM"]
            close(t+" raw fusion",hy.y_pred_raw,hy.y_pred_base_raw+hy.residual_pred)
            for (s,v),g in rc[rc.target_pollutant==t].groupby(["split","imputation_id"]):
                m=scores[(scores.target_pollutant==t)&(scores.split==s)&(scores.imputation_id==v)].set_index("model_name")
                close(f"{t} {v} {s} SE contribution",g.delta_se.sum()/len(g),m.at["Informer","mse"]-m.at["Informer-LightGBM","mse"])
            q,delta=thresholds(t); train=rr[raw().split.eq("train")]
            close(t+" train-only thresholds",[q[k] for k in ["P50","P80","P90","P95","P99"]],train.quantile([.5,.8,.9,.95,.99]))
            close(t+" train-only change thresholds",delta,train.diff().abs().quantile([.5,.9]))
            for (m,v,s),g in p[p.imputation_id.isin(MAIN)].groupby(["model_name","imputation_id","split"]):
                y=g.y_true>=q["P95"]; candidate=g.y_pred>=q["P95"]
                close(f"{t}/{m}/{v}/{s} observed P95 counts",det.loc[(t,m,v,s),["tp","fp","tn","fn"]].to_numpy(dtype=float),[(y&candidate).sum(),(~y&candidate).sum(),(~y&~candidate).sum(),(y&~candidate).sum()])
        regs=tab("statistical_tests","bootstrap_comparison_registry")
        check("83 fixed paired comparisons",len(regs)==83 and regs.comparison_id.is_unique and regs.comparison_group.value_counts().to_dict()==dict(A=45,B=10,C=2,D=20,E=6))
        main=tab("statistical_tests","bootstrap_results"); sens=tab("statistical_tests","bootstrap_block_sensitivity")
        check("bootstrap main",len(main)==415 and main.valid_replicates.eq(5000).all() and main.grid_hours.eq(1752).all() and main.block_hours.eq(24).all() and (main.ci_high>=main.ci_low).all())
        check("bootstrap sensitivity",set(sens.comparison_group)=={"B","D"} and set(sens.block_hours)=={12,24,48,72} and len(sens)==600 and sens.comparison_id.nunique()==30)
        check("finite statistical intervals",np.isfinite(pd.concat([main,sens])[["observed","ci_low","ci_high","se","bootstrap_mean"]]).all().all())
        # Exercise truncated final blocks and internal missing hours against explicit concatenation.
        n=1752;b=48; k=int(np.ceil(n/b));idx=np.arange(n);y=idx%31+1.;valid=idx%7!=0
        ec=np.sin(idx)*valid;er=np.cos(idx)*valid
        arr=np.column_stack([valid,y*valid,y*y*valid,abs(ec),ec*ec,abs(er),er*er])
        starts=np.random.default_rng(42).integers(0,n-b+1,size=(3,k))
        sample=np.concatenate([np.arange(b)[None,:]+starts[:,i,None] for i in range(k)],axis=1)[:,:n]
        fast=differences(block_sums(arr,starts,b))
        for i,time in enumerate(sample):
            keep=time[valid[time]]
            mc=metrics(y[keep],y[keep]-ec[keep]);mr=metrics(y[keep],y[keep]-er[keep])
            expected=[mc[z]-mr[z] for z in ["rmse","mae","mse","r2"]]+[100*(mc["rmse"]/mr["rmse"]-1)]
            close("explicit paired blocks "+str(i),fast[i],expected)
        # All five observed differences independently from original frozen predictions.
        for t in TARGETS:
            p=points(t,True).query("split=='test'")
            w=p.pivot(index="timestamp",columns=["model_name","imputation_id"],values="y_pred"); y=raw().loc[w.index,col(t)]
            if t=="PM2.5":
                a2=pd.read_parquet(PM/"predictions.parquet",filters=[("model_variant","=","A2"),("imputation_id","=","ensemble"),("split","=","test")]).set_index("timestamp")
                w["A2","ensemble"]=a2.y_pred
            w["simple_average","ensemble"]=(w["Random Forest","ensemble"]+w["Gradient Boosting","ensemble"])/2
            for g,c,v,r,u in registry(t):
                cid=f"{g}_{t}_{c}_{v}_vs_{r}_{u}";m=main[main.comparison_id==cid].set_index("metric")
                ca=metrics(y,w[c,v]);re=metrics(y,w[r,u])
                expected=[ca[z]-re[z] for z in ["rmse","mae","mse","r2"]]+[100*(ca["rmse"]/re["rmse"]-1)]
                close(cid+" observed",m.loc[["delta_rmse","delta_mae","delta_mse","delta_r2","relative_rmse_pct"],"observed"],expected)
        shape=obj(DEST/"feature_importance/shap_validation.json")
        check("ten frozen SHAP models",len(shape["checks"])==10 and all(x["rows"]==512 and x["max_replay_delta"]<=TOL and x["max_additivity_delta"]<=TOL for x in shape["checks"]))
        audit=dict(status="通过",checks_passed=len(checks),checks_failed=0,protected_files=len(protected),module_seconds=float(states.seconds.sum()),validation_seconds=perf_counter()-start,charts=len(catalog),assets=len(manifest),modules=11,scope="five pollutants; frozen models only",refits=0,source_changes=0,skipped=[],checks=checks)
        from s9_report import report
        report(audit);dump(DEST/"audit.json",audit)
        assets=[p for p in DEST.rglob("*") if p.is_file() and p!=DEST/"delivery.json" and "bootstrap_cache" not in p.parts]
        assets.append(Path("docs/stage9_analysis_report.md")); assets.extend(Path("scripts").glob("s9_*.py"));assets.append(Path("scripts/15_stage9_analysis.py"))
        digest.cache_clear();dump(DEST/"delivery.json",dict(status="passed",files={p.as_posix():digest(p) for p in sorted(assets)}))
        print("Passed",len(checks),"checks;",len(protected),"protected inputs;",round(audit["module_seconds"],1),"module seconds",flush=True)
    except Exception as exc:
        dump(DEST/"audit.json",dict(status="不通过",checks=checks,error=str(exc)));raise

