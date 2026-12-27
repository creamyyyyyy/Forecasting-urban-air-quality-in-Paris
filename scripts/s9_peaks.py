from s9_common import *

def peak_analysis():
    mod="peak_analysis"; qs=[]; ds=[]; strata=[]; high=[]; detection=[]; rapid=[]; events=[]; evaluation=[]; cases=[]; windows=[]
    for t in TARGETS:
        q,(lo,hi)=thresholds(t)
        qs.append(dict(target_pollutant=t,source="observed train",unit=unit(t),**q))
        ds.append(dict(target_pollutant=t,source="paired observed train",abs_delta_P50=lo,abs_delta_P90=hi))
        f=labels(t,points(t,True))
        for (m,v,s),g in f.groupby(["model_name","imputation_id","split"]):
            key=dict(target_pollutant=t,model_name=m,imputation_id=v,split=s)
            for group,part in g.groupby("concentration_group"):
                strata.append(dict(**key,concentration_group=group,**metrics(part.y_true,part.y_pred)))
            for group,part in g.groupby("change_group"):
                pred_delta=part.y_pred-part.y_true+part.delta
                rapid.append(dict(**key,change_group=group,direction_accuracy=np.mean(np.sign(pred_delta)==np.sign(part.delta)) if group!="missing_predecessor" else None,**metrics(part.y_true,part.y_pred)))
            for level in ["P80","P90","P95","P99"]:
                b=g[g.y_true>=q[level]]
                high.append(dict(**key,threshold=level,**metrics(b.y_true,b.y_pred)))
            yes=g.y_true>=q["P95"];pred=g.y_pred>=q["P95"]
            tp=(yes&pred).sum();fp=(~yes&pred).sum();tn=(~yes&~pred).sum();fn=(yes&~pred).sum()
            detection.append(dict(**key,tp=tp,fp=fp,tn=tn,fn=fn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),fpr=ratio(fp,fp+tn),miss_rate=ratio(fn,fn+tp)))
        if t not in ["NO","PM2.5"]:continue
        for s,x in raw().query("split!='train'").groupby("split"):
            y=x[col(t)]; above=y>=q["P95"]
            sf=f[f.split==s];groups={key:g.set_index("timestamp").sort_index() for key,g in sf.groupby(["model_name","imputation_id"])}
            split_events=[]
            for i,ys in y[above].groupby(above.ne(above.shift()).cumsum()[above]):
                a,b=ys.index[[0,-1]]; peak=ys.idxmax(); eid=f"{t}_{s}_{a:%m%d%H}"
                event=dict(target_pollutant=t,split=s,event_id=eid,start=a,end=b,hours=len(ys),true_peak_time=peak,true_peak=ys.max(),boundary_truncated=a==y.index[0] or b==y.index[-1],missing_adjacent=any(pd.isna(raw()[col(t)].get(dt)) for dt in (a-pd.Timedelta(hours=1),b+pd.Timedelta(hours=1)) if dt in raw().index))
                events.append(event);split_events.append(event)
                for (m,v),g in groups.items():
                    p=g.loc[a:b];pt=p.y_pred.idxmax();amp=p.y_pred.max()-ys.max()
                    evaluation.append(dict(event_id=eid,target_pollutant=t,split=s,imputation_id=v,model_name=m,pred_peak=p.y_pred.max(),pred_peak_time=pt,amplitude_error=amp,relative_amplitude_error=ratio(amp,ys.max()),timing_error_hours=(pt-peak)/pd.Timedelta(hours=1),error_at_true_peak=p.at[peak,"error"],**metrics(p.y_true,p.y_pred)))
            if s!="test":continue
            ranked=sorted(split_events,key=lambda e:(-e["true_peak"],e["start"]))
            chosen=[(f"peak_{i+1}",e["start"],e["end"]) for i,e in enumerate(ranked[:3])]
            ordinary=sorted(ranked[3:],key=lambda e:e["start"])
            if ordinary:chosen.append(("first_remaining_event",ordinary[0]["start"],ordinary[0]["end"]))
            for v in MAIN:
                change=groups["Informer",v].error.abs()-groups["Informer-LightGBM",v].error.abs()
                for label,dt in [("max_improvement",change.idxmax()),("max_deterioration",change.idxmin())]:
                    chosen.append((label+"_"+v,dt,dt))
            for name,a,b in chosen:
                cid=t+"_"+name; start=max(y.index.min(),a-pd.Timedelta(hours=24));end=min(y.index.max(),b+pd.Timedelta(hours=24))
                cases.append(dict(target_pollutant=t,case_id=cid,selection=name,focus_start=a,focus_end=b,start=start,end=end,post_hoc=True))
                win=sf[sf.timestamp.between(start,end)][GROUP+["timestamp","y_true","y_pred","error"]].copy()
                windows.append(win.assign(case_id=cid))
    rg=pd.DataFrame(rapid); base=rg.query("model_name=='Informer'")[["target_pollutant","split","imputation_id","change_group","rmse"]].rename(columns={"rmse":"informer_rmse"})
    rg=rg.merge(base,on=["target_pollutant","split","imputation_id","change_group"])
    rg["rmse_reduction_vs_informer"]=rg.informer_rmse-rg.rmse
    for name,x in [("concentration_thresholds",qs),("rapid_change_thresholds",ds),("concentration_strata_metrics",strata),("high_concentration_metrics",high),("high_concentration_detection",detection),("rapid_change_metrics",rg),("high_concentration_events",events),("event_level_model_metrics",evaluation),("peak_case_catalog",cases)]:save(mod,name+".csv",x)
    save(mod,"peak_case_series.parquet",pd.concat(windows))

