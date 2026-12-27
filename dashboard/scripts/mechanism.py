"""Prepare the frozen residual-learning and research-insight figures (C13–C20)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PERF = '04_model_performance/'
RES = '05_residual_analysis/e5/residual_analysis/'
PEAK = '06_peak_analysis/'
P9 = PEAK + 'stage9/peak_analysis/'
P5 = PEAK + 'e5/peak_analysis/'
STAT = '07_statistical_analysis/'
VERSIONS = ['mean', 'ensemble']
BASES = ['Informer', 'LSTM']
TARGETS = ['PM2.5', 'PM10', 'NO', 'NO2', 'CO']
MODELS = ['Persistence', 'LightGBM', 'Informer-LightGBM', 'LSTM-LightGBM']
PRED = PERF + 'predictions/'
WINDOW = '05_residual_analysis/pm25_stage9/residual_analysis/residual_case_catalog.csv'
UNIT = '随目标取原浓度单位；CO 原数据源单位待确认'


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf-8')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(df, fields):
    return df[fields.split()].to_dict('records')


def times(index):
    return pd.DatetimeIndex(index).strftime('%Y-%m-%d %H:%M:%S').tolist()


def nullable(series):
    return [float(x) if pd.notna(x) else None for x in series]


def hourly(root, target):
    return pd.read_parquet(root / (PRED + target.replace('.', '') + '.parquet'),
                           columns=['timestamp', 'imputation_id', 'split', 'model_name', 'observed',
                                    'y_true', 'y_pred_base_raw', 'residual_true', 'residual_pred', 'y_pred'])


def prepare_residuals(root, out):
    summary = pd.read_csv(root / (PERF + 'e3_ablation.csv')).query("imputation_id=='ensemble' and split=='test'")
    benefit = pd.read_csv(root / (PERF + 'e5_residual_benefit.csv')).query("split=='test'")
    cont = pd.read_csv(root / (RES + 'residual_error_contribution.csv')).query(
        "target_pollutant=='NO2' and split=='test' and model_name=='LSTM-LightGBM' and dimension in ['overall','concentration_group']")
    th = pd.read_csv(root / (P9 + 'concentration_thresholds.csv')).set_index('target_pollutant')
    write(out/'residual/summary.json', dict(
        ablation=rows(summary, 'model_name model_variant n mae rmse r2'),
        benefits=rows(benefit, 'target_pollutant imputation_id base_model hybrid_model base_rmse hybrid_rmse improvement_pct'),
        contributions=rows(cont, 'imputation_id dimension group n delta_se_sum'),
        thresholds=th[['P50','P80','P95']].to_dict('index')))
    metrics = pd.read_csv(root / (RES + 'residual_prediction_metrics.csv')).query("split=='test'").set_index(
        ['target_pollutant','imputation_id','model_name'])
    w = pd.read_csv(root / WINDOW).set_index('case_id').loc['fixed_start']
    day = pd.date_range(w.start, w.end, freq='h')
    for target in TARGETS:
        full = hourly(root, target).query("split=='test'")
        for version in VERSIONS:
            selection = full.loc[full.imputation_id.eq(version)]
            models = {}
            common_times = None
            for base in BASES:
                hybrid = base + '-LightGBM'
                points = selection.loc[selection.model_name.eq(hybrid)].set_index('timestamp').sort_index()
                basepoints = selection.loc[selection.model_name.eq(base)].set_index('timestamp').sort_index()
                assert points.index.is_unique and points.observed.all() and points.index.equals(basepoints.index)
                if common_times is not None:
                    assert points.index.equals(common_times)
                common_times = points.index
                actual, pred = points.residual_true, points.residual_pred
                np.testing.assert_allclose(points.y_true - points.y_pred_base_raw, actual, atol=1e-10)
                if version == 'ensemble':
                    members = full.loc[full.model_name.eq(hybrid) & full.imputation_id.str.startswith('mice_')].copy()
                    sums = members.groupby('timestamp')
                    assert (sums.imputation_id.nunique() == 5).all()
                    for c in ['y_pred_base_raw','residual_pred','y_pred']:
                        np.testing.assert_allclose(points[c], sums[c].mean().loc[points.index], atol=1e-9)
                metric = metrics.loc[target,version,hybrid]
                r2 = 1 - ((actual-pred)**2).sum()/((actual-actual.mean())**2).sum()
                np.testing.assert_allclose([metric.r2,metric.pearson], [r2,actual.corr(pred)], atol=1e-9)
                sample = points.reindex(day)
                models[base] = dict(actual=actual.tolist(), predicted=pred.tolist(),r2=metric.r2,pearson=metric.pearson,
                                    demo=dict(timestamps=times(day), observed=nullable(sample.y_true),
                                              base=nullable(basepoints.reindex(day).y_pred),base_raw=nullable(sample.y_pred_base_raw),
                                              correction=nullable(sample.residual_pred),final=nullable(sample.y_pred)))
            write(out / f"residual/{target.replace('.','')}_{version}.json", dict(timestamps=times(common_times),models=models))


def prepare_insights(root, out):
    cases = pd.read_csv(root / (P9+'peak_case_catalog.csv'))
    official = pd.read_csv(root / (PERF+'all_pollutants_summary_v2.csv')).query("split=='test'")
    thresholds = pd.read_csv(root / (P9+'concentration_thresholds.csv')).set_index('target_pollutant').P95
    event_data = pd.concat([pd.read_parquet(root / (prefix+'peak_case_series.parquet')) for prefix in [P9,P5]])
    for case in cases.itertuples():
        span = pd.date_range(case.start, case.end, freq='h')
        for version in VERSIONS:
            obs = event_data.loc[event_data.case_id.eq(case.case_id) & event_data.imputation_id.eq(version)
                                 & event_data.model_name.isin(MODELS) & event_data.split.eq('test')]
            assert len(obs) and obs.timestamp.between(span[0], span[-1]).all()
            assert obs.groupby('timestamp').y_true.nunique().eq(1).all()
            wide = obs.pivot(index='timestamp',columns='model_name',values='y_pred')
            assert wide.notna().all().all()
            wide = wide.reindex(span)
            truth = obs.drop_duplicates('timestamp').set_index('timestamp').y_true.reindex(span)
            write(out / f'insights/{case.case_id}_{version}.json', dict(
                timestamps=times(span), observed=nullable(truth),threshold=thresholds[case.target_pollutant],
                predictions={m:nullable(wide[m]) for m in MODELS}))
    change = pd.read_csv(root / (P5+'rapid_change_metrics.csv')).query(
        "split=='test' and change_group in ['rapid_up','rapid_down']").set_index(
            ['target_pollutant','imputation_id','change_group','model_name'])
    frozen = pd.read_csv(root / (P9+'rapid_change_thresholds.csv')).set_index('target_pollutant').abs_delta_P90
    rapid = []
    for (target,version,group,base), row in change.iterrows():
        if base not in BASES:
            continue
        hybrid = change.loc[target,version,group,base+'-LightGBM']
        assert row.n == hybrid.n
        rapid.append(dict(target_pollutant=target,imputation_id=version,change_group=group,base_model=base,
                          n=int(row.n),base_rmse=row.rmse,hybrid_rmse=hybrid.rmse,
                          improvement_pct=100*(1-hybrid.rmse/row.rmse),threshold=frozen[target]))
    forest = []
    for stage in ['stage9','e5']:
        folder = root / STAT / stage / 'statistical_tests'
        boot = pd.read_csv(folder / 'bootstrap_results.csv').query(
            "metric=='relative_rmse_pct' and block_hours==24 and valid_replicates==5000 and candidate_version==reference_version")
        wanted = [('Informer-LightGBM','Informer')] if stage=='stage9' else [
            ('LSTM-LightGBM','LSTM'),('LSTM-LightGBM','Informer-LightGBM'),('LSTM-LightGBM','LightGBM')]
        boot = boot.loc[[pair in wanted for pair in zip(boot.candidate,boot.reference)]]
        ids = pd.read_csv(folder / 'bootstrap_comparison_registry.csv')
        keys = ['comparison_id','target_pollutant','candidate','reference','candidate_version','reference_version']
        check = boot.merge(ids[keys],on=keys,validate='one_to_one')
        assert len(check)==len(boot)
        forest.extend(rows(boot,'comparison_id target_pollutant candidate reference candidate_version observed ci_low ci_high valid_hours valid_replicates block_hours'))
    prof = official.pivot(index=['target_pollutant','model_name'],columns='imputation_id',values='rmse')
    winners = official.loc[official.groupby(['target_pollutant','imputation_id']).rmse.idxmin()]
    benefit = pd.read_csv(root / (PERF+'e5_residual_benefit.csv')).query("split=='test' and base_model=='LSTM'")
    rise = pd.DataFrame(rapid).query("change_group=='rapid_up' and base_model=='LSTM'")
    findings = [
        dict(title='MICE 的收益随配置变化',value=f"{int((prof.ensemble<prof['mean']).sum())}/{len(prof)}",
             detail='五种污染物与十模型逐配置配对，MICE 集成测试 RMSE 低于 Mean 的组合数。',page='imputation'),
        dict(title='残差修正依赖基础模型',value=f'{int((benefit.improvement_pct>0).sum())}/{len(benefit)}',
             detail='E5 中 LSTM 经残差修正后测试 RMSE 降低的目标与方案组合数。',page='residual'),
        dict(title='传统模型仍具有竞争力',value=f'{int(winners.model_name.isin(["Random Forest","LightGBM","Persistence"]).sum())}/{len(winners)}',
             detail='RF、LightGBM 或 Persistence 取得该目标和方案最低测试 RMSE 的次数。',page='performance'),
        dict(title='快速上升需要单独评价',value=f'{int((rise.improvement_pct>0).sum())}/{len(rise)}',
             detail='快速上升子集中 LSTM-LightGBM 优于 LSTM 的组合数；场景阈值来自训练期。',page='insights')]
    write(out/'insights/summary.json', dict(events=rows(cases,'case_id target_pollutant selection start end focus_start focus_end'),
                                            rapid=rapid,forest=forest,findings=findings))


def prepare(root: Path, out: Path):
    prepare_residuals(root,out)
    prepare_insights(root,out)
    return mapping()



def mapping():
    residual = 'residual/summary.json'
    insights = 'insights/summary.json'
    brief = [
        (13,'PM2.5 残差消融',PERF+'e3_ablation.csv','model_variant → A1/A2/A3；mae,rmse,r2,n','imputation_id=ensemble, split=test','直接读冻结指标','MAE/RMSE µg/m³，R² 无量纲','PM2.5 三个正式消融组',residual),
        (14,'两种残差框架收益',PERF+'e5_residual_benefit.csv；'+PERF+'all_pollutants_summary_v2.csv','target_pollutant,imputation_id,base_model,hybrid_model,base_rmse,hybrid_rmse,improvement_pct','split=test；mean/ensemble','100×(1−混合RMSE/基础RMSE)，与发布改善率核对','%','5 目标 × 2 版本 × 2 基础模型',residual),
        (15,'真实与预测残差',PRED+'{PM25,PM10,NO,NO2,CO}.parquet；'+RES+'residual_prediction_metrics.csv；'+WINDOW,'timestamp,y_true,y_pred_base_raw,residual_true,residual_pred,y_pred,model_name,r2,pearson','测试、已观测、两混合模型、mean/ensemble','逐点真实残差=y_true−raw基础预测；MICE 比较五成员平均修正与对应真实残差；正式最终预测为成员截断后平均。演示为固定首日有效值，缺口填 null',UNIT,'全体目标有效测试小时；演示为 2023-10-20','residual/{污染物}_{mean|ensemble}.json'),
        (16,'NO2 修正误差贡献',RES+'residual_error_contribution.csv；'+P9+'concentration_thresholds.csv','dimension,group,n,delta_se_sum；P50,P80,P95','NO2、LSTM-LightGBM、test、mean/ensemble、overall/concentration_group','组内 Σ[(y−基础评分预测)²−(y−混合预测)²]；对照整体与逐时平方误差差额','(µg/m³)²','NO2 全部有效测试小时，以训练期 P50/P80/P95 划四组',residual),
        (17,'基础与混合模型 RMSE',PERF+'e5_residual_benefit.csv；'+PERF+'all_pollutants_summary_v2.csv','base_model,hybrid_model,base_rmse,hybrid_rmse','test；选择目标与 mean/ensemble','直接读取已核对的基础/混合指标并连接',UNIT,'两基础模型与对应混合模型',residual),
        (18,'固定峰值事件',P9+'peak_case_catalog.csv；'+P9+'peak_case_series.parquet；'+P5+'peak_case_series.parquet；'+P9+'concentration_thresholds.csv','case_id,start,end,focus_start,focus_end,timestamp,y_true,y_pred,model_name,P95','PM2.5/NO、原固定案例、测试、mean/ensemble','依原案例时间戳对齐四模型；补全小时网格，缺失留 null；按目标显示训练 P95','µg/m³','16 个已登记案例及各自冻结窗口',insights+'；insights/{case_id}_{mean|ensemble}.json'),
        (19,'快速变化情景收益',P5+'rapid_change_metrics.csv；'+P9+'rapid_change_thresholds.csv','change_group,model_name,imputation_id,target_pollutant,rmse,n,abs_delta_P90','test、rapid_up/rapid_down、两基础模型及对应混合模型','同组样本计算 100×(1−混合RMSE/基础RMSE)','改善率 %；阈值与 RMSE 为目标源单位','相邻有效小时变化绝对值达到冻结训练 P90，按符号分组',insights),
        (20,'配对 Bootstrap 统计证据',STAT+'{stage9,e5}/statistical_tests/{bootstrap_results,bootstrap_comparison_registry}.csv','comparison_id,candidate,reference,candidate_version,observed,ci_low,ci_high,valid_hours,valid_replicates','relative_rmse_pct、24 h、5000 次、同版本、四组指定比较','直接取相对 RMSE 差的原点估计及原百分位区间，候选减参照','%','1752 连续测试小时内保留目标掩码；逐项 95% 区间',insights)]
    return [dict(id=f'C{n}',page='异构残差学习' if n<=17 else '深度发现与结论',title=name,source=src,fields=fields,
                 filters=filters,aggregation=aggregation,unit=unit,scope=scope,output=output,status='已核验') for
            n,name,src,fields,filters,aggregation,unit,scope,output in brief]


def validate(root: Path,out: Path):
    """Read the exported JSON, reconcile frozen metric tables and hourly data."""
    res=read(out/'residual/summary.json')
    insights=read(out/'insights/summary.json')
    formal=pd.read_csv(root/(PERF+'all_pollutants_summary_v2.csv')).query("split=='test'").set_index(
        ['target_pollutant','imputation_id','model_name'])
    e3=pd.read_csv(root/(PERF+'e3_ablation.csv')).query("split=='test' and imputation_id=='ensemble'").set_index('model_variant')
    assert len(res['ablation'])==3
    for r in res['ablation']:
        np.testing.assert_allclose([r[k] for k in ['mae','rmse','r2']],e3.loc[r['model_variant'],['mae','rmse','r2']].to_numpy(float))
    for r in res['benefits']:
        t,v=r['target_pollutant'],r['imputation_id']
        a=formal.loc[t,v,r['base_model']].rmse
        b=formal.loc[t,v,r['hybrid_model']].rmse
        np.testing.assert_allclose([r['base_rmse'],r['hybrid_rmse'],r['improvement_pct']],[a,b,100*(1-b/a)],atol=1e-10)
    weights=pd.DataFrame(res['contributions'])
    no2=hourly(root,'NO2')
    for v in VERSIONS:
        part=weights.loc[(weights.imputation_id==v)&(weights.dimension=='concentration_group')]
        overall=weights.loc[(weights.imputation_id==v)&(weights.dimension=='overall')].iloc[0]
        scored=no2.query("split=='test' and imputation_id==@v")
        wide=scored.pivot(index='timestamp',columns='model_name',values='y_pred')
        truth=scored.drop_duplicates('timestamp').set_index('timestamp').y_true.reindex(wide.index)
        se=(truth-wide.LSTM)**2-(truth-wide['LSTM-LightGBM'])**2
        np.testing.assert_allclose([overall.delta_se_sum,part.delta_se_sum.sum()],[se.sum()]*2,atol=1e-7)
        assert part.n.sum()==overall.n==len(se)
        q=res['thresholds']['NO2']
        labels=np.select([truth<q['P50'],truth<q['P80'],truth<q['P95']],['low','ordinary','elevated'],default='high')
        for r in part.itertuples():
            assert (labels==r.group).sum()==r.n
            np.testing.assert_allclose(se[labels==r.group].sum(),r.delta_se_sum,atol=1e-7)
    count=0
    for t in TARGETS:
        d=hourly(root,t)
        for v in VERSIONS:
            payload=read(out/f"residual/{t.replace('.','')}_{v}.json")
            for b in BASES:
                c=payload['models'][b]
                src=d.loc[d.model_name.eq(b+'-LightGBM')&d.imputation_id.eq(v)&d.split.eq('test')].sort_values('timestamp')
                assert times(src.timestamp)==payload['timestamps']
                np.testing.assert_allclose(c['actual'],src.residual_true)
                np.testing.assert_allclose(c['predicted'],src.residual_pred)
                demo=c['demo']
                assert len(demo['timestamps'])==24
                expected=src.set_index('timestamp').y_pred.reindex(pd.to_datetime(demo['timestamps']))
                np.testing.assert_allclose(np.array(demo['final'],dtype=float),expected,equal_nan=True)
                count+=len(src)
    curves=pd.concat([pd.read_parquet(root/(pre+'peak_case_series.parquet')) for pre in [P9,P5]])
    for case in insights['events']:
        for v in VERSIONS:
            obj=read(out/f"insights/{case['case_id']}_{v}.json")
            grid=pd.date_range(case['start'],case['end'],freq='h')
            assert times(grid)==obj['timestamps']
            subset=curves.loc[curves.case_id.eq(case['case_id']) & curves.imputation_id.eq(v)]
            for m in MODELS:
                series=subset.loc[subset.model_name.eq(m)].set_index('timestamp').reindex(grid)
                np.testing.assert_allclose(np.array(obj['predictions'][m],dtype=float),series.y_pred,equal_nan=True)
                np.testing.assert_allclose(np.array(obj['observed'],dtype=float),series.y_true,equal_nan=True)
    frozen_rapid=pd.read_csv(root/(P5+'rapid_change_metrics.csv')).query("split=='test'").set_index(
        ['target_pollutant','imputation_id','change_group','model_name'])
    for r in insights['rapid']:
        idx=(r['target_pollutant'],r['imputation_id'],r['change_group'])
        b=frozen_rapid.loc[(*idx,r['base_model'])]
        h=frozen_rapid.loc[(*idx,r['base_model']+'-LightGBM')]
        assert b.n==h.n==r['n']
        np.testing.assert_allclose([r['base_rmse'],r['hybrid_rmse'],r['improvement_pct']],[b.rmse,h.rmse,100*(1-h.rmse/b.rmse)])
    forest=pd.DataFrame(insights['forest'])
    assert len(forest)==40 and not forest.duplicated(['candidate','reference','candidate_version','target_pollutant']).any()
    original=pd.concat([pd.read_csv(root/STAT/s/'statistical_tests/bootstrap_results.csv') for s in ['stage9','e5']])
    original=original.query("metric=='relative_rmse_pct' and block_hours==24").set_index('comparison_id')
    for r in forest.itertuples():
        source=original.loc[r.comparison_id]
        np.testing.assert_allclose([r.observed,r.ci_low,r.ci_high],[source.observed,source.ci_low,source.ci_high])
        a=formal.loc[r.target_pollutant,r.candidate_version,r.candidate].rmse
        b=formal.loc[r.target_pollutant,r.candidate_version,r.reference].rmse
        np.testing.assert_allclose(r.observed,100*(a-b)/b,atol=1e-8)
    return {'E3_rows':len(res['ablation']),'residual_benefit_pairs':len(res['benefits']),
            'residual_test_rows':count,'contribution_versions':len(VERSIONS),'fixed_peak_cases':len(insights['events']),
            'rapid_scenario_pairs':len(insights['rapid']),'relative_bootstrap_intervals':len(forest),
            'ensemble_definition':'member-level clipping precedes averaging in the final ensemble forecast',
            'findings':insights['findings']}

