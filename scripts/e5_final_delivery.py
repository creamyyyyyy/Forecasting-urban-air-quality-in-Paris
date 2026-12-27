"""Index, describe and independently validate the E5 final delivery."""
import os
from e5_final_analysis import (OUT,ROOT,REPORT,OLD,FINAL,MODEL,INFORMER,RES,INTEGRATED,RA,EA,PA,FA,ST,
    TARGETS,VERSIONS,MAIN,INDEX,ids,a3,sha,hashed,runner,s9,publish,csv,save_json,np,pd,read,require)
from e5_preflight import fold_source, FROZEN
import argparse
from pathlib import Path

def table(path):
    return pd.read_csv(OUT/path,float_precision="round_trip")


def catalog():
    rows=[]
    def add(name,path,x,y,filters):
        require(path.is_file(),str(path))
        rows.append(dict(chart=name,source_path=path.relative_to(ROOT).as_posix(),x=x,y=y,filters=filters))
    for target in TARGETS:
        for v in VERSIONS:
            for i in (1,2,3):
                folder=OUT/"tasks"/ids(target)/v/f"fold{i}"
                add("LSTM 折内损失曲线",folder/"epoch_history.csv","epoch","train_mse_scaled,validation_mse_scaled",f"{target}/{v}/fold{i}")
                add("OOF 基础预测及残差",folder/"oof.parquet","timestamp","base_pred_raw,residual_true",f"{target}/{v}/fold{i}")
    for name,path,x,y,filters in [
        ("基础模型残差自相关",RA+"residual_acf.csv","lag","correlation","split=OOF；按 base_model、目标、版本分组"),
        ("两种混合模型性能",RES+"e5_residual_benefit.csv","hybrid_model","hybrid_rmse","同目标及版本比较"),
        ("残差修正收益",RES+"e5_residual_benefit.csv","target_pollutant","improvement_pct","按 hybrid_model、版本和划分分组"),
        ("十模型性能热力图",INTEGRATED+"model_rankings_v2.csv","model_name,target_pollutant","rmse_rank","固定 split、imputation_id"),
        ("MICE 收益拆分",EA+"ensemble_benefit_decomposition.csv","target_pollutant","G_member,G_ensemble","model_name=LSTM-LightGBM；固定 metric 和 split"),
        ("修正前后逐样本误差",RA+"residual_error_changes.parquet","timestamp","base_error,error,delta_se","按污染物、版本和划分"),
        ("残差树特征组重要性",FA+"feature_group_importance.csv","feature_group","group_share","按模型、目标、成员和重要性类型"),
        ("浓度分层",PA+"concentration_strata_metrics.csv","concentration_group","mae,rmse,bias","固定目标、版本、模型和划分"),
        ("固定峰值案例",PA+"peak_case_series.parquet","timestamp","y_true,y_pred","按 case_id、目标、版本"),
        ("固定峰值案例",None,"timestamp","y_true,y_pred","原模型曲线；按相同 case_id 对齐"),
        ("配对 Bootstrap 森林图",ST+"bootstrap_results.csv","comparison_id","observed,ci_low,ci_high","metric=delta_rmse；按污染物分别标坐标单位")]:
        add(name,OUT/path if path else OLD/"peak_analysis/peak_case_series.parquet",x,y,filters)
    csv(OUT/"chart_catalog.csv",pd.DataFrame(rows))


def md_table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def write_text(path,text):
    publish(path,lambda tmp:tmp.write_text(text+"\n",encoding="utf8"))


def report():
    rankings=table(INTEGRATED+"model_rankings_v2.csv")
    scores=rankings[rankings.split=="test"]
    pivot=scores.pivot(index=INDEX,columns="model_name",values="rmse")
    benefit=table(RES+"e5_residual_benefit.csv")
    costs=table(RES+"e5_model_timing.csv")
    e5_time=costs[costs.model_name==MODEL].train_sec.sum()/60
    quality=table(RA+"residual_prediction_metrics.csv").query("split=='test' and imputation_id in ['mean','ensemble']")
    main_ci=table(ST+"bootstrap_results.csv").query("metric=='delta_rmse'")
    sensitivity=table(ST+"bootstrap_block_sensitivity.csv").query("metric=='delta_rmse'")
    stability=sensitivity.groupby("comparison_id").direction.nunique().eq(1).sum()
    counts=main_ci.groupby(["reference","direction"]).size().unstack(fill_value=0)
    counts=counts.reindex(columns=["below_zero","includes_zero","above_zero"],fill_value=0)
    wins=(pivot[MODEL]<pivot["LSTM"]).sum()
    hybrid_wins=(pivot[MODEL]<pivot[INFORMER]).sum()
    stat=main_ci.query("target_pollutant=='PM2.5' and reference=='Random Forest' and candidate_version=='mean'").iloc[0]
    summary=(f"在五种污染物的十项测试集主比较中，LSTM-LightGBM 有 {wins} 项 RMSE 低于独立 LSTM，"
             f"有 {hybrid_wins} 项低于 Informer-LightGBM。PM2.5 Mean 排名第一，相对 RF 的 RMSE 差为 {stat.observed:.5f}，"
             f"24 小时块的逐项 95% 区间为 [{stat.ci_low:.5f}, {stat.ci_high:.5f}]。")
    rows=[]
    for t in TARGETS:
        for v in MAIN:
            z=scores.query("target_pollutant==@t and imputation_id==@v").set_index("model_name")
            val=rankings[(rankings.target_pollutant==t)&(rankings.imputation_id==v)&(rankings.model_name==MODEL)&(rankings.split=="validation")].iloc[0]
            rows.append([t,v,int(z.loc[MODEL,"n"]),f"{val.rmse:.4f}",*[f"{z.loc[m,'rmse']:.4f}" for m in ["LSTM",MODEL,INFORMER]],int(z.loc[MODEL,"rmse_rank"]),z.rmse.idxmin()])
    ranked=md_table(["目标","插补","测试 n","E5 验证 RMSE","LSTM 测试","E5 测试","Informer-LightGBM 测试","E5 排名","测试第一"],rows)
    write_text(OUT/"key_results.md","# E5 主要发现\n\n"+summary+"\n\n"+ranked+
               "\n\nNO2 两种方案的点误差均升高。跨污染物请比较排名、Skill 或相对变化率。CO 保留原数据源单位。")
    peak=table(PA+"high_concentration_metrics.csv").query("split=='test' and threshold=='P95'")
    rapid=table(PA+"rapid_change_metrics.csv").query("split=='test'")
    def scenario_count(f):
        w=f.pivot(index=INDEX,columns="model_name",values="rmse")
        return int((w[MODEL]<w["LSTM"]).sum())
    high=scenario_count(peak)
    up=scenario_count(rapid.query("change_group=='rapid_up'"))
    down=scenario_count(rapid.query("change_group=='rapid_down'"))
    decomp=table(EA+"ensemble_benefit_decomposition.csv")
    dc=decomp[(decomp.model_name==MODEL)&(decomp.split=="test")&(decomp.metric=="rmse")]
    dec=md_table(["目标","Mean RMSE","五成员平均 RMSE","集成 RMSE","成员变化收益","集成平均收益"],
        [[r.target_pollutant,*[f"{v:.4f}" for v in (r.M0,r.M1,r.M2,r.G_member,r.G_ensemble)]] for r in dc.itertuples()])
    qtext=[]
    for model in ["LSTM-LightGBM",INFORMER]:
        q=quality[quality.model_name==model].r2
        qtext.append(f"{model} 的测试残差预测 R² 范围为 {q.min():.3f} 至 {q.max():.3f}，十项中有 {(q>0).sum()} 项大于零")
    feature=table(FA+"feature_group_importance.csv")
    fg=feature.query("importance_type=='gain'").groupby(["model_name","feature_group"]).group_share.mean()
    group_text="；".join(f"{m} 的最高平均 gain 占比为{fg.loc[m].idxmax()}（{fg.loc[m].max():.1%}）" for m in [MODEL,INFORMER])
    boot_table=md_table(["参照","区间全负（E5 误差低）","包含零","区间全正"],[[m,*map(int,row)] for m,row in counts.iterrows()])
    rq=[
        ("RQ5.1","直接实验事实",f"相对独立 LSTM，十项测试配置有 {wins} 项 RMSE 下降。"),
        ("RQ5.2","直接实验事实",f"与 Informer-LightGBM 比较，十项中有 {hybrid_wins} 项最终 RMSE 更低。"),
        ("RQ5.3","统计证据",f"仅 PM2.5 Mean 的 E5 点排名第一；与第二名 RF 的配对区间包含零。"),
        ("RQ5.4","描述性关联","。".join(qtext)+"。残差预测能力随基础模型与目标变化。"),
        ("RQ5.5","描述性关联",f"P95 高浓度、快速上升、快速下降场景中，E5 的测试 RMSE 分别在 {high}、{up}、{down} 个配置低于 LSTM（各十项）。")]
    rqtable=md_table(["问题","证据类型","回答"],rq)
    csv(OUT/"research_question_summary.csv",pd.DataFrame(rq,columns=["question","evidence_type","finding"]))
    config=read(OUT/"freeze.json")
    protocol=(f"输入为过去 24 小时的多变量序列，逐污染物预测下一小时。时间顺序切分为 64% / 16% / 20%。评价仅保留各目标原始观测。"
              f"基础模型沿用单层 64 隐单元 LSTM、显式输出 Dropout 0.2、MSE、Adam、学习率 0.001、批量 32、最多 30 轮、早停耐心 5、种子 42。"
              f"CPU 最多四线程，DataLoader workers 为零。五套 MICE 数据的种子为 42–46。\n\n"
              f"五目标六版本共复用 30 组正式 LSTM 验证与测试原始预测。缺少的折外预测经 90 次扩展窗口 LSTM 训练取得。"
              f"每折从 A3 回执读取拟合、内部早停和 OOF 边界；输入插补器和缩放器限于该折拟合段，目标缩放使用原始有效标签。"
              f"最佳轮次权重用于 OOF 推理。训练 30 棵残差模型（每个模型包含多棵提升树），目标为原始浓度减未截断预测。"
              f"每个模型使用 A3 的 202 列特征，替换基础预测并重算 predicted_change。最终将基础预测加预测残差、截断到非负值；MICE 对同一时刻的五个截断结果取平均。"
              f"基础模型架构与正式 LSTM 协议绑定，未使用测试集调整参数。\n\nLightGBM 的冻结参数为 `{json_text(config['residual'])}`。")
    assets=md_table(["目录（相对 E5 根目录）","内容"],[
        ("preflight/、freeze.json","复用清单、三折实际边界、特征映射、配置与文件指纹"),
        ("tasks/、results/","正式模型、逐轮日志、逐点预测、分目标回执与全局收益/耗时"),
        ("integrated/","五目标十模型两个划分的总表、单版本明细、排名和 Skill"),
        ("analysis/","残差、集成、特征、浓度事件及配对块抽样结果"),
        ("chart_catalog.csv、audit.json","图表数据路径和用法、总体验收及交付指纹")])
    report_body=f"""# E5　LSTM-LightGBM 异构残差学习补充实验

{summary}

## 研究背景与控制变量

阶段 9 显示 Informer 残差修正能够降低部分误差，但各目标最优模型不同。E5 在同一巴黎小时序列上替换基础模型，核查 LSTM 的剩余误差能否进一步预测。数据版本、评价时刻、残差特征、树参数及非负截断规则沿用原方案。

## 数据、资产和训练协议

{protocol}

## 正式结果与十模型比较

{ranked}

完整主表含 200 条验证/测试记录，单版本表含 600 条。RMSE 单位随目标，CO 保留待确认的源单位。Skill 定义为 1 − 模型 RMSE / 同配置 Persistence RMSE。跨目标以无量纲指标比较。

## 残差收益、可预测性及特征利用

{'。'.join(qtext)}。残差指标以原浓度尺度的验证/测试标签计算。逐样本平方误差收益为基础模型平方误差减混合模型平方误差；正值表示混合预测误差下降。分层总和可回算整体 MSE 变化。

{group_text}。重要性按单棵提升模型的总 gain 或总 split 归一化，沿用阶段 9 互斥分组；滚动量优先归入滚动统计。重要性反映树的分裂行为。较准确的基础模型可能留下较少可预测误差，这属于机制假设，现有设计无法识别单个网络组件的因果作用。

## MICE 收益拆分

{dec}

成员变化收益衡量 Mean 模型与五成员平均指标的差，集成平均收益衡量成员平均指标与逐时集成指标的差。二者之和为总体收益；成员变化混合了插补、训练与随机波动。各配置还保留了成员预测离散度。

## 高浓度、快速变化和峰值事件

沿用各目标训练集 P95 高浓度阈值和绝对逐时变化 P90 快变阈值。十个主配置中，高浓度样本有 {high} 项测试 RMSE 优于 LSTM，快速上升有 {up} 项，快速下降有 {down} 项。浓度分层表另保留 MAE、Bias 和样本量。高浓度识别表给出 Precision、Recall 和 F1。PM2.5 和 NO 的事件及峰值曲线使用阶段 9 既定窗口，保持相同案例边界。

## 配对移动块 Bootstrap

1752 个连续测试小时保留各目标观测掩码。按配对时间块抽取 5000 次，种子 42，主块长 24 小时，使用 95% 百分位区间。统计量为候选减参照 RMSE，负值有利于 E5。

{boot_table}

对 LSTM 和 Informer-LightGBM 的 20 项核心比较另核查 12、48、72 小时块长。{stability} 项在四个块长下的区间方向分类一致。区间为逐项探索估计，未做多重比较校正。固定预测重采样刻画给定预测在该测试时段的抽样波动，未覆盖重新训练或换年份的不确定性。

## 研究问题与限制

{rqtable}

仅使用一个城市和既定时段；插补方案比较采用同一批冻结数据，基础模型在不同历史长度上产生 OOF 与正式预测，可能存在分布差异。CO 单位未换算。不同污染物的原始 RMSE 不作平均。

## 训练成本、数据资产与验收

E5 折内 LSTM 与残差树共 120 项，累计增量拟合 {e5_time:.2f} 分钟。既有最终 LSTM 权重及预测复用。计时表分别标明 E5 增量与原实验历史训练，机器负载及执行环境会影响横向耗时比较。

{assets}

正式训练入口为 `scripts/16_e5_lstm_lightgbm.py run --target <目标> --resume`，发布入口为 `scripts/e5_publish_target.py --target <目标>`，各目标以 `--validate` 回算预测和指标。汇总与复核命令如下。

```powershell
$env:PM25_TORCH_SITE='D:/torchvenv/Lib/site-packages'
D:/python312/python.exe -B scripts/e5_final_analysis.py
D:/python312/python.exe -B scripts/e5_final_delivery.py
D:/python312/python.exe -B scripts/e5_final_delivery.py --validate
```

验收覆盖五目标六版本、冻结输入与已有结果指纹、折外对齐、融合与截断、MICE 对齐均值、主要指标、九模型原始记录、Bootstrap 比较数与输出文件。检查范围和指纹见 [E5 总体验收](../outputs/stage9_5_e5_lstm_lightgbm/audit.json)。"""
    write_text(REPORT,report_body.replace("30 棵残差模型（每个模型包含多棵提升树）","30 个 LightGBM 残差模型").replace("单棵提升模型","单个提升模型"))


def json_text(data):
    import json
    return json.dumps(data,ensure_ascii=False)


def checks():
    receipt=read(OUT/"analysis/analysis_receipt.json")
    require(runner.check_freeze()==receipt["freeze_sha256"],"Frozen configuration")
    hashed(receipt["sources"])
    for path,r in receipt["outputs"].items():
        require(sha(OUT/path)==r["sha256"],path)
    history=read(OLD/"frozen_inputs.json")
    history.update(read(OLD/"delivery.json")["files"])
    hashed(history)
    keys=INDEX+["model_name"]
    for part,count in [("summary",200),("single",600)]:
        f=table(INTEGRATED+f"all_pollutants_{part}_v2.csv")
        orig=pd.read_csv(FINAL.parent/f"all_pollutants_{part}.csv",float_precision="round_trip")
        pd.testing.assert_frame_equal(f[f.model_name!=MODEL].reset_index(drop=True),orig)
        require(len(f)==count and not f.duplicated(keys).any(),part)
    bootstrap=table(ST+"bootstrap_results.csv").query("metric=='delta_rmse'")
    sens=table(ST+"bootstrap_block_sensitivity.csv").query("metric=='delta_rmse'")
    require(len(bootstrap)==50 and len(sens)==80 and set(sens.block_hours)=={12,24,48,72},"Bootstrap scope")
    require((bootstrap.valid_replicates==5000).all() and (bootstrap.grid_hours==1752).all(),"Bootstrap settings")
    for t in TARGETS:
        f=pd.read_parquet(OUT/RES/ids(t)/"e5_predictions.parquet")
        for field in ["y_pred","y_pred_raw","base_pred","base_pred_raw","residual_pred"]:
            wide=f.pivot(index="timestamp",columns="imputation_id",values=field)
            require(not wide.isna().any().any(),"Five members")
            np.testing.assert_allclose(wide.ensemble,wide[VERSIONS[1:]].mean(axis=1),atol=1e-12,rtol=0)
        for v in VERSIONS:
            root=OUT/"tasks"/ids(t)/v
            runner.inspect_result(root,t,v,receipt["freeze_sha256"])
            tr=pd.read_parquet(root/"residual/residual_training.parquet")
            schema=read(a3(t,v,"a3")/"settings.json")
            meta=read(root/"residual/done.json")
            require(meta["parameters"]==schema["parameters"] and meta["features"]==schema["features"],"A3 schema")
            for i in (1,2,3):
                bounds,_,feat=fold_source(t,v,i)
                require(bounds["fit_end"]<bounds["internal_val_start"]<=bounds["internal_val_end"]<bounds["prediction_start"],"OOF order")
                oof=pd.read_parquet(root/f"fold{i}/oof.parquet")
                frozen=pd.read_parquet(feat)
                require(frozen.index.equals(oof.index),"OOF coverage")
                frozen["y_pred_base_raw"]=oof.base_pred_raw
                frozen["predicted_change"]=oof.base_pred_raw-frozen[s9.col(t)+"_lag1"]
                np.testing.assert_allclose(tr.loc[oof.index,meta["features"]],frozen,rtol=0,atol=1e-12)
    return dict(historical_files_verified=len(history),formal_tasks=120,single_versions=30,ensembles=5,
                main_metric_rows=200,single_metric_rows=600,main_bootstrap_comparisons=50,
                sensitivity_comparisons=20,replicates=5000,validated_fold_matrices=90,freeze_sha256=receipt["freeze_sha256"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate",action="store_true")
    args=parser.parse_args()
    stats=checks()
    audit=OUT/"audit.json"
    if args.validate:
        meta=read(audit)
        require(meta["checks"]==stats and meta["status"]=="passed","Audit scope")
        hashed(meta["files"])
        print("Read-only verification passed",stats,flush=True)
        return
    catalog()
    report()
    receipt=read(OUT/"analysis/analysis_receipt.json")
    paths=[REPORT,OUT/"key_results.md",OUT/"chart_catalog.csv",OUT/"research_question_summary.csv",
           OUT/"analysis/analysis_receipt.json",*[OUT/p for p in receipt["outputs"]]]
    for p in [Path(__file__),Path(__file__).with_name("e5_final_analysis.py")]:
        paths.append(p.resolve())
    save_json(audit,dict(status="passed",checks=stats,files={p.relative_to(ROOT).as_posix():sha(p) for p in paths}))
    print("Published",len(paths),"verified files")


if __name__=="__main__":
    main()

