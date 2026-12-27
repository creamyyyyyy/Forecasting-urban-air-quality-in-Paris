"""Render presentation figures exclusively from accepted stage 8.5/9 tables."""
import os
import tempfile
from pathlib import Path

from e4_final_io import OUT, TARGETS, MODELS, pd, np
os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"paris_report_matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib import font_manager

BASE=Path("outputs/stage9_analysis/five_pollutants")
TARGET=["PM2.5","PM10","NO","NO2","CO"]
LABEL=["PM2.5","PM10","NO","NO2","CO"]
SHORT=dict(zip(MODELS,["Persistence","周持续性","RF","GBM","Stacking","LightGBM","LSTM","Informer","Informer-LightGBM"]))
BLUE="#215972"; TEAL="#08796e"; RED="#b34a3d"; GOLD="#c38122"; SLATE="#567084"
COLORS=[BLUE,TEAL,GOLD,RED,"#72529b"]
MAP=LinearSegmentedColormap.from_list("skill",["#b85946","#fbfaf6","#259185"])
def configure():
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():font_manager.fontManager.addfont(str(font))
    family=FontProperties(fname=str(font)).get_name() if font.exists() else "Noto Sans CJK SC"
    plt.rcParams.update({"font.family":family,"axes.unicode_minus":False,"font.size":12,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#334754","text.color":"#233641","xtick.color":"#324955","ytick.color":"#324955","svg.fonttype":"path","legend.frameon":False,"axes.axisbelow":True,"svg.hashsalt":"paris-frozen"})
def render(pack):
    configure(); rows=[]
    for d in ["01_可插图件","02_重绘数据"]:(pack/d).mkdir(parents=True,exist_ok=True)
    def fig(n=1):
        f,axes=plt.subplots(1,n,figsize=(12.8,7.2),squeeze=False)
        f.subplots_adjust(left=.12,right=.97,bottom=.19,top=.78,wspace=.30)
        return f,axes[0]
    def finish(f,slug,title,caption,source,selection,frame):
        base=f"{len(rows)+1:02d}_{slug}"
        paths={ext:f"01_可插图件/{base}.{ext}" for ext in ["png","svg"]}
        paths["csv"]=f"02_重绘数据/{base}.csv"
        f.text(.07,.92,title,fontsize=22,weight="bold",va="center")
        f.text(.07,.848,caption,fontsize=12,va="center",color=SLATE)
        for ext in ["png","svg"]:f.savefig(pack/paths[ext],dpi=180,facecolor="white")
        plt.close(f)
        frame.to_csv(pack/paths["csv"],index=False,encoding="utf-8-sig")
        rows.append(dict(编号=len(rows)+1,标题=title,图注=caption,筛选与处理=selection,来源=source.as_posix(),**paths))
    def bars(ax,f,idx,series,order,colors,ylabel):
        x=np.arange(len(order));w=.78/len(series)
        for i,(column,label) in enumerate(series):
            ax.bar(x+(i-(len(series)-1)/2)*w,f.set_index(idx).loc[order,column],w*.93,label=label,color=colors[i])
        ax.set_xticks(x,order);ax.set_ylabel(ylabel);ax.grid(axis="y",alpha=.18);ax.legend()
    def heat(source,field,title,slug,caption,condition,fmt):
        d=pd.read_csv(source).query(condition);m=d.pivot(index="model_name",columns="target_pollutant",values=field).reindex(index=MODELS,columns=TARGET)
        f,(ax,)=fig();f.subplots_adjust(left=.235,bottom=.12,top=.80)
        a=m.to_numpy();norm=TwoSlopeNorm(vmin=min(-.001,a.min()),vcenter=0,vmax=max(.001,a.max()))
        im=ax.imshow(a,cmap=MAP,norm=norm,aspect="auto");f.colorbar(im,ax=ax,fraction=.025,pad=.025)
        ax.set_xticks(range(5),LABEL);ax.set_yticks(range(9),[SHORT[k] for k in MODELS])
        for i,j in np.ndindex(a.shape):
            ax.text(j,i,format(a[i,j],fmt),ha="center",va="center",color="white" if norm(a[i,j])<.16 or norm(a[i,j])>.84 else "#19333c",fontsize=11)
        finish(f,slug,title,caption,source,condition,d)
    src=OUT/"pollutant_sample_counts.csv";d=pd.read_csv(src);f,(ax,)=fig()
    bars(ax,d.pivot(index="target_pollutant",columns="split",values="n").reset_index(),"target_pollutant",[("train","训练"),("validation","验证"),("test","测试")],TARGET,[BLUE,GOLD,TEAL],"有效小时数")
    finish(f,"样本规模","五种污染物的有效样本规模","同一污染物的九个模型使用相同评价时刻；PM10 验证集仅 878 个有效小时。",src,"按目标和划分读取 n",d)
    src=BASE/"data_analysis/acf_by_lag.csv";d=pd.read_csv(src).query("split=='train' and imputation_id=='observed'");f,(ax,)=fig()
    for t,c,l in zip(TARGET,COLORS,LABEL):
        g=d[d.target_pollutant==t];ax.plot(g.lag,g.acf,label=l,color=c,lw=2)
    ax.set(xlabel="滞后小时",ylabel="有效观测对的相关系数",xlim=(1,168));ax.set_xticks([1,24,48,72,96,120,144,168]);ax.grid(alpha=.15);ax.legend(ncols=5)
    finish(f,"时序相关","最近一小时的相关性强于一周前","训练期仅配对真实小时索引上的有效观测。各污染物 Lag-1 为 0.912–0.973。",src,"train / observed / lag 1–168",d)
    src=BASE/"data_analysis/data_distribution_summary.csv";d=pd.read_csv(src);d["缺失率_pct"]=100*d.missing_rate
    f,(ax,)=fig();bars(ax,d.pivot(index="target_pollutant",columns="split",values="缺失率_pct").reset_index(),"target_pollutant",[("train","训练"),("validation","验证"),("test","测试")],TARGET,[BLUE,GOLD,TEAL],"原始浓度缺失率（%）")
    finish(f,"观测缺失","PM10 验证期的缺失率达到 37.38%","测试期缺失率降至 3.42%。两个时期的排名对应不同的样本构成。",src,"所有源小时；100 × missing_rate",d)
    src=BASE/"imputation_analysis/imputation_metrics_extended.csv";d=pd.read_csv(src).query("variable=='PM2_5' and imputation_id in ['mean','ensemble']").copy()
    d["场景"]=d.scenario.map({"random_5pct":"随机 5%","random_10pct":"随机 10%","block_12h":"连续 12 小时"})
    f,(ax,)=fig();bars(ax,d.pivot(index="场景",columns="imputation_id",values="rmse").reset_index(),"场景",[("mean","Mean"),("ensemble","五套 MICE 均值")],["随机 5%","随机 10%","连续 12 小时"],[BLUE,TEAL],"插补 RMSE（µg/m³）")
    finish(f,"人工遮蔽","连续遮蔽时，PM2.5 的插补收益明显缩小","随机 5%、随机 10% 和连续 12 小时遮蔽下，RMSE 分别下降 45.53%、58.15% 和 2.06%。",src,"E1 / PM2_5 / mean, ensemble",d)
    heat(OUT/"mice_benefit_by_pollutant.csv","rmse_reduction_pct","MICE 使 45 组测试比较中的 33 组 RMSE 下降","MICE整体收益","相对 Mean 的 RMSE 降幅（%）。绿色为改善，红色为恶化。","split=='test'","+.1f")
    src=BASE/"ensemble_analysis/ensemble_benefit_decomposition.csv";d=pd.read_csv(src).query("split=='test' and metric=='rmse' and ((model_name=='Informer') or (model_name=='LSTM' and target_pollutant=='NO') or (model_name=='Informer-LightGBM' and target_pollutant=='CO'))").copy()
    d["配置"]=d.target_pollutant+" · "+d.model_name;f,(ax,)=fig();f.subplots_adjust(left=.26,bottom=.15)
    y=np.arange(len(d));ax.barh(y-.19,d.member_pct,.35,color=BLUE,label="成员平均表现变化");ax.barh(y+.19,d.ensemble_pct,.35,color=TEAL,label="预测平均收益");ax.scatter(d.total_pct,y,marker="D",color=RED,s=36,label="合计");ax.axvline(0,color="#555",lw=.8);ax.set_yticks(y,d["配置"]);ax.invert_yaxis();ax.set_xlabel("相对于 Mean 的 RMSE 收益（%）");ax.legend(ncols=3,fontsize=10);ax.grid(axis="x",alpha=.15)
    finish(f,"成员与集成","预测平均可以弥补一部分成员损失","五个 Informer 任务与两个负收益案例。两项变化均以 Mean RMSE 为分母。",src,"测试集 RMSE；五种目标 Informer、NO LSTM、CO Informer-LightGBM",d)
    for v,name in [("mean","Mean"),("ensemble","MICE 集成")]:
        heat(OUT/"model_rankings.csv","rmse_skill",f"{name} 条件下，九种模型相对 Persistence 的表现","技能分数_"+v,"测试集 RMSE Skill = 1 − 模型 RMSE / Persistence RMSE。正值表示优于持续性基线。",f"split=='test' and imputation_id=='{v}'","+.2f")
    src=BASE/"training_analysis/training_curves.parquet";d=pd.read_parquet(src).query("target_pollutant=='PM2.5' and model_name=='Informer' and imputation_id=='mean'");d=d[d.fold_id.isna()].sort_values("epoch")
    f,(ax,)=fig();ax.plot(d.epoch,d.train_loss,label="训练损失",color=BLUE,lw=2.4);ax.plot(d.epoch,d.val_loss,label="验证损失",color=TEAL,lw=2.4);b=d.loc[d.val_loss.idxmin()];ax.scatter(b.epoch,b.val_loss,color=RED,s=58,label=f"最佳验证轮次 {int(b.epoch)}",zorder=4);ax.legend();ax.grid(alpha=.15);ax.set(xlabel="Epoch",ylabel="归一化 MSE")
    finish(f,"Informer训练","PM2.5 最终 Informer 的训练与验证损失","Mean 输入。标记对应最小验证损失；曲线来自逐轮日志。",src,"PM2.5 / Informer / mean / 最终训练（fold_id 为空）",d)
    src=OUT/"residual_benefit_by_pollutant.csv";d=pd.read_csv(src).query("split=='test'")
    f,(ax,)=fig();bars(ax,d.pivot(index="target_pollutant",columns="imputation_id",values="rmse_reduction_pct").reset_index(),"target_pollutant",[("mean","Mean"),("ensemble","MICE 集成")],TARGET,[BLUE,TEAL],"相对 Informer 的测试 RMSE 降幅（%）")
    finish(f,"残差修正","完整残差修正在十组测试比较中均降低 RMSE","五种污染物、两种插补方案。正值表示混合模型误差更小。",src,"split=test；与同方案独立 Informer 配对",d)
    src=BASE/"residual_analysis/residual_error_by_concentration.csv";d=pd.read_csv(src).query("target_pollutant=='NO' and split=='test' and imputation_id=='ensemble'").set_index("group").loc[["low","ordinary","elevated","high"]].reset_index()
    f,(ax,)=fig();x=np.arange(4);ax.bar(x,d.positive_se,color=TEAL,label="改善时刻");ax.bar(x,d.negative_se,color=RED,label="恶化时刻");ax.scatter(x,d.delta_se_sum,color=BLUE,marker="D",label="组内净收益",zorder=3);ax.axhline(0,color="#555",lw=.8);ax.set_xticks(x,["低浓度","普通","较高","高浓度"]);ax.set_ylabel("平方误差改善总量（µg/m³）²");ax.legend(ncols=3);ax.grid(axis="y",alpha=.16)
    finish(f,"NO误差贡献","NO 的高浓度组集中了最大的误差恶化量","MICE 测试集。86.26% 的时刻绝对误差改善，整体 RMSE 下降 6.38%。",src,"NO / ensemble / test；ΔSE=基础平方误差−修正后平方误差",d)
    src=BASE/"residual_analysis/pm25_ablation_analysis.csv";d=pd.read_csv(src).query("imputation_id=='ensemble' and concentration_group=='all'");f,(ax,)=fig()
    bars(ax,d.pivot(index="model_variant",columns="split",values="rmse").reset_index(),"model_variant",[("validation","验证"),("test","测试")],["A1","A2","A3"],[BLUE,TEAL],"RMSE（µg/m³）")
    finish(f,"PM25消融","PM2.5 消融中，仅用基础预测作修正的 A2 表现最差","A1 为独立 Informer，A2 仅使用基础预测，A3 使用完整历史残差特征。均为 MICE 集成。",src,"PM2.5 / ensemble / all，分别展示验证和测试",d)
    src=BASE/"stacking_analysis/simple_average_diagnostics.csv";d=pd.read_csv(src).query("split=='test' and imputation_id=='ensemble' and target_pollutant in ['NO','CO']");f,axes=fig(2)
    order=["Random Forest","Gradient Boosting","simple_average","Stacking"]
    for t,ax in zip(["NO","CO"],axes):
        z=d[d.target_pollutant==t].set_index("model_name").loc[order];ax.bar(range(4),z.rmse,color=[BLUE,SLATE,TEAL,RED]);ax.set_xticks(range(4),["RF","GBM","简单平均","Stacking"]);ax.set_title(t);ax.set_ylabel("测试 RMSE（"+("µg/m³" if t=="NO" else "原始发布尺度")+"）");ax.grid(axis="y",alpha=.15)
    finish(f,"Stacking诊断","NO 和 CO 的 Stacking 测试误差均高于简单平均","MICE 集成。简单平均仅用于事后诊断；两个面板分别使用各自的浓度尺度。",src,"NO、CO / ensemble / test",d)
    src=BASE/"feature_importance/shap_summary.csv";z=pd.read_csv(src).groupby(["model_name","feature_name"],as_index=False).mean_abs_shap.mean();d=z.sort_values("mean_abs_shap",ascending=False).groupby("model_name").head(5)
    f,axes=fig(2);f.subplots_adjust(left=.17,right=.98,wspace=.8,bottom=.18)
    for m,ax in zip(["LightGBM","Informer-LightGBM"],axes):
        g=d[d.model_name==m].sort_values("mean_abs_shap");ax.barh(g.feature_name,g.mean_abs_shap,color=TEAL if m=="LightGBM" else BLUE);ax.tick_params(axis="y",labelsize=10);ax.set_title("浓度预测" if m=="LightGBM" else "残差修正量");ax.set_xlabel("平均绝对 SHAP（µg/m³）");ax.grid(axis="x",alpha=.15)
    finish(f,"特征贡献","直接 LightGBM 与残差树依赖的首要特征不同","PM2.5 共同测试样本 512 个。分别计算五套冻结成员的平均绝对贡献，再跨成员取均值。",src,"PM2.5 / 5 个 MICE 成员 / 按模型取前五",d)
    src=BASE/"peak_analysis/peak_case_series.parquet";d=pd.read_parquet(src).query("case_id=='NO_peak_1' and imputation_id=='ensemble' and model_name in ['Informer','Informer-LightGBM','LightGBM']").copy()
    f,(ax,)=fig();p=d.pivot(index="timestamp",columns="model_name",values="y_pred");p["实测"]=d.drop_duplicates("timestamp").set_index("timestamp").y_true;p=p.asfreq("h")
    for m,c in [("实测","#1a232a"),("Informer",GOLD),("Informer-LightGBM",TEAL),("LightGBM",BLUE)]:ax.plot(p.index,p[m],label=m,color=c,lw=2.5 if m=="实测" else 1.8)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=12));ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H时"));ax.set_ylabel("NO 浓度（µg/m³）");ax.legend(ncols=4);ax.grid(alpha=.16)
    finish(f,"NO峰值案例","NO 最高测试事件的逐时实测与预测","按真实峰值事后选取的首个最高事件，展示事件前后 24 小时可用序列。MICE 集成，源小时标签。",src,"NO_peak_1 / ensemble / 3 个模型；完整小时网格，缺口断线",d)
    src=BASE/"statistical_tests/bootstrap_results.csv";d=pd.read_csv(src).query("comparison_group=='B' and metric=='relative_rmse_pct'").copy()
    f,(ax,)=fig();y=np.arange(5)
    for v,c,offset in [("mean",BLUE,-.16),("ensemble",TEAL,.16)]:
        g=d[d.candidate_version==v].set_index("target_pollutant").loc[TARGET];ax.hlines(y+offset,g.ci_low,g.ci_high,color=c,lw=2.8);ax.scatter(g.observed,y+offset,label="Mean" if v=="mean" else "MICE 集成",color=c,s=45)
    ax.set_yticks(y,LABEL);ax.axvline(0,color=RED,ls="--");ax.invert_yaxis();ax.grid(axis="x",alpha=.18);ax.set_xlabel("混合模型相对 Informer 的 RMSE 变化率（%）；负值为改善");ax.legend()
    finish(f,"Bootstrap区间","残差修正的十个逐比较区间全部位于零以下","点为原测试集差异，线为逐比较 95% 区间。配对移动块 24 小时，重采样 5,000 次。",src,"B 组 / relative_rmse_pct / 24 小时；固定测试预测",d)
    return pd.DataFrame(rows)


