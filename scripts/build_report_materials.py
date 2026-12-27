"""Collect signed presentation data, render figures, and publish a portable archive."""
from pathlib import Path
import hashlib
import html
import os
import shutil
import zipfile
from collections import Counter
from urllib.parse import quote

from e4_final_io import ROOT,PM,CORE,OUT,PARTNER,pd,pq,obj,dump,digest,require
from report_material_figures import BASE,render

PACK=Path("outputs/最终汇报素材")
OLD=BASE.parent
LIB=Path("03_原始材料")
INDEX=Path("04_查找索引")
def put_table(p,df):
    p.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(df).to_csv(p,index=False,encoding="utf-8-sig")
def scope(p):
    if p.is_relative_to(BASE):return "五污染物深度分析"
    if p.is_relative_to(OLD):return "PM2.5 专项分析"
    if p.is_relative_to(OUT):return "五污染物正式结果与验收"
    if p.is_relative_to(CORE):return "新增四目标核心模型"
    if p.is_relative_to(PM):return "PM2.5 双端验收及 E1/E2/E3"
    if p.is_relative_to(PARTNER):return "伙伴端 · "+p.parts[1]
    if p.parts[0]=="docs":return "阶段报告"
    if p.parts[0]=="references":return "背景文献"
    return "实验资料 · "+(p.parts[1] if len(p.parts)>1 else p.stem)
def unsuitable(p):
    if any("smoke" in s.lower() for s in p.parts):return True
    for base in [Path("outputs/visualization_data"),*PARTNER.glob("*/outputs/baseline_preflight/visualization_data")]:
        if p.is_relative_to(base):
            return p.relative_to(base).parts[0] in ["training","runs","oof","evaluation","interpretability","residual"]
    if "baseline_preflight" in p.parts and "visualization_data" not in p.parts:
        return p.suffix!=".md" and p.name not in ["source_files_sha256.csv","hash_checks.csv"]
    return False
def chart_records(catalogs,assets):
    rows=[];skipped=[]
    for p in catalogs:
        df=pd.read_csv(p).fillna("")
        for r in df.to_dict("records"):
            def get(*keys):return next((str(r[k]) for k in keys if r.get(k)!=" " and r.get(k)), "")
            raw=get("source_file","source_path","data_file")
            v=Path(raw.removeprefix("shared:"))
            candidates=[v,p.parent/v] if v.parts and (v.parts[0] in ["outputs","partner_delivery","data","docs"] or raw.startswith("shared:")) else [p.parent/v,v]
            resolved=next((c.resolve().relative_to(ROOT) for c in candidates if c.is_file()),None)
            rec=dict(源图表目录=p.as_posix(),源图号=get("chart_id"),图表=get("chart_name","title","suggested_title"),适用范围=scope(p),目标=get("target_pollutant","target"),模块=get("analysis_module","ppt_use"),类型=get("chart_type"),横轴=get("x_field","x"),纵轴=get("y_field","y"),分组=get("group_field"),筛选=get("filter_dimensions","filters","filter"),默认筛选=get("default_filter","recommended_default"),单位=get("unit"),汇总规则=get("aggregation_rule","aggregation"),含义=get("interpretation"),限制=get("limitation","limitations"),区间下界=get("lower_field"),区间上界=get("upper_field"),原状态=get("availability_status","status"))
            if resolved is None or unsuitable(resolved) or rec["原状态"] in ("pending","missing","unavailable","not_applicable"):
                skipped.append(dict(**rec,原引用=raw,原因="历史轻量验证" if resolved and unsuitable(resolved) else "历史待生成或无可读数据"))
                continue
            assets.add(resolved)
            rows.append(dict(**rec,项目路径=resolved.as_posix(),包内路径=(LIB/resolved).as_posix()))
    return pd.DataFrame(rows),pd.DataFrame(skipped)
def collect():
    current=obj(BASE/"delivery.json")["files"]
    signed={**obj(BASE/"frozen_inputs.json"),**current}
    assets=set()
    # Full analysis tables, formal data and per-run records in the acceptance index.
    data_formats={".csv",".parquet",".npz",".xlsx",".docx",".pdf",".md"}
    metadata={"settings.json","freeze.json","run_config.json","frozen.json","rule.json","grouping_rules.json","model_specs.json","environment_summary.json","field_dictionary.json","field_schema.json","summary.json"}
    for p in map(Path,pd.read_csv(OUT/"manifest.csv").relative_path):
        if not unsuitable(p) and (p.suffix.lower() in data_formats or p.name in metadata):
            assets.add(p)
    for base in [OLD,BASE,OUT,CORE/"results",PM,Path("outputs/data_audit")]:
        for p in base.rglob("*"):
            if base==OLD and p.is_relative_to(BASE):continue
            if any(s in p.relative_to(base).parts for s in ["bootstrap_cache","receipts","validated"]):continue
            if p.is_file() and not unsuitable(p) and p.suffix in [".csv",".parquet",".json",".md"] and p.name!="frozen_inputs.json":
                assets.add(p)
    for d in [Path("docs"),Path("data"),Path("references"),PARTNER,Path("outputs/visualization_data")]:
        assets.update(p for p in d.rglob("*.md") if not unsuitable(p))
    assets.update(Path("references").glob("*.pdf"))
    for k in ["data/raw","data/processed"]:
        assets.update(p for p in Path(k).glob("*") if p.is_file())
    for base in [PARTNER/"audit",PARTNER/"total"]:
        assets.update(p for p in base.glob("*") if p.is_file())
    for p in Path(".").glob("*.md"):assets.add(p)
    catalogs=sorted(p for d in [Path("outputs"),PARTNER] for p in d.rglob("chart_catalog.csv") if not p.is_relative_to(PACK) and not unsuitable(p))
    assets.update(catalogs)
    charts,skipped=chart_records(catalogs,assets)
    files=[]
    for p in sorted(assets):
        actual=digest(p)
        h=signed.get(p.as_posix())
        if h:require(h==actual,"源摘要与冻结回执不符 "+str(p))
        dest=PACK/LIB/p
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists() or digest(dest)!=actual:
            shutil.copyfile(p,dest)
        require(digest.__wrapped__(dest)==actual,"副本摘要差异 "+str(p))
        if p.suffix==".parquet": n=pq.ParquetFile(p).metadata.num_rows
        else:n=None
        files.append(dict(包内路径=(LIB/p).as_posix(),项目路径=p.as_posix(),主题=scope(p),文件名=p.name,格式=p.suffix[1:],字节=p.stat().st_size,Parquet行数=n,SHA256=actual,与既有冻结摘要核对=bool(h)))
    inventory=pd.DataFrame(files)
    reports=inventory[inventory["格式"].isin(["md","pdf"])].copy()
    reports["用途"]="方法、数据或复现说明"
    reports.loc[reports["文件名"].isin(["REPORT.md","stage8_5_core_validation.md","stage8_core_validation.md","stage8_final_validation.md"]),"用途"]="分端或历史阶段，结合对应目标与范围引用"
    reports.loc[reports["项目路径"].str.contains("preflight|stage5_informer|stage6_hybrid",regex=True),"用途"]="前期实现与流程检查；轻量结果不参与正式排名"
    reports.loc[reports["文件名"]=="stage9_analysis.md","用途"]="早期 PM2.5 专项报告"
    reports.loc[reports["文件名"]=="stage8_5_final_validation.md","用途"]="五目标统一样本、正式排名、指标复算及验收限制"
    reports.loc[reports["文件名"]=="stage9_analysis_report.md","用途"]="主报告；五目标机制、统计稳定性及研究限制"
    reports.loc[reports["文件名"]=="key_results.md","用途"]="对应阶段结论速读"
    reports.loc[reports["格式"]=="pdf","用途"]="背景参考文献，不作为本项目结果"
    return inventory,reports,charts,skipped

def mdlink(p,label):return f"[{label}]({quote(Path(p).as_posix(),safe='/._-')})"
def guide(plots,inventory,reports,charts,skipped):
    start=LIB/BASE
    lines=["# 巴黎五污染物预测 · 最终汇报素材","",
        "先读"+mdlink(start/"summary/key_results.md","五污染物核心结果")+"，需要核对结论和局限时读"+mdlink(LIB/"docs/stage9_analysis_report.md","第九阶段完整研究报告")+"。查看五个目标的样本数、正式指标和冻结验收条件可读"+mdlink(LIB/"docs/stage8_5_final_validation.md","第 8.5 阶段验收报告")+"。","",
        f"本包提供 {len(plots)} 张已导出的主图，每张均附 2304 × 1296 PNG、矢量 SVG 和可重绘的 UTF-8 CSV。主图为本次整理时从冻结结果绘制的汇报图。图表目录中的其他条目保存的是绘图定义及输入数据。","",
        "## 按汇报问题取材","","| 汇报问题 | 主图 | 数据口径 |","|---|---|---|",
        "| 数据有多少、哪些时段缺测？ | 01–04 | 有效评价样本、原观测时间序列与 E1 人工遮蔽分别统计 |",
        "| MICE 和九模型如何比较？ | 05–08 | 测试集；Skill 在同目标、同插补方案内以 Persistence 为基线 |",
        "| 混合模型怎样学习、在哪些时刻有效？ | 09–12 | 真实训练曲线、同一基础预测的修正、PM2.5 原有消融 |",
        "| 哪些结果值得解释，结论有多稳定？ | 13–16 | 组合诊断、冻结模型 SHAP、极端事件、配对块 Bootstrap |","",
        "## 主图、重绘数据与来源","","| 编号 | 图表 | 放入 PPT | 重绘 | 核对 |","|---:|---|---|---|---|"]
    for r in plots.to_dict("records"):
        lines.append(f"| {r['编号']:02} | {r['标题']} | {mdlink(r['png'],'PNG')} · {mdlink(r['svg'],'SVG')} | {mdlink(r['csv'],'CSV')} | {mdlink(LIB/r['来源'],'来源')} |")
    lines+=["","## 全部材料","","- "+mdlink("主图索引.csv","主图索引")+" 提供图注、筛选条件和原始数据路径。",
        "- "+mdlink(INDEX/"图表数据总目录.csv","图表数据总目录")+f" 汇集 {charts['源图表目录'].nunique()} 份原目录中 {len(charts)} 条可用来源记录。同一图可被多个历史阶段引用，记录数不代表独立成图数量。",
        "- "+mdlink(INDEX/"数据与文件清单.csv","数据与文件清单")+f" 登记 {len(inventory)} 个原始材料副本，包括正式逐时预测、全部九阶段分析表、双端指标、图表来源与字段说明。可按主题、文件名和项目路径筛选。",
        "- "+mdlink(INDEX/"报告与文献.csv","报告与文献")+" 区分五目标总报告、旧版 PM2.5、分端记录、方法说明和背景文献。",
        "- "+mdlink(start/"analysis_findings.csv","43 条研究发现及证据")+" · "+mdlink(start/"summary/limitations.csv","研究限制")+" · "+mdlink(start/"field_schema.json","第九阶段字段说明")+"。",
        "- "+mdlink(INDEX/"历史未采用条目.csv","历史未采用条目")+f" 记录 {len(skipped)} 条轻量验证、旧占位或未生成图项及原因。","",
        "## 取数与引用","","1. 九模型主比较选用 "+mdlink(LIB/OUT/"all_pollutants_summary.csv","正式主比较表")+"。单版本、MICE 五成员和完整 941,850 条预测在同目录；A2 仅属 PM2.5 消融。",
        "2. 引用显著性或区间先核对 "+mdlink(start/"statistical_tests/bootstrap_results.csv","配对 Bootstrap 结果")+" 的 metric、候选、参照与块长。ΔRMSE 为候选减参照；主图 16 展示相对变化率，负值为改善。",
        "3. CO 沿用发布数值，物理单位待确认。跨目标可比较排名、Skill、相对变化率；原始浓度误差按污染物分面。",
        "4. 结果来自巴黎单年度、一次时间划分和固定模型种子。P95 取自训练观测；最高峰案例为事后选取。MICE 成员差异与比较区间的含义分别见主报告。","",
        "包内 03_原始材料 保留项目相对目录。历史文件中提到的项目根路径可从该目录解析；数据清单同时记录 SHA-256。训练权重、运行缓存及程序环境由工程保管。"]
    (PACK/"开始阅读.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    e=html.escape
    def link(p,label):return f'<a href="{quote(Path(p).as_posix())}">{e(label)}</a>'
    cards=[]
    for r in plots.to_dict("records"):
        cards.append(f'<article><a href="{quote(r["png"])}"><img loading="lazy" alt="{e(r["标题"])}" src="{quote(r["png"])}"></a><h2>{e(r["标题"])}</h2><p>{e(r["图注"])}</p><footer>{link(r["png"],"高清 PNG")}　{link(r["svg"],"矢量 SVG")}　{link(r["csv"],"绘图数据")}　{link(LIB/r["来源"],"原始表")}</footer></article>')
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>巴黎五污染物 · 汇报图册</title><style>body{margin:4vw;background:#f4f5f2;color:#203842;font:16px/1.5 "Microsoft YaHei",sans-serif}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:20px}article{background:white;padding:15px 18px 20px}img{width:100%;height:auto}h2{font-size:18px;margin:8px 0}p{color:#425661}a{color:#075e58}nav{margin:0 0 22px}h1{font-size:28px}</style><h1>巴黎五污染物预测 · 汇报图册</h1><nav>'
    page+='　'.join([link("开始阅读.md","材料导航"),link(LIB/"docs/stage9_analysis_report.md","完整报告"),link(INDEX/"图表数据总目录.csv","全部绘图来源"),link(INDEX/"报告与文献.csv","报告与文献")])+'</nav><main>'+''.join(cards)+'</main></html>'
    (PACK/"主图预览.html").write_text(page,encoding="utf8")

def main():
    PACK.mkdir(parents=True,exist_ok=True)
    inventory,reports,charts,skipped=collect()
    for name,data in [("图表数据总目录",charts),("历史未采用条目",skipped),("数据与文件清单",inventory),("报告与文献",reports)]:
        put_table(PACK/INDEX/(name+".csv"),data)
    plots=render(PACK)
    put_table(PACK/"主图索引.csv",plots)
    guide(plots,inventory,reports,charts,skipped)
    from PIL import Image
    paths=set(inventory["项目路径"])
    require(set(plots["来源"])<=paths and set(charts["项目路径"])<=paths,"unpacked chart sources")
    for row in plots.to_dict("records"):
        im=Image.open(PACK/row["png"]);require(im.size==(2304,1296),im.size);im.verify()
        require((PACK/row["svg"]).stat().st_size>1000 and len(pd.read_csv(PACK/row["csv"]))>0,row["标题"])
    # Archive only the current published inventory, even when rebuilding a package.
    entries=[Path(p) for p in inventory["包内路径"]]+[Path(v) for k in ["png","svg","csv"] for v in plots[k]]
    entries+=list((PACK/INDEX).glob("*.csv"))
    entries=[p.relative_to(PACK) if p.is_relative_to(PACK) else p for p in entries]
    entries += [Path(p) for p in ["开始阅读.md","主图预览.html","主图索引.csv"]]
    zip_path=PACK.with_suffix(".zip");tmp=zip_path.with_suffix(".zip.partial")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
        for p in sorted(set(entries)):
            z.write(PACK/p,(Path(PACK.name)/p).as_posix())
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None and len(z.namelist())==len(set(entries)),"archive verification")
    os.replace(tmp,zip_path)
    print("source files / reports / catalog entries / unique data / excluded / figures / zip bytes:",len(inventory),len(reports),len(charts),charts["项目路径"].nunique(),len(skipped),len(plots),zip_path.stat().st_size,flush=True)
if __name__=="__main__":main()

