"""Combine only independently verified formal outputs. Preserve the target and unit."""
from pathlib import Path
import argparse,csv,hashlib,json
p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path)
out=p.parse_args().out
def rows(p):
    with p.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))
def write(path,items):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
all_metrics=[];best=[];total=0
counts=rows(out/"audit/split_counts.csv")
for t in ("NO","NO2","PM10","CO"):
    d=out/t
    smoke=d/("supplemental_smoke" if t=="CO" else "smoke")
    for typ,n in [(d,98),(smoke,14)]:
        v=json.loads((typ/"logs/verification.json").read_bytes())
        assert v["status"]=="passed" and v["metrics_recomputed"]==n
    m=rows(d/"results/model_metrics.csv");assert len(m)==98
    for r in m:
        expected=next(x for x in counts if x["target"]==t and x["split"]==r["split"])
        assert r["target"]==t and r["mode"]=="formal" and r["n_samples"]==expected["samples"] and r["unit"]==expected["unit"]
    all_metrics+=m;total+=sum(int(r["n_samples"]) for r in m)
    main=[r for r in m if r["imputation_id"] in ("mean","ensemble")]
    val=min((r for r in main if r["split"]=="validation"),key=lambda r:float(r["rmse"]))
    matched=next(r for r in main if r["split"]=="test" and r["experiment_id"]==val["experiment_id"])
    low=min((r for r in main if r["split"]=="test"),key=lambda r:float(r["rmse"]))
    for reason,r in [("validation_selected",matched),("test_minimum_descriptive",low)]:
        best.append(dict(selection=reason,**r))
write(out/"model_metrics.csv",all_metrics)
write(out/"main_comparison.csv",[r for r in all_metrics if r["imputation_id"] in ("mean","ensemble")])
write(out/"summary_by_target.csv",best)
lines=["# 巴黎四项污染物单步预测","",f"四个目标共 168 个直接配置、28 个五套 MICE 集成、392 行正式指标、{total:,} 条正式预测。每个目标的七种模型都使用该目标自身的有效观测。CO 的绝对误差采用未换算的源数值单位。","","按验证集 RMSE 选择配置后，在测试集得到以下结果。","","|目标|模型|插补|测试点数|MAE|RMSE|R²|","|---|---|---|---:|---:|---:|---:|"]
for r in best[::2]:
    lines.append(f"|{r['target']}|{r['model_name']}|{r['imputation_method']}|{r['n_samples']}|{float(r['mae']):.5f}|{float(r['rmse']):.5f}|{float(r['r2']):.5f}|")
lines+=["","NO、NO₂、PM10 的 MAE/RMSE 单位为 µg/m³。CO 原单位未确定。summary_by_target.csv 另列本次测试集事后最低 RMSE 配置。",
        "","各目标的 REPORT.md、results、predictions、checkpoints、visualization_data 和 logs 分别保存结果、权重、轨迹及复核记录。audit/E1_metrics.csv 为复用的正式人工遮蔽结果。命令见 REPRODUCE.md。"]
lines += ["", "CO 原轻量验证第一折没有有效标签。经确认，补验保留原验证时段，沿用正式三折的边界，每折从真实观测固定抽取 240 个训练样本和 80 个折外样本。抽样明细和复核记录位于 CO/supplemental_smoke。正式实验使用各折全部合格样本。"]
(out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
files=[dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob("*")) if p.is_file() and p!=out/"delivery_files.csv" and p.name!="training.lock"]
write(out/"delivery_files.csv",files)
print(f"Verified four targets, {len(all_metrics)} score rows, {total} forecasts; indexed {len(files)} files.")
