"""Build only the static assets that serve the twenty dashboard charts."""
from pipeline import ROOT, OUT, DOCS, asset_inventory, source_audit, write_json, read_json
import re
import explore
import forecast
import mechanism


def expand_sources(pattern):
    alternatives = re.search(r"\{([^{}]+)\}", pattern)
    if alternatives is None:
        return [pattern]
    return [path for item in alternatives.group(1).split(",")
            for path in expand_sources(pattern[:alternatives.start()] + item + pattern[alternatives.end():])]


def main():
    source_audit()
    OUT.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    charts = sorted([row for module in (explore, forecast, mechanism)
                     for row in module.prepare(ROOT, OUT)], key=lambda row: row["id"])
    assert [r["id"] for r in charts] == [f"C{i:02}" for i in range(1, 21)]
    write_json(OUT / "overview/findings.json", read_json(OUT / "insights/summary.json")["findings"])
    files = asset_inventory()
    write_json(OUT / "manifest.json", {"charts": charts, "files": files})
    lines = ["# PARIS AIR LAB · 二十张图的数据映射", "",
             "源路径相对 outputs/dashboard_data，前端路径相对 dashboard/public/data。原数据包 manifest.csv 可继续追溯到实验原件。",
             "Mean 为单一均值插补；预测端 MICE 为编号 01–05 的五成员最终预测均值。CO 保存来源尺度，单位待确认。", ""]
    for r in charts:
        lines.extend([f"## {r['id']} · {r['title']}", "", "|项目|实际口径|", "|---|---|"])
        for key, label in [("page", "页面"), ("source", "冻结来源"), ("fields", "字段与映射"),
                           ("filters", "筛选"), ("aggregation", "聚合"), ("unit", "单位"),
                           ("scope", "样本"), ("output", "前端文件"), ("status", "完整性")]:
            lines.append("|" + label + "|" + str(r[key]).replace("|", " / ").replace("\n", "<br>") + "|")
        lines.append("")
    lines += ["## 来源表字段类型与定位键", "",
              "以下逐文件读取冻结字段字典。组合键用于同文件内定位；跨表连接采用上方各图指定的科学维度。", ""]
    schema = read_json(ROOT / "field_schema.json")["files"]
    paths = sorted({path for chart in charts for pattern in chart["source"].split("；")
                    for path in expand_sources(pattern)})
    for path in paths:
        table = schema[path]
        fields = table["fields"]
        lines.extend([f"### {path}", "",
                      "记录定位：" + ("、".join(table["primary_key"]) if table["primary_key"] else table["row_locator"]),
                      "", "字段类型：" + "，".join(f"`{k}` ({v['type']})" for k, v in fields.items()), ""])
    lines += ["## 发现卡的证据", "",
              "首页 overview/findings.json 是 insights/summary.json 的 findings 字段副本。"
              "35/50 与 9/10 来自测试主表的配对 RMSE 和组内最小值，7/10 来自 E5 基础/混合比较，1/10 来自快速上升组 RMSE。",
              ""]
    (DOCS / "data_mapping.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(charts)} charts, {len(files)} payloads, {sum(f['bytes'] for f in files):,} bytes before manifest")


if __name__ == "__main__":
    main()

