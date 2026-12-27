import { useState } from "react";
import {
  Header,
  Card,
  Load,
  Select,
  Plot,
  Targets,
  useData,
  versions,
  grid,
  cat,
  val,
  fmt,
  pct,
  unit,
  color,
  gain,
  loss,
  gold,
  line,
  legend,
  tooltip,
  short,
  zero,
  go,
} from "../ui";
const labels: Record<string, string> = {
  peak_1: "峰值事件一",
  peak_2: "峰值事件二",
  peak_3: "峰值事件三",
  first_remaining_event: "首个其余事件",
  max_improvement_mean: "Mean 最大改善",
  max_deterioration_mean: "Mean 最大恶化",
  max_improvement_ensemble: "MICE 最大改善",
  max_deterioration_ensemble: "MICE 最大恶化",
};
export default function Insights() {
  const [target, setTarget] = useState("PM2.5"),
    [caseTarget, setCaseTarget] = useState("PM2.5"),
    [v, setV] = useState("ensemble"),
    [selection, setSelection] = useState("peak_1"),
    [compare, setCompare] = useState("Informer-LightGBM|Informer");
  const summary = useData("insights/summary.json"),
    s = summary.data,
    events =
      s?.events.filter((r: any) => r.target_pollutant === caseTarget) || [],
    event = events.find((r: any) => r.selection === selection) ?? events[0];
  const detail = useData(
      event ? "insights/" + event.case_id + "_" + v + ".json" : "",
    ),
    d = detail.data;
  const rapid =
    s?.rapid.filter(
      (r: any) => r.target_pollutant === target && r.imputation_id === v,
    ) || [];
  const forest = s?.forest.filter((r: any) => r.candidate_version === v) || [],
    comparisons: string[] = Array.from(
      new Set(forest.map((r: any) => r.candidate + "|" + r.reference)),
    ),
    points = Targets.map((t) =>
      forest.find(
        (r: any) =>
          r.target_pollutant === t &&
          r.candidate + "|" + r.reference === compare,
      ),
    ).filter(Boolean);
  const tip = (r: any) =>
    r.target_pollutant +
    " · " +
    r.candidate +
    " vs " +
    r.reference +
    "<br>相对 RMSE 差　" +
    pct(r.observed) +
    "<br>95% 区间　[" +
    pct(r.ci_low) +
    ", " +
    pct(r.ci_high) +
    "]<br>有效小时　" +
    r.valid_hours;
  function locate() {
    if (event)
      go("performance", {
        pollutant: caseTarget,
        model: "LightGBM",
        imputation: v,
        split: "test",
        start: event.start,
        end: event.end,
      });
  }
  return (
    <>
      <Header
        en="Research Insights"
        title="深度发现与结论"
        desc="在固定峰值窗口与快速变化时段审视误差，并用配对重采样检查结论的方向和不确定性。"
      />
      <div className="controls">
        <Select label="插补方案" value={v} options={versions} onChange={setV} />
        <Select
          label="峰值污染物"
          value={caseTarget}
          options={["PM2.5", "NO"]}
          onChange={(t) => {
            setCaseTarget(t);
            setSelection("peak_1");
          }}
        />
        {event && (
          <Select
            label="固定事件"
            value={event.selection}
            options={events.map((r: any) => ({
              value: r.selection,
              label: labels[r.selection] + " · " + r.focus_start.slice(5, 10),
            }))}
            onChange={setSelection}
          />
        )}
      </div>
      <div className="grid">
        <Card
          id="C18"
          title="典型污染峰值事件"
          sub={caseTarget + " · FIXED EVENT WINDOW"}
          source="阶段 9 + E5 · peak_case_series"
          note="虚线为训练期 P95 研究阈值。曲线展示逐小时向前一步的预测，保留冻结案例窗口及缺测位置。"
          tools={
            <button className="jump" onClick={locate}>
              在预测页定位事件
            </button>
          }
        >
          {d ? (
            <>
              <div className="subnote">
                {event.start} 至 {event.end}　·　观测阈值 {fmt(d.threshold, 4)}{" "}
                {unit(caseTarget)}
              </div>
              <Plot
                height={300}
                click={locate}
                option={{
                  grid: { ...grid, top: 38, right: 50 },
                  legend,
                  tooltip: { ...tooltip },
                  xAxis: cat(d.timestamps, {
                    boundaryGap: false,
                    axisLabel: { formatter: (t: string) => t.slice(5, 16) },
                  }),
                  yAxis: val(unit(caseTarget)),
                  series: [
                    line("真实观测", d.observed, {
                      lineStyle: { width: 2.6 },
                      markLine: {
                        symbol: "none",
                        silent: true,
                        lineStyle: { color: gold, type: "dashed" },
                        label: { formatter: "P95", position: "insideEndTop" },
                        data: [{ yAxis: d.threshold }],
                      },
                    }),
                    ...Object.entries(d.predictions).map(([m, a]) =>
                      line(short(m), a as number[], {
                        itemStyle: { color: color(m) },
                        lineStyle: { color: color(m), width: 1.7 },
                      }),
                    ),
                  ],
                }}
              />
            </>
          ) : (
            <Load error={summary.error || detail.error} />
          )}
        </Card>
        <Card
          id="C19"
          span={6}
          title="快速上升与下降的修正收益"
          sub="CHANGE REGIMES"
          source="冻结快变阈值 · rapid_change_metrics"
          note="每组左柱为 Informer，右柱为 LSTM。按训练期绝对变化 P90 划分场景；青绿为改善，珊瑚为恶化。"
          tools={
            <Select
              label="污染物"
              value={target}
              options={Targets}
              onChange={setTarget}
            />
          }
        >
          {s ? (
            <Plot
              height={278}
              option={{
                grid: { ...grid, left: 61 },
                tooltip: {
                  formatter: (a: any) => {
                    const r = a.data.r;
                    return (
                      target +
                      " · " +
                      a.name +
                      " · " +
                      r.base_model +
                      "<br>n = " +
                      r.n +
                      "　阈值 " +
                      fmt(r.threshold, 4) +
                      " " +
                      unit(target) +
                      "<br>基础 RMSE　" +
                      fmt(r.base_rmse, 4) +
                      "<br>混合 RMSE　" +
                      fmt(r.hybrid_rmse, 4) +
                      "<br>改善率　" +
                      pct(r.improvement_pct)
                    );
                  },
                },
                xAxis: cat(["快速上升", "快速下降"]),
                yAxis: val("改善率 %"),
                series: ["Informer", "LSTM"].map((m, i) => ({
                  name: m,
                  id: m,
                  type: "bar",
                  barMaxWidth: 38,
                  itemStyle: { color: color(m) },
                  markLine: i ? undefined : { ...zero, data: [{ yAxis: 0 }] },
                  data: ["rapid_up", "rapid_down"].map((c) => {
                    const r = rapid.find(
                      (x: any) => x.base_model === m && x.change_group === c,
                    );
                    return {
                      value: r.improvement_pct,
                      r,
                      itemStyle: {
                        color: r.improvement_pct >= 0 ? gain : loss,
                        opacity: i ? 1 : 0.65,
                      },
                      label: {
                        show: true,
                        position: r.improvement_pct < 0 ? "bottom" : "top",
                        color: "#ced8df",
                        formatter: pct(r.improvement_pct),
                      },
                    };
                  }),
                })),
              }}
            />
          ) : (
            <Load error={summary.error} />
          )}
        </Card>
        <Card
          id="C20"
          span={6}
          title="配对 Bootstrap 统计证据"
          sub="95% POINTWISE INTERVAL"
          source="阶段 9 / E5 · relative_rmse_pct"
          note="候选减参照；负值有利于候选。区间含零无法证明等效。固定预测、24 小时块、5,000 次重采样，逐项区间未校正多重比较。"
        >
          {s ? (
            <>
              <Select
                label="候选 / 参照"
                value={compare}
                options={comparisons.map((c) => ({
                  value: c,
                  label: c.split("|").map(short).join(" / "),
                }))}
                onChange={setCompare}
              />
              <Plot
                height={244}
                option={{
                  grid: { ...grid, left: 54, top: 16, bottom: 48 },
                  tooltip: { formatter: (a: any) => tip(a.data.r) },
                  xAxis: val("相对 RMSE 差异 %", {
                    nameLocation: "middle",
                    nameGap: 29,
                  }),
                  yAxis: cat(Targets, { inverse: true }),
                  series: [
                    ...points.map((r: any) => ({
                      id: r.target_pollutant,
                      type: "line",
                      symbol: "rect",
                      symbolSize: [2, 12],
                      lineStyle: {
                        width: 2,
                        color:
                          r.ci_high < 0
                            ? gain
                            : r.ci_low > 0
                              ? loss
                              : "#92a4b8",
                      },
                      itemStyle: {
                        color:
                          r.ci_high < 0
                            ? gain
                            : r.ci_low > 0
                              ? loss
                              : "#92a4b8",
                      },
                      data: [r.ci_low, r.ci_high].map((x) => ({
                        value: [x, r.target_pollutant],
                        r,
                      })),
                    })),
                    {
                      id: "effect",
                      type: "scatter",
                      symbolSize: 12,
                      markLine: zero,
                      data: points.map((r: any) => ({
                        value: [r.observed, r.target_pollutant],
                        r,
                        itemStyle: {
                          color:
                            r.ci_high < 0
                              ? gain
                              : r.ci_low > 0
                                ? loss
                                : "#c0cbd7",
                        },
                      })),
                    },
                  ],
                }}
              />
            </>
          ) : (
            <Load error={summary.error} />
          )}
        </Card>
      </div>
      {s && (
        <div className="facts">
          {s.findings.map((r: any) => (
            <article className="fact" key={r.title}>
              <strong>{r.value}</strong>
              <h3>{r.title}</h3>
              <p>{r.detail}</p>
            </article>
          ))}
        </div>
      )}
      <section className="notes">
        <h2>研究局限</h2>
        <p>
          巴黎单城市、2023 单年度、固定一小时预测步长和模型种子。E5
          属于事后基础模型替换实验。Bootstrap
          区间仅反映给定预测与测试时段的抽样不确定性，未进行多重比较校正。
        </p>
      </section>
    </>
  );
}
