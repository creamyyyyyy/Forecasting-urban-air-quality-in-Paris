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
  scheme,
  grid,
  cat,
  val,
  fmt,
  pct,
  unit,
  color,
  gain,
  loss,
  legend,
  line,
  tooltip,
  zero,
  scatterOption,
} from "../ui";
const bases = ["Informer", "LSTM"],
  names: Record<string, string> = {
    A1: "A1 · Informer",
    A2: "A2 · 仅基础预测",
    A3: "A3 · 完整特征",
  };
function Architecture({
  p,
  v,
  b,
  d,
  applied,
  apply,
}: {
  p: string;
  v: string;
  b: string;
  d: any;
  applied: boolean;
  apply: (s: boolean) => void;
}) {
  return (
    <section className="architecture">
      <div className="chart-id">MODEL ARCHITECTURE</div>
      <h2>从基础预测到残差修正</h2>
      <div className="steps">
        <span>
          <b className="stage-tag">训练</b>历史 24 h → {b} 折外预测
        </span>
        <span>观测减折外预测 → 残差训练标签</span>
        <span>基础预测与历史特征 → LightGBM</span>
      </div>
      <div className="steps">
        <span>
          <b className="stage-tag">推理</b>历史 24 h → 基础预测与预测修正量
        </span>
        <span className="formula">ŷ = max(0, base + Δ)</span>
      </div>
      <details>
        <summary>打开逐小时残差修正演示</summary>
        {d && (
          <>
            <p className="subnote">
              既有测试窗口 · 10 月 20 日。{p} / {b} / {scheme(v)}。
              {v === "ensemble" ? "各成员完成非负截断后取均值。" : ""}
            </p>
            <div className="actions">
              <button
                className={!applied ? "active-btn" : ""}
                onClick={() => apply(false)}
              >
                查看基础预测
              </button>
              <button
                className={applied ? "active-btn" : ""}
                onClick={() => apply(true)}
              >
                应用残差修正
              </button>
              <button onClick={() => apply(false)}>重置</button>
            </div>
            <p className="current-state">
              {applied ? "已应用 · 正式混合预测" : "基础模型预测"}
              。曲线过渡仅作视觉演示。悬浮可核对原始基础值、修正量及正式终值。
            </p>
            <Plot
              height={215}
              option={{
                grid,
                tooltip: {
                  trigger: "axis",
                  formatter: (a: any[]) => {
                    const i = a[0].dataIndex;
                    return [
                      d.timestamps[i],
                      ...["base_raw", "correction", "final"].map(
                        (k, j) =>
                          ["未截断基础", "预测残差", "最终预测"][j] +
                          "　" +
                          (d[k][i] == null ? "缺测" : fmt(d[k][i], 5)),
                      ),
                    ].join("<br>");
                  },
                },
                xAxis: cat(d.timestamps.map((s: string) => s.slice(11, 16))),
                yAxis: val(unit(p)),
                series: [
                  line("真实观测", d.observed),
                  line("模型预测", applied ? d.final : d.base, {
                    id: "demo",
                    itemStyle: { color: color(applied ? b + "-LightGBM" : b) },
                  }),
                ],
              }}
            />
          </>
        )}
      </details>
    </section>
  );
}
export default function Residual() {
  const [p, setP] = useState("PM2.5"),
    [v, setV] = useState("ensemble"),
    [b, setB] = useState("Informer"),
    [metric, setMetric] = useState("rmse"),
    [applied, apply] = useState(false);
  const summary = useData("residual/summary.json"),
    detail = useData("residual/" + p.replace(".", "") + "_" + v + ".json");
  const s = summary.data,
    r = detail.data?.models[b],
    rows = s?.benefits.filter((x: any) => x.imputation_id === v) || [],
    trows = rows.filter((x: any) => x.target_pollutant === p);
  const contributions = (s?.contributions || []).filter(
      (x: any) => x.imputation_id === v,
    ),
    cs = ["low", "ordinary", "elevated", "high"].map(group =>
      contributions.find((x: any) => x.dimension === "concentration_group" && x.group === group)
    ).filter(Boolean),
    sum = contributions.find((x: any) => x.dimension === "overall");
  const zeroBar = { ...zero, data: [{ yAxis: 0 }] };
  function change(t: string, m: string) {
    setP(t);
    setB(m);
    apply(false);
  }
  return (
    <>
      <Header
        en="Residual Learning"
        title="异构残差学习"
        desc="比较 Informer 与 LSTM 留下的误差，观察同一套树模型修正在哪些目标上改善了预测。"
      />
      <div className="controls">
        <Select
          label="污染物"
          value={p}
          options={Targets}
          onChange={(t) => change(t, b)}
        />
        <Select
          label="插补方案"
          value={v}
          options={versions}
          onChange={(t) => {
            setV(t);
            apply(false);
          }}
        />
        <Select
          label="基础模型"
          options={bases}
          value={b}
          onChange={(m) => change(p, m)}
        />
        <button onClick={() => change("PM2.5", "Informer")}>
          PM2.5 正向案例
        </button>
        <button onClick={() => change("NO2", "LSTM")}>NO2 负向案例</button>
      </div>
      <div className="grid">
        <Card
          id="C14"
          span={8}
          title="残差修正在哪些目标上有效？"
          sub="HYBRID MODEL GAIN"
          source="E5 · e5_residual_benefit"
          note="改善率 = 1 − 混合模型 RMSE / 基础模型 RMSE。点击条形切换下方的目标和基础模型。"
        >
          {s ? (
            <>
              <p className="subnote">
                每组上条为 Informer，下条为 LSTM。青绿为改善，珊瑚为恶化。
              </p>
              <Plot
                height={280}
                click={(a) => change(Targets[a.dataIndex], a.seriesName)}
                option={{
                  grid: { ...grid, left: 56, top: 16 },
                  tooltip: {
                    formatter: (a: any) => {
                      const x = a.data.r;
                      return (
                        x.target_pollutant +
                        " · " +
                        x.base_model +
                        " / " +
                        scheme(v) +
                        "<br>基础 RMSE　" +
                        fmt(x.base_rmse, 5) +
                        "<br>混合 RMSE　" +
                        fmt(x.hybrid_rmse, 5) +
                        " " +
                        unit(x.target_pollutant) +
                        "<br>改善率　" +
                        pct(x.improvement_pct)
                      );
                    },
                  },
                  xAxis: val("改善率 %", {
                    nameLocation: "middle",
                    nameGap: 25,
                  }),
                  yAxis: cat(Targets, { inverse: true }),
                  series: bases.map((m, i) => ({
                    id: m,
                    name: m,
                    type: "bar",
                    barMaxWidth: 12,
                    itemStyle: { color: color(m) },
                    markLine: i ? undefined : zero,
                    data: Targets.map((t) => {
                      const x = rows.find(
                        (a: any) =>
                          a.base_model === m && a.target_pollutant === t,
                      );
                      return {
                        value: x.improvement_pct,
                        r: x,
                        itemStyle: {
                          color: x.improvement_pct >= 0 ? gain : loss,
                          opacity: i ? 1 : 0.65,
                          borderColor: i ? "#d4cadf" : "#81a8d3",
                          borderWidth: i ? 1 : 0,
                        },
                      };
                    }),
                  })),
                }}
              />
            </>
          ) : (
            <Load error={summary.error} />
          )}
        </Card>
        <Card
          id="C13"
          span={4}
          title="PM2.5 残差特征消融"
          sub="E3 · MICE TEST"
          source="E3 · e3_ablation"
          note="A2 仅用基础预测，A3 使用完整残差特征。该消融针对 Informer。"
          tools={
            <Select
              label="指标"
              value={metric}
              options={["mae", "rmse", "r2"].map((value) => ({
                value,
                label: value === "r2" ? "R²" : value.toUpperCase(),
              }))}
              onChange={setMetric}
            />
          }
        >
          {s ? (
            <Plot
              height={280}
              option={{
                grid: { ...grid, left: 44 },
                tooltip: {
                  formatter: (a: any) =>
                    names[a.name] +
                    "<br>" +
                    metric.toUpperCase() +
                    "　" +
                    fmt(a.value, 4) +
                    "<br>n = " +
                    s.ablation[a.dataIndex].n,
                },
                xAxis: cat(s.ablation.map((a: any) => a.model_variant)),
                yAxis: val(metric === "r2" ? "R²" : "µg/m³"),
                series: [
                  {
                    id: "ablation",
                    type: "bar",
                    barMaxWidth: 42,
                    label: {
                      show: true,
                      position: "top",
                      color: "#c8d6df",
                      formatter: (a: any) => fmt(a.value, 3),
                    },
                    data: s.ablation.map((a: any, i: number) => ({
                      value: a[metric],
                      itemStyle: { color: [color("Informer"), loss, gain][i] },
                    })),
                  },
                ],
              }}
            />
          ) : (
            <Load error={summary.error} />
          )}
        </Card>
      </div>
      <Architecture
        p={p}
        v={v}
        b={b}
        d={r?.demo}
        applied={applied}
        apply={apply}
      />
      <div className="grid">
        <Card
          id="C15"
          span={6}
          title="真实残差与预测修正量"
          sub={p + " · " + b + " · " + scheme(v)}
          source="正式测试 · residual_true / residual_pred"
          note="横轴为原始观测减未截断基础预测。对角线为准确修正；MICE 使用已核验的集成残差口径。"
        >
          {r ? (
            <>
              <p className="subnote">
                残差 R² <b className="inline-key">{fmt(r.r2, 4)}</b>　Pearson r{" "}
                {fmt(r.pearson, 4)}　n = {r.actual.length}
              </p>
              <Plot
                height={269}
                option={scatterOption(
                  r.actual,
                  r.predicted,
                  detail.data.timestamps,
                  "真实残差 · " + unit(p),
                  "预测残差 · " + unit(p),
                  color(b + "-LightGBM"),
                  p + " · " + b + " · 测试",
                )}
              />
            </>
          ) : (
            <Load error={detail.error} />
          )}
        </Card>
        <Card
          id="C16"
          span={6}
          title="NO2 修正失败的误差贡献"
          sub="LSTM-LIGHTGBM · TEST"
          source="E5 · residual_error_contribution"
          note="训练期 P50、P80、P95 划分四层。ΔSE 为基础平方误差减混合平方误差，分组和可还原总变化。"
        >
          {s ? (
            <>
              <p className="subnote">
                分层界值{" "}
                {["P50", "P80", "P95"]
                  .map((k) => fmt(s.thresholds.NO2[k], 2))
                  .join(" / ")}{" "}
                µg/m³　·　总 ΔSE{" "}
                <b className="inline-key">{fmt(sum.delta_se_sum, 2)}</b>
              </p>
              <Plot
                height={269}
                option={{
                  grid,
                  tooltip: {
                    formatter: (a: any) =>
                      a.name +
                      " · NO2 / " +
                      scheme(v) +
                      "<br>ΔSE　" +
                      fmt(a.value, 3) +
                      " (µg/m³)²<br>n = " +
                      a.data.n,
                  },
                  xAxis: cat(
                    cs.map(
                      (x: any) =>
                        ({
                          low: "低于 P50",
                          ordinary: "P50–P80",
                          elevated: "P80–P95",
                          high: "≥ P95",
                        })[String(x.group)],
                    ),
                  ),
                  yAxis: val("ΔSE · (µg/m³)²"),
                  series: [
                    {
                      type: "bar",
                      id: "contrib",
                      barMaxWidth: 44,
                      markLine: zeroBar,
                      data: cs.map((x: any) => ({
                        value: x.delta_se_sum,
                        n: x.n,
                        itemStyle: { color: x.delta_se_sum >= 0 ? gain : loss },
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
        <Card
          id="C17"
          title="基础模型与混合模型的最终误差"
          sub={p + " · TEST RMSE"}
          source="E5 · 基础模型与混合模型配对"
          note="每条线连接同一框架的基础模型与混合模型。点越靠左，当前污染物的测试 RMSE 越低。"
        >
          {s ? (
            <Plot
              height={182}
              option={{
                grid: { ...grid, left: 80, top: 36 },
                legend: { ...legend, data: ["基础模型", "混合模型"] },
                tooltip: {
                  formatter: (a: any) =>
                    a.data.model +
                    " · " +
                    p +
                    "<br>RMSE　" +
                    fmt(a.value[0], 5) +
                    " " +
                    unit(p),
                },
                xAxis: val("RMSE · " + unit(p), {
                  nameLocation: "middle",
                  nameGap: 25,
                  scale: true,
                }),
                yAxis: cat(bases),
                series: [
                  ...trows.map((x: any) => ({
                    id: x.base_model,
                    type: "line",
                    silent: true,
                    showSymbol: false,
                    lineStyle: { color: "#748398", width: 3 },
                    data: [
                      [x.base_rmse, x.base_model],
                      [x.hybrid_rmse, x.base_model],
                    ],
                  })),
                  ...["base", "hybrid"].map((k, i) => ({
                    id: k,
                    name: i ? "混合模型" : "基础模型",
                    type: "scatter",
                    symbol: i ? "diamond" : "circle",
                    symbolSize: 15,
                    data: trows.map((x: any) => ({
                      value: [x[k + "_rmse"], x.base_model],
                      model: x[k + "_model"],
                      itemStyle: { color: color(x[k + "_model"]) },
                    })),
                  })),
                ],
              }}
            />
          ) : (
            <Load error={summary.error} />
          )}
        </Card>
      </div>
    </>
  );
}
