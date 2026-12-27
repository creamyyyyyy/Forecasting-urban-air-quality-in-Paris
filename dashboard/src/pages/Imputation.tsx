import { useMemo, useState, useRef } from "react";
import {
  Header,
  Card,
  Load,
  Select,
  Plot,
  useData,
  Targets,
  Models,
  grid,
  cat,
  val,
  fmt,
  pct,
  gain,
  loss,
  gold,
  neutral,
  unit,
  legend,
  hourLabel,
} from "../ui";
const scenarios: Record<string, string> = {
  random_5pct: "随机 5%",
  random_10pct: "随机 10%",
  block_12h: "连续 12 小时",
};
const weather: Record<string, string> = {
  wind_direction: "风向",
  wind_speed: "风速",
  visibility: "能见度",
  temperature: "气温",
  sea_level_pressure: "海平面气压",
  PM2_5: "PM2.5",
};
const name = (v: string) => weather[v] || v;
function Mask({ data }: { data: any }) {
  const tip = useRef<HTMLOutputElement>(null),
    bound = useRef<unknown>(null);
  // Single raster band per variable, with each contiguous missing interval drawn at its exact grid coordinates.
  const option = useMemo(() => {
    const vars = Object.keys(data.missing),
      spans: number[][] = [];
    vars.forEach((v, j) => {
      let i = 0;
      for (const [a, b] of data.missing[v]) {
        if (a > i) spans.push([i, a, j, 1]);
        spans.push([a, b + 1, j, 0]);
        i = b + 1;
      }
      if (i < data.hours) spans.push([i, data.hours, j, 1]);
    });
    return {
      grid: { left: 85, right: 16, top: 12, bottom: 53 },
      xAxis: val("", {
        min: 0,
        max: 8760,
        interval: 730,
        axisLabel: {
          formatter: (n: number) => hourLabel(Math.min(8759, n)).slice(5, 10),
        },
      }),
      yAxis: cat(vars.map(name), { inverse: true, axisLabel: { interval: 0 } }),
      dataZoom: [
        { type: "inside", filterMode: "none" },
        {
          type: "slider",
          height: 15,
          bottom: 2,
          filterMode: "none",
          labelFormatter: (n: number) => hourLabel(Math.floor(n)).slice(5, 16),
        },
      ],
      series: [
        {
          type: "custom",
          id: "mask",
          encode: { x: [0, 1], y: 2 },
          data: spans,
          renderItem: (params: any, api: any) => {
            const a = api.coord([api.value(0), api.value(2)]),
              b = api.coord([api.value(1), api.value(2)]),
              h = api.size([0, 1])[1] * 0.78;
            const x = Math.max(a[0], params.coordSys.x),
              right = Math.min(b[0], params.coordSys.x + params.coordSys.width);
            if (right <= x) return;
            return {
              type: "rect",
              shape: {
                x,
                y: a[1] - h / 2,
                width: Math.max(0.65, right - x),
                height: h,
              },
              style: { fill: api.value(3) ? "#386367" : loss },
            };
          },
        },
      ],
    };
  }, [data]);
  const attach = (chart: any) => {
    if (bound.current === chart) return;
    bound.current = chart;
    const hide = () => {
      if (tip.current) tip.current.hidden = true;
    };
    chart.getZr().on("globalout", hide);
    chart.getZr().on("mousemove", (e: { offsetX: number; offsetY: number }) => {
      const point = [e.offsetX, e.offsetY],
        output = tip.current;
      if (!output || !chart.containPixel({ gridIndex: 0 }, point)) {
        hide();
        return;
      }
      const [fraction, row] = chart.convertFromPixel({ gridIndex: 0 }, point);
      const hour = Math.min(data.hours - 1, Math.max(0, Math.floor(fraction))),
        key = Object.keys(data.missing)[Math.round(row)];
      if (!key) {
        hide();
        return;
      }
      const absent = data.missing[key].some(
        ([a, b]: number[]) => a <= hour && hour <= b,
      );
      output.textContent =
        hourLabel(hour) +
        "\n" +
        name(key) +
        "　" +
        (absent ? "缺失" : "已观测");
      output.hidden = false;
      output.style.left =
        Math.max(
          0,
          Math.min(chart.getWidth() - output.offsetWidth, e.offsetX + 12),
        ) + "px";
      output.style.top =
        Math.max(0, e.offsetY - output.offsetHeight - 8) + "px";
    });
  };
  return (
    <div className="mask-wrap">
      <Plot
        height={286}
        option={{ ...option, tooltip: { show: false } }}
        api={attach}
      />
      <output className="mask-tip" hidden ref={tip} />
    </div>
  );
}
export default function Imputation() {
  const [p, setP] = useState("PM2.5"),
    [sc, setSc] = useState("block_12h"),
    [metric, setMetric] = useState("rmse"),
    [model, setModel] = useState("Informer-LightGBM");
  const main = useData("imputation/" + p.replace(".", "") + ".json"),
    mask = useData("imputation/mask.json"),
    improve = useData("imputation/improvement.json");
  const data = main.data,
    rows = data?.cases[sc] || [],
    benefit = data?.benefits.find((r: any) => r.model_name === model),
    vars: string[] = Array.from(
      new Set((improve.data || []).map((r: any) => r.variable)),
    );
  const series = ["遮蔽前实测", "Mean 恢复", "MICE 集成恢复"].map((n, j) => ({
    id: n,
    name: n,
    type: "scatter",
    symbol: ["circle", "rect", "triangle"][j],
    symbolSize: [9, 6, 7][j],
    itemStyle: { color: ["#e8eef7", gold, gain][j] },
    data: rows.map((r: any) => [Date.parse(r[0] + "Z"), r[j + 1], r[0]]),
  }));
  const heat = (improve.data || []).map((r: any) => ({
    value: [
      Object.keys(scenarios).indexOf(r.scenario),
      vars.indexOf(r.variable),
      r[metric + "_pct"],
    ],
    r,
  }));
  const limit = Math.max(1, ...heat.map((v: any) => Math.abs(v.value[2])));
  return (
    <>
      <Header
        en="Data & Imputation"
        title="数据与插补"
        desc="从天然缺口到有真值的人工遮蔽，检查恢复质量如何随变量、场景及预测模型变化。"
      />
      <div className="controls">
        <Select label="污染物" options={Targets} value={p} onChange={setP} />
        <Select
          label="遮蔽场景"
          value={sc}
          options={Object.entries(scenarios).map(([value, label]) => ({
            value,
            label,
          }))}
          onChange={setSc}
        />
      </div>
      <div className="grid">
        <Card
          span={8}
          id="C03"
          title="全年逐小时观测与缺失"
          sub="OBSERVATION MASK"
          source="observed_mask.csv"
          note="青色为已观测，珊瑚色为缺失。缩放可定位到具体小时；保留全年十个变量的原始状态。"
        >
          {mask.data ? <Mask data={mask.data} /> : <Load error={mask.error} />}
        </Card>
        <Card
          span={4}
          id="C04"
          title={p + " 的滞后相关"}
          sub="AUTOCORRELATION"
          source="stage9 · acf_by_lag"
          note="按训练期两端均有观测的小时配对。标记 1、24、168 小时，相关性仅描述时间结构。"
        >
          {data ? (
            <Plot
              height={286}
              option={{
                grid: { left: 37, top: 30, bottom: 40, right: 18 },
                tooltip: {
                  formatter: (a: any) =>
                    p +
                    " · Lag " +
                    a.data[0] +
                    " h<br>ACF　" +
                    fmt(a.data[1], 4) +
                    "<br>有效配对　" +
                    a.data[2],
                },
                xAxis: val("h", { min: 0, max: 168 }),
                yAxis: val("ACF", { max: 1 }),
                series: [
                  {
                    type: "bar",
                    id: "acf",
                    barWidth: "72%",
                    data: data.acf,
                    itemStyle: { color: gain },
                    markLine: {
                      silent: true,
                      symbol: "none",
                      label: {
                        position: "insideEndTop",
                        color: "#c2d7de",
                        formatter: (a: any) => a.value + " h",
                      },
                      lineStyle: { color: gold },
                      data: [{ xAxis: 1 }, { xAxis: 24 }, { xAxis: 168 }],
                    },
                  },
                ],
              }}
            />
          ) : (
            <Load error={main.error} />
          )}
        </Card>
        <Card
          span={7}
          id="C05"
          title="人工遮蔽位置的浓度恢复"
          sub={p + " · " + scenarios[sc]}
          source="E1 · imputation_details"
          note="每个点对应一次已知真值的人工遮蔽。横轴保留实际时间间隔，稀疏位置采用离散点。"
        >
          {data ? (
            <Plot
              height={328}
              option={{
                useUTC: true,
                grid: { ...grid, top: 52 },
                legend,
                tooltip: {
                  formatter: (a: any) =>
                    a.value[2] +
                    "<br>" +
                    p +
                    " · " +
                    scenarios[sc] +
                    "<br>" +
                    a.seriesName +
                    "　" +
                    fmt(a.value[1], 4) +
                    " " +
                    unit(p),
                },
                xAxis: { type: "time", splitNumber: 6, axisLabel: { formatter: "{MM}-{dd}", hideOverlap: true } },
                yAxis: val(unit(p)),
                series,
              }}
            />
          ) : (
            <Load error={main.error} />
          )}
        </Card>
        <Card
          span={5}
          id="C06"
          title="人工缺失恢复改善率"
          sub="E1 · RECOVERY GAIN"
          source="E1 · imputation_metrics"
          note="1 − MICE / Mean，正值表示恢复误差降低。各变量在自身原始尺度上评价。"
          tools={
            <Select
              label="指标"
              value={metric}
              options={["rmse", "mae"].map((v) => ({
                value: v,
                label: v.toUpperCase(),
              }))}
              onChange={setMetric}
            />
          }
        >
          {improve.data ? (
            <Plot
              height={328}
              option={{
                grid: { left: 73, right: 16, top: 8, bottom: 34 },
                xAxis: cat(Object.values(scenarios)),
                yAxis: cat(vars.map(name), {
                  inverse: true,
                  axisLabel: { interval: 0 },
                }),
                visualMap: {
                  show: false,
                  dimension: 2,
                  min: -limit,
                  max: limit,
                  inRange: { color: [loss, "#26364a", gain] },
                },
                tooltip: {
                  formatter: (a: any) => {
                    const r = a.data.r;
                    return (
                      name(r.variable) +
                      " · " +
                      scenarios[r.scenario] +
                      "<br>Mean　" +
                      fmt(r["mean_" + metric], 5) +
                      "<br>MICE　" +
                      fmt(r["ensemble_" + metric], 5) +
                      "<br>" +
                      r.unit +
                      " · n = " +
                      r.n +
                      "<br>改善率　" +
                      pct(r[metric + "_pct"])
                    );
                  },
                },
                series: [
                  {
                    id: "recovery",
                    type: "heatmap",
                    data: heat,
                    label: {
                      show: true,
                      color: "#eef4f7",
                      formatter: (a: any) => pct(a.value[2]),
                    },
                    itemStyle: { borderColor: "#132132", borderWidth: 2 },
                  },
                ],
              }}
            />
          ) : (
            <Load error={improve.error} />
          )}
        </Card>
        <Card
          id="C07"
          title="五成员变化与集成平均的收益"
          sub="MICE · TEST RMSE"
          source="ensemble_benefit_decomposition"
          note="浮动柱连接 M0、M1、M2。成员收益等于 M0−M1，集成收益等于 M1−M2；这是同配置的描述性拆分。"
          tools={
            <Select
              label="预测模型"
              value={model}
              options={Models}
              onChange={setModel}
            />
          }
        >
          {benefit ? (
            <>
              <div className="current-state">
                {p} · Mean {fmt(benefit.M0, 4)}　成员均值 {fmt(benefit.M1, 4)}
                　集成 {fmt(benefit.M2, 4)}　总收益 {fmt(benefit.G_total, 4)}{" "}
                {unit(p)}
              </div>
              <Plot
                height={238}
                option={{
                  grid,
                  tooltip: {
                    formatter: (a: any) =>
                      a.name +
                      "<br>" +
                      p +
                      " · " +
                      model +
                      "<br>" +
                      fmt(
                        [
                          benefit.M0,
                          benefit.G_member,
                          benefit.G_ensemble,
                          benefit.M2,
                        ][a.dataIndex],
                        5,
                      ) +
                      " " +
                      unit(p),
                  },
                  xAxis: cat([
                    "Mean · M0",
                    "成员变化",
                    "集成平均",
                    "MICE · M2",
                  ]),
                  yAxis: val("RMSE · " + unit(p)),
                  series: [
                    {
                      type: "bar",
                      id: "floor",
                      stack: "w",
                      silent: true,
                      itemStyle: { color: "transparent" },
                      data: [
                        0,
                        Math.min(benefit.M0, benefit.M1),
                        Math.min(benefit.M1, benefit.M2),
                        0,
                      ],
                    },
                    {
                      type: "bar",
                      id: "change",
                      stack: "w",
                      barMaxWidth: 68,
                      data: [
                        benefit.M0,
                        Math.abs(benefit.G_member),
                        Math.abs(benefit.G_ensemble),
                        benefit.M2,
                      ].map((value, i) => ({
                        value,
                        itemStyle: {
                          color:
                            i === 1
                              ? benefit.G_member >= 0
                                ? gain
                                : loss
                              : i === 2
                                ? benefit.G_ensemble >= 0
                                  ? gain
                                  : loss
                                : neutral,
                        },
                      })),
                      label: {
                        show: true,
                        position: "top",
                        color: "#dce7f1",
                        formatter: (a: any) =>
                          fmt(
                            [
                              benefit.M0,
                              benefit.G_member,
                              benefit.G_ensemble,
                              benefit.M2,
                            ][a.dataIndex],
                            3,
                          ),
                      },
                    },
                  ],
                }}
              />
            </>
          ) : (
            <Load error={main.error} />
          )}
        </Card>
      </div>
    </>
  );
}
