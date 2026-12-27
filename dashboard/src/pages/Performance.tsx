import { useEffect, useRef, useState, type CSSProperties } from "react";
import {
  Card,
  Plot,
  Load,
  Header,
  Select,
  useData,
  Models,
  Targets,
  short,
  color,
  unit,
  fmt,
  pct,
  scheme,
  versions,
  grid,
  cat,
  val,
  line,
  legend,
  tooltip,
  scatterOption,
  gold,
} from "../ui";
import SkillHeat from "./SkillHeat";
const defaults = [
  "Persistence",
  "LightGBM",
  "Informer-LightGBM",
  "LSTM-LightGBM",
];
const metricNames: Record<string, string> = {
  mae: "MAE",
  rmse: "RMSE",
  r2: "R²",
  skill: "Skill",
};
function WindowPlot({
  data,
  selected,
  choose,
  start,
  end,
}: {
  data: any;
  selected: string[];
  choose: (v: string[]) => void;
  start?: string;
  end?: string;
}) {
  const instance = useRef<any>(null),
    t: string[] = data.timestamps;
  const initial = [
    start ? t.indexOf(start.slice(0, 16)) : -1,
    end ? t.indexOf(end.slice(0, 16)) : -1,
  ];
  const [left, right] = initial.every((v) => v >= 0)
    ? initial
    : data.defaultWindow;
  const seriesKey = [data.pollutant, data.imputation, data.split, left, right].join("/");
  const previousKey = useRef("");
  const zoom = previousKey.current === seriesKey && instance.current && !instance.current.isDisposed()
    ? instance.current.getOption().dataZoom[0] : null;
  const lens = (full = false) =>
    instance.current?.dispatchAction({
      type: "dataZoom",
      startValue: full ? 0 : left,
      endValue: full ? t.length - 1 : right,
    });
  const scope =
    data.pollutant +
    " · " +
    scheme(data.imputation) +
    " · " +
    data.split +
    " · " +
    unit(data.pollutant);
  const option = {
    grid: { left: 57, right: 25, top: 45, bottom: 65 },
    legend: { ...legend, data: selected.map(short) },
    tooltip: {
      ...tooltip,
      trigger: "axis",
      formatter: (items: any[]) =>
        [
          scope,
          items[0].axisValue,
          ...items.map(
            (p) =>
              p.marker +
              p.seriesName +
              "　" +
              (typeof p.value === "number" ? fmt(p.value, 5) : "缺测"),
          ),
        ].join("<br>"),
    },
    axisPointer: { snap: true },
    dataZoom: [
      {
        type: "inside",
        startValue: zoom?.startValue ?? left,
        endValue: zoom?.endValue ?? right,
        filterMode: "filter",
        zoomOnMouseWheel: true,
      },
      {
        type: "slider",
        bottom: 5,
        height: 22,
        startValue: zoom?.startValue ?? left,
        endValue: zoom?.endValue ?? right,
        labelFormatter: (_: number, s: string) => s.slice(5, 16),
      },
    ],
    xAxis: cat(t, {
      boundaryGap: false,
      axisLabel: {
        formatter: (v: string) => v.slice(5, 16),
        hideOverlap: true,
      },
    }),
    yAxis: val(unit(data.pollutant)),
    series: [
      line("真实观测", data.observed, {
        lineStyle: { width: 2.4, color: "#e8eef7" },
        z: 8,
        markPoint: {
          symbol: "circle",
          symbolSize: 9,
          label: { show: false },
          itemStyle: { color: gold },
          data: [{ type: "max", name: "当前窗口观测峰值" }],
        },
      }),
      ...selected.map((m) =>
        line(short(m), data.predictions[m], {
          itemStyle: { color: color(m) },
          lineStyle: {
            color: color(m),
            width: 1.6,
            type: m === "Persistence" ? "dashed" : "solid",
          },
        }),
      ),
    ],
  };
  return (
    <Card
      span={8}
      id="C08"
      title="逐时实测与多模型预测"
      sub="HOURLY FORECAST"
      source="E5 整合逐时预测"
      note="滚轮或滑块缩放，金点标记窗口观测峰值。真实观测始终保留；排行榜采用完整划分。"
    >
      <div className="chips">
        <span className="truth-key">● 实测</span>
        {Models.map((m) => (
          <button
            key={m}
            aria-label={"曲线 " + m}
            aria-pressed={selected.includes(m)}
            style={{ "--model": color(m) } as CSSProperties}
            onClick={() =>
              choose(
                selected.includes(m)
                  ? selected.filter((x) => x !== m)
                  : [...selected, m],
              )
            }
          >
            <i className="chip-dot" />
            {short(m)}
          </button>
        ))}
      </div>
      <Plot
        option={option}
        height={310}
        api={(c) => {
          instance.current = c;
          previousKey.current = seriesKey;
        }}
      />
      <div className="actions">
        <button onClick={() => lens()}>重置时间窗口</button>
        <button onClick={() => lens(true)}>完整时段</button>
      </div>
    </Card>
  );
}
export default function Performance({
  params,
}: {
  params: Record<string, string>;
}) {
  const [p, setP] = useState(params.pollutant || Targets[0]),
    [v, setV] = useState(params.imputation || "ensemble"),
    [split, setSplit] = useState(params.split || "test"),
    [selected, choose] = useState(
      params.model
        ? Array.from(new Set([...defaults, params.model]))
        : defaults,
    ),
    [single, setSingle] = useState(params.model || "LightGBM"),
    [metric, setMetric] = useState("rmse");
  const [window, setWindow] = useState<{ start?: string; end?: string }>({
    start: params.start,
    end: params.end,
  });
  useEffect(() => {
    if (params.pollutant) setP(params.pollutant);
    if (params.imputation) setV(params.imputation);
    if (params.model) {
      setSingle(params.model);
      choose((s) => Array.from(new Set([...s, params.model])));
    }
    setWindow({ start: params.start, end: params.end });
  }, [params]);
  const metrics = useData("performance/metrics.json"),
    hour = useData(
      "performance/predictions/" +
        p.replace(".", "") +
        "_" +
        v +
        "_" +
        split +
        ".json",
    );
  const rows = (metrics.data?.rows || []).filter(
    (r: any) => r.pollutant === p && r.imputation === v && r.split === split,
  );
  const descending = ["r2", "skill"].includes(metric),
    sorted = [...rows].sort((a, b) =>
      descending ? b[metric] - a[metric] : a[metric] - b[metric],
    );
  const selectedScope = scheme(v) + " · " + split + " · " + p;
  function selectHeat(t: string, m: string) {
    setP(t);
    setSingle(m);
    choose((s) => Array.from(new Set([...s, m])));
    setWindow({ start: undefined, end: undefined });
    document.querySelector("#C08")?.scrollIntoView({ block: "center" });
  }
  const factor = metric === "skill" ? 100 : 1,
    rankUnit = metric === "skill" ? "%" : metric === "r2" ? "R²" : unit(p);
  const nativeSort = metric === "mae" || metric === "rmse",
    rankRows = nativeSort
      ? Models.map((m) => rows.find((r: any) => r.model === m)).filter(Boolean)
      : sorted;
  const rankOption = {
    grid: { left: 97, right: 58, top: 20, bottom: 30 },
    xAxis: val("", { splitNumber: 3 }),
    yAxis: cat(
      rankRows.map((r) => short(r.model)),
      {
        id: "rank-axis-" + metric,
        inverse: !nativeSort,
        animationDurationUpdate: 350,
        axisLabel: { fontSize: 12, interval: 0 },
      },
    ),
    tooltip: {
      formatter: (a: any) =>
        a.data.model +
        " · " +
        selectedScope +
        "<br>" +
        metricNames[metric] +
        "　" +
        fmt(a.value, 4) +
        " " +
        rankUnit +
        "<br>n = " +
        a.data.n,
    },
    series: [
      {
        id: "rank-" + metric,
        type: "bar",
        realtimeSort: nativeSort,
        barMaxWidth: 14,
        data: rankRows.map((r) => ({
          id: r.model,
          name: short(r.model),
          model: r.model,
          n: r.n,
          value: r[metric] * factor,
          itemStyle: { color: color(r.model), borderRadius: 2 },
        })),
        label: {
          show: true,
          position: "right",
          color: "#c5d6df",
          fontSize: 12,
          formatter: (a: any) => fmt(a.value, metric === "skill" ? 2 : 3),
        },
      },
    ],
  };
  // Magnitude sorting applies only to nonnegative error metrics.
  // Signed scores use their actual values and stable model IDs.

  return (
    <>
      <Header
        en="Forecast Performance"
        title="模型预测性能"
        desc="在同一组有效观测上比较十种模型，沿时间轴查看一次预测如何偏离实测。"
      />
      <div className="controls">
        <Select
          label="污染物"
          value={p}
          options={Targets}
          onChange={(t) => {
            setP(t);
            setWindow({ start: undefined, end: undefined });
          }}
        />
        <Select label="插补方案" value={v} options={versions} onChange={setV} />
        <Select
          label="数据划分"
          value={split}
          options={[
            { value: "test", label: "Test · 测试集" },
            { value: "validation", label: "Validation · 验证集" },
          ]}
          onChange={(s) => {
            setSplit(s);
            setWindow({ start: undefined, end: undefined });
          }}
        />
        <span className="subnote">
          {rows[0] ? "有效观测 " + rows[0].n.toLocaleString() + " 小时" : ""}
        </span>
      </div>
      <div className="grid">
        {hour.data ? (
          <WindowPlot
            data={hour.data}
            selected={selected}
            choose={choose}
            {...window}
          />
        ) : (
          <section style={{ gridColumn: "span 8" }}>
            <Load error={hour.error} />
          </section>
        )}
        <Card
          span={4}
          id="C09"
          title="十模型排行榜"
          sub="FULL SPLIT RANKING"
          source="all_pollutants_summary_v2 · Skill"
          note={
            "完整" +
            (split === "test" ? "测试" : "验证") +
            "集 · " +
            (descending ? "从高到低" : "从低到高") +
            "。点击模型查看实测与预测散点。"
          }
          tools={
            <Select
              label="指标"
              value={metric}
              options={Object.entries(metricNames).map(([value, label]) => ({
                value,
                label,
              }))}
              onChange={setMetric}
            />
          }
        >
          {metrics.data ? (
            <Plot
              option={rankOption}
              height={364}
              click={(a) => {
                setSingle(a.data.model);
                document
                  .querySelector("#C11")
                  ?.scrollIntoView({ block: "center" });
              }}
            />
          ) : (
            <Load error={metrics.error} />
          )}
        </Card>
        {metrics.data && (
          <SkillHeat
            id="C10"
            payload={metrics.data}
            imputation={v}
            split={split}
            onCell={selectHeat}
          />
        )}
        <Card
          span={6}
          id="C11"
          title="实测与预测的逐点对照"
          sub="OBSERVED VS. PREDICTED"
          source="正式逐时观测与预测"
          note="两轴使用相同范围，虚线为 y=x。线下方的点代表低估。"
          tools={
            <Select
              label="模型"
              value={single}
              options={Models}
              onChange={setSingle}
            />
          }
        >
          {hour.data ? (
            <Plot
              option={scatterOption(
                hour.data.observed,
                hour.data.predictions[single],
                hour.data.timestamps,
                "实测 · " + unit(p),
                "预测 · " + unit(p),
                color(single),
                selectedScope + " · " + single,
              )}
              height={305}
            />
          ) : (
            <Load error={hour.error} />
          )}
        </Card>
        <Card
          span={6}
          id="C12"
          title="十模型预测误差分布"
          sub="ERROR DISTRIBUTION"
          source="逐时误差 · Tukey 箱线统计"
          note="误差为实测减预测，正值表示低估。须线为 1.5 倍四分位距内最远观测。"
        >
          {hour.data ? (
            <Plot
              height={305}
              option={{
                grid: { ...grid, bottom: 75 },
                tooltip: {
                  formatter: (a: any) =>
                    [
                      a.name,
                      selectedScope,
                      "下须 / Q1 / 中位数 / Q3 / 上须",
                      hour.data.boxes[Models[a.dataIndex]]
                        .map((x: number) => fmt(x, 4))
                        .join(" / "),
                      unit(p),
                    ].join("<br>"),
                },
                xAxis: cat(Models.map(short), {
                  axisLabel: { rotate: 32, interval: 0 },
                }),
                yAxis: val("误差 · " + unit(p)),
                series: [
                  {
                    type: "boxplot",
                    id: "boxes",
                    data: Models.map((m) => ({
                      value: hour.data.boxes[m],
                      itemStyle: { color: color(m), borderColor: color(m) },
                    })),
                  },
                ],
              }}
            />
          ) : (
            <Load error={hour.error} />
          )}
        </Card>
      </div>
    </>
  );
}
