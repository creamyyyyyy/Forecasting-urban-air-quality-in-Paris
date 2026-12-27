import { useEffect, useRef, useState, type ReactNode } from "react";
import * as ec from "echarts/core";
import {
  LineChart,
  BarChart,
  ScatterChart,
  HeatmapChart,
  BoxplotChart,
  CustomChart,
} from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
  MarkLineComponent,
  MarkPointComponent,
  VisualMapComponent,
  GraphicComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";

ec.use([
  LineChart,
  BarChart,
  ScatterChart,
  HeatmapChart,
  BoxplotChart,
  CustomChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
  MarkLineComponent,
  MarkPointComponent,
  VisualMapComponent,
  GraphicComponent,
  CanvasRenderer,
]);
export const Targets = ["PM2.5", "PM10", "NO", "NO2", "CO"];
export const Models = [
  "Persistence",
  "Seasonal Persistence",
  "Random Forest",
  "Gradient Boosting",
  "LightGBM",
  "Stacking",
  "LSTM",
  "LSTM-LightGBM",
  "Informer",
  "Informer-LightGBM",
];
export const gain = "#43D1C5",
  loss = "#E78479",
  neutral = "#93A4BA",
  gold = "#D9B479";
const colors = [
  "#93A4BA",
  "#64748B",
  gain,
  gold,
  "#65B88D",
  "#D98EB5",
  "#AA91E8",
  "#C7A5FF",
  "#7399E8",
  "#4FB3ED",
];
export const color = (m: string) => colors[Models.indexOf(m)] || "#E8EEF7";
export const short = (m: string) =>
  ({
    "Random Forest": "RF",
    "Gradient Boosting": "GBM",
    "Seasonal Persistence": "Seasonal P.",
    "Informer-LightGBM": "Informer-LGB",
    "LSTM-LightGBM": "LSTM-LGB",
  })[m] || m;
export const unit = (p: string) => (p === "CO" ? "源单位（待确认）" : "µg/m³");
export const fmt = (n: number, d = 3) =>
  Number.isFinite(n)
    ? n.toLocaleString("en-US", {
        maximumFractionDigits: d,
        minimumFractionDigits: 0,
      })
    : "—";
export const pct = (v: number) => fmt(v, 2) + "%";
export const versions = [
  { value: "mean", label: "Mean" },
  { value: "ensemble", label: "MICE 集成" },
];
export const scheme = (v: string) => (v === "mean" ? "Mean" : "MICE 集成");
export function go(page: string, params: Record<string, string> = {}) {
  const q = new URLSearchParams(params).toString();
  location.hash = page + (q ? "?" + q : "");
}
const cache = new Map<string, unknown>(),
  pending = new Map<string, Promise<unknown>>();
function get(path: string) {
  if (cache.has(path)) return Promise.resolve(cache.get(path));
  if (!pending.has(path)) {
    pending.set(
      path,
      fetch(import.meta.env.BASE_URL + "data/" + path)
        .then((r) => {
          if (!r.ok) throw Error("读取失败 " + r.status + " · " + path);
          return r.json();
        })
        .then((d) => {
          cache.set(path, d);
          return d;
        })
        .finally(() => pending.delete(path)),
    );
  }
  return pending.get(path)!;
}
export function useData<T = any>(path: string) {
  const [state, set] = useState<{ path: string; error: string }>({
    path: "",
    error: "",
  });
  useEffect(() => {
    let live = true;
    if (path && !cache.has(path))
      get(path).then(
        () => {
          if (live) set({ path, error: "" });
        },
        (e) => {
          if (live) set({ path, error: String(e) });
        },
      );
    return () => {
      live = false;
    };
  }, [path]);
  return {
    data: (cache.get(path) as T) ?? null,
    error: state.path === path ? state.error : "",
  };
}
export function Header({
  en,
  title,
  desc,
}: {
  en: string;
  title: string;
  desc: string;
}) {
  return (
    <div className="page-head">
      <div className="kicker">
        <i />
        {en}
      </div>
      <h1>{title}</h1>
      <p>{desc}</p>
    </div>
  );
}
export function Load({ error = "" }: { error?: string }) {
  return (
    <div role="status" className={"load " + (error ? "err" : "")}>
      {error || "正在读取本地数据…"}
    </div>
  );
}
export function Select({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: (string | { label: string; value: string })[];
  onChange: (s: string) => void;
}) {
  return (
    <label className="select">
      <span>{label}</span>
      <select
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {options.map((o) =>
          typeof o === "string" ? (
            <option key={o}>{o}</option>
          ) : (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ),
        )}
      </select>
    </label>
  );
}
export function Card({
  id,
  title,
  sub,
  source,
  note,
  children,
  tools,
  span = 12,
}: {
  id: string;
  title: string;
  sub: string;
  source: string;
  note: string;
  children: ReactNode;
  tools?: ReactNode;
  span?: number;
}) {
  return (
    <section
      className="card"
      id={id}
      data-chart={id}
      style={{ gridColumn: "span " + span }}
    >
      <div className="card-head">
        <div>
          <div className="chart-id">
            {id}
            <i />
            {sub}
          </div>
          <h2>{title}</h2>
        </div>
        {tools}
      </div>
      {children}
      <div className="card-foot">
        <span>{note}</span>
        <small>{source}</small>
      </div>
    </section>
  );
}
export const reduced = () =>
  matchMedia("(prefers-reduced-motion: reduce)").matches;
export const grid = {
  left: 60,
  right: 25,
  top: 38,
  bottom: 44,
  containLabel: false,
};
export function cat(data: any[], more: any = {}) {
  return {
    type: "category",
    data,
    axisTick: { show: false },
    axisLabel: { hideOverlap: true },
    ...more,
  };
}
export function val(name = "", more: any = {}) {
  return { type: "value", name, nameGap: 12, splitNumber: 4, ...more };
}
export const line = (name: string, data: any[], extra: any = {}) => ({
  name,
  id: name,
  type: "line",
  data,
  showSymbol: false,
  smooth: false,
  connectNulls: false,
  lineStyle: { width: 1.7 },
  itemStyle: { color: color(name) },
  ...extra,
});
export const zero = {
  silent: true,
  symbol: "none",
  label: { show: false },
  lineStyle: { color: "#9aaec1", type: "dashed", width: 1 },
  data: [{ xAxis: 0 }],
};
export const tooltip = {
  trigger: "axis",
  axisPointer: { type: "cross" },
  valueFormatter: (v: number) => fmt(v, 4),
};
export const legend = {
  type: "scroll",
  top: 0,
  left: "center",
  itemWidth: 15,
  itemHeight: 8,
};
ec.registerTheme("atlas", {
  color: colors,
  backgroundColor: "transparent",
  textStyle: {
    fontFamily: "Segoe UI, Microsoft YaHei, sans-serif",
    color: "#E8EEF7",
    fontSize: 13,
  },
  legend: {
    textStyle: { color: "#bbcadd", fontSize: 12 },
    pageTextStyle: { color: "#c2d0dc" },
  },
  categoryAxis: axisTheme(),
  valueAxis: axisTheme(),
  timeAxis: axisTheme(),
  tooltip: {
    backgroundColor: "#101c2d",
    borderColor: "#3d536c",
    textStyle: { color: "#edf3fa", fontSize: 13 },
  },
  dataZoom: {
    textStyle: { color: "#a7bdd0" },
    borderColor: "#354860",
    fillerColor: "rgba(67,209,197,.19)",
    handleStyle: { color: gain },
    dataBackground: {
      lineStyle: { color: "#7799af" },
      areaStyle: { color: "#415669" },
    },
  },
});
function axisTheme() {
  return {
    axisLabel: { color: "#aebed0", fontSize: 12 },
    nameTextStyle: { color: "#aebed0", fontSize: 12 },
    axisLine: { lineStyle: { color: "#475a70" } },
    splitLine: { lineStyle: { color: "#28384b", type: "dashed" } },
    axisTick: { show: false },
  };
}
export function Plot({
  option,
  height = 290,
  click,
  api,
}: {
  option: any;
  height?: number;
  click?: (p: any) => void;
  api?: (e: ec.ECharts) => void;
}) {
  const el = useRef<HTMLDivElement>(null),
    instance = useRef<ec.ECharts | null>(null),
    handlers = useRef({ click, api }),
    pendingOpt = useRef(option);
  handlers.current = { click, api };
  pendingOpt.current = option;
  useEffect(() => {
    const node = el.current!;
    let visible = false;
    function init() {
      if (visible) return;
      visible = true;
      const chart = ec.init(node, "atlas", { renderer: "canvas" });
      instance.current = chart;
      chart.on("click", (p) => handlers.current.click?.(p));
      apply(chart, pendingOpt.current);
      handlers.current.api?.(chart);
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          init();
          observer.disconnect();
        }
      },
      { rootMargin: "100px" },
    );
    observer.observe(node);
    const resize = new ResizeObserver(() => instance.current?.resize());
    resize.observe(node);
    return () => {
      observer.disconnect();
      resize.disconnect();
      instance.current?.dispose();
      instance.current = null;
    };
  }, []);
  useEffect(() => {
    if (instance.current) {
      apply(instance.current, option);
      handlers.current.api?.(instance.current);
    }
  }, [option]);
  return (
    <div
      ref={el}
      className="plot"
      style={{ height }}
      role="img"
      aria-label={option.ariaLabel || "交互式研究图表"}
    />
  );
}
function apply(chart: ec.ECharts, option: any) {
  const { ariaLabel, ...rest } = option;
  chart.setOption(
    {
      animation: !reduced(),
      animationDuration: 550,
      animationDurationUpdate: 320,
      animationEasingUpdate: "cubicOut",
      ...rest,
      tooltip: { confine: true, transitionDuration: 0, ...rest.tooltip },
    },
    {
      replaceMerge: ["series", "xAxis", "yAxis", "graphic", "visualMap"],
      lazyUpdate: false,
    },
  );
}
export function hourLabel(index: number) {
  return new Date(Date.UTC(2023, 0, 1, index))
    .toISOString()
    .slice(0, 16)
    .replace("T", " ");
}
export function scatterOption(
  xs: (number | null)[],
  ys: (number | null)[],
  ts: string[],
  xlabel: string,
  ylabel: string,
  tint: string,
  context: string,
) {
  const pts = xs.flatMap((x, i) =>
    x !== null && ys[i] !== null ? [[x, ys[i], ts[i]]] : [],
  );
  const values = pts.flatMap((p) => [p[0], p[1]] as number[]),
    lo = Math.min(0, ...values),
    hi = Math.max(...values);
  // Both axes use the same, rounded outer ticks without shortening the sample range.
  const rough = (hi - lo || 1) / 5;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const interval = magnitude * ([1, 2, 2.5, 5, 10].find(n => magnitude * n >= rough) ?? 10);
  const scale = {
    min: Math.floor(lo / interval) * interval,
    max: Math.ceil(hi / interval) * interval,
    interval,
    axisLabel: {formatter: (n: number) => fmt(n, 5)},
  };
  return {
    grid: { ...grid, left: 80, right: 32, bottom: 56 },
    tooltip: {
      formatter: (p: any) =>
        context +
        "<br>" +
        p.value[2] +
        "<br>" +
        xlabel +
        "　" +
        fmt(p.value[0], 5) +
        "<br>" +
        ylabel +
        "　" +
        fmt(p.value[1], 5),
    },
    xAxis: val(xlabel, {
      ...scale,
      nameLocation: "middle",
      nameGap: 30,
    }),
    yAxis: val(ylabel, scale),
    series: [
      {
        type: "scatter",
        id: "pairs",
        data: pts,
        symbolSize: 5,
        itemStyle: { color: tint, opacity: 0.55 },
        markLine: {
          silent: true,
          symbol: "none",
          label: { formatter: "y = x", position: "insideEndBottom", color: "#abb9c9", textBorderWidth: 0 },
          lineStyle: { color: "#abb9c9", type: "dashed" },
          data: [[{ coord: [scale.min, scale.min] }, { coord: [scale.max, scale.max] }]],
        },
      },
    ],
  };
}
