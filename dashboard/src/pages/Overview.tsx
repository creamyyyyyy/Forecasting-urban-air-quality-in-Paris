import { useEffect, useState, useMemo } from "react";
import {
  useData,
  Load,
  Card,
  Plot,
  Targets,
  cat,
  val,
  line,
  go,
  reduced,
  hourLabel,
  fmt,
} from "../ui";
import SkillHeat from "./SkillHeat";
const accent = ["#43D1C5", "#7399E8", "#D9B479", "#AA91E8", "#76bab0"];
function Count({ value }: { value: number }) {
  const [n, set] = useState(reduced() ? value : 0);
  useEffect(() => {
    if (reduced()) {
      set(value);
      return;
    }
    const start = performance.now();
    let f = 0;
    const tick = (t: number) => {
      const p = Math.min(1, (t - start) / 850);
      set(Math.round(value * (1 - (1 - p) ** 3)));
      if (p < 1) f = requestAnimationFrame(tick);
    };
    f = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(f);
  }, [value]);
  return <>{n.toLocaleString("en-US")}</>;
}
function Annual({ data }: { data: any }) {
  const option = useMemo(() => {
    const ts = Array.from({ length: data.hours }, (_, i) => hourLabel(i));
    return {
      animationThreshold: 50000,
      animationDuration: 900,
      grid: Targets.map((_, i) => ({
        left: 67,
        right: 18,
        top: i * 45 + 9,
        height: 30,
      })),
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      tooltip: {
        trigger: "axis",
        formatter: (items: any[]) =>
          [
            items[0].axisValue,
            ...items.map(
              (p) =>
                p.marker +
                p.seriesName +
                "　" +
                (p.value == null ? "缺测" : fmt(p.value, 4)),
            ),
          ].join("<br>"),
      },
      graphic: Targets.map((p, i) => ({
        type: "text",
        left: 1,
        top: i * 45 + 18,
        style: { text: p, fill: accent[i], font: "bold 13px Segoe UI" },
      })),
      xAxis: Targets.map((_, i) =>
        cat(ts, {
          gridIndex: i,
          boundaryGap: false,
          axisLine: { show: false },
          axisLabel: {
            show: i === 4,
            interval: (_: number, t: string) => t.endsWith("-01 00:00"),
            formatter: (s: string) => String(+s.slice(5, 7)) + "月",
          },
        }),
      ),
      yAxis: Targets.map((_, i) =>
        val("", { gridIndex: i, show: false, scale: true }),
      ),
      series: Targets.map((p, i) =>
        line(p, data.values[p], {
          xAxisIndex: i,
          yAxisIndex: i,
          animationDuration: 900,
          itemStyle: { color: accent[i] },
          lineStyle: { width: 1, color: accent[i] },
          areaStyle: { opacity: 0.1 },
          sampling: "none",
        }),
      ),
    };
  }, [data]);
  return (
    <Card
      id="C01"
      span={8}
      title="五种污染物的全年浓度轨迹"
      sub="ANNUAL OBSERVATIONS"
      source="清洗观测 · 原始掩码"
      note="每行使用独立纵轴，断线表示缺测。PM2.5、PM10、NO、NO2 为 µg/m³；CO 为待确认的源单位。"
    >
      <Plot option={option} height={249} />
    </Card>
  );
}
const phases = [
  "插补验证",
  "基准比较",
  "残差消融",
  "多污染物扩展",
  "基础模型替换",
];
export default function Overview() {
  const annual = useData("overview/annual.json"),
    skill = useData("overview/skill.json"),
    findings = useData("overview/findings.json");
  return (
    <>
      <div className="hero">
        <div className="hero-inner">
          <div className="kicker">
            <i />
            PARIS AIR LAB <span>/</span> 2023
          </div>
          <h1>
            探索城市空气质量的<span>预测边界</span>
          </h1>
          <p>基于 MICE 多重插补与异构残差学习的城市多污染物短期浓度预测研究</p>
          <div className="hero-actions">
            <a className="btn primary" href="#performance">
              探索预测性能
            </a>
            <a className="btn quiet" href="#residual">
              查看残差学习
            </a>
          </div>
        </div>
      </div>
      {annual.data ? (
        <div className="metrics">
          {[
            ["hours", "小时级时间网格", "HOUR GRID"],
            ["pollutants", "目标污染物", "POLLUTANTS"],
            ["models", "预测模型", "MODELS"],
            ["configurations", "主实验配置", "CONFIGURATIONS"],
          ].map(([k, label, en]) => (
            <div key={k}>
              <span>{en}</span>
              <strong>
                <Count value={annual.data.stats[k]} />
              </strong>
              <small>{label}</small>
            </div>
          ))}
        </div>
      ) : (
        <Load error={annual.error} />
      )}
      <div className="grid overview-grid">
        {annual.data && <Annual data={annual.data} />}
        <section className="find-box">
          <div className="chart-id">RESEARCH FINDINGS</div>
          <h2>核心研究发现</h2>
          {findings.data ? (
            findings.data.slice(0, 3).map((r: any, i: number) => (
              <button
                key={r.title}
                style={{ animationDelay: i * 90 + "ms" }}
                onClick={() => go(r.page)}
                title={r.detail}
              >
                <strong>{r.value}</strong>
                <span>
                  {r.title}
                  <small>{r.detail}</small>
                </span>
              </button>
            ))
          ) : (
            <Load error={findings.error} />
          )}
        </section>
        {skill.data ? (
          <SkillHeat
            id="C02"
            payload={skill.data}
            onCell={(p, m) =>
              go("performance", {
                pollutant: p,
                model: m,
                imputation: "ensemble",
              })
            }
          />
        ) : (
          <Load error={skill.error} />
        )}
      </div>
      <section className="flow-section">
        <div className="chart-id">EXPERIMENT DESIGN</div>
        <h2>研究路径</h2>
        <div className="phases">
          {phases.map((p, i) => (
            <div key={p}>
              <b>E{i + 1}</b>
              <span>{p}</span>
            </div>
          ))}
        </div>
      </section>
    </>
  );
}
