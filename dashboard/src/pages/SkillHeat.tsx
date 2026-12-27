import { Card, Plot, Targets, Models, short, cat, fmt, unit } from "../ui";
export default function SkillHeat({
  payload,
  id,
  onCell,
  imputation = "ensemble",
  split = "test",
}: {
  payload: any;
  id: string;
  onCell: (p: string, m: string) => void;
  imputation?: string;
  split?: string;
}) {
  const rows = payload.rows.filter(
    (r: any) => r.imputation === imputation && r.split === split,
  );
  const range = payload.limit;
  const data = rows.map((r: any) => ({
    value: [
      Models.indexOf(r.model),
      Targets.indexOf(r.pollutant),
      Math.sign(r.skill) * Math.sqrt(Math.abs(r.skill) / range),
    ],
    r,
  }));
  const option = {
    grid: { left: 56, right: 20, top: 26, bottom: 65 },
    xAxis: cat(Models.map(short), { axisLabel: { interval: 0, rotate: 15 } }),
    yAxis: cat(Targets, { inverse: true }),
    tooltip: {
      formatter: (p: any) => {
        const r = p.data.r;
        return (
          r.pollutant +
          " · " +
          r.model +
          "<br>Skill　" +
          fmt(100 * r.skill, 2) +
          "%<br>RMSE　" +
          fmt(r.rmse, 5) +
          " " +
          unit(r.pollutant) +
          "<br>n = " +
          r.n
        );
      },
    },
    visualMap: {
      show: false,
      min: -1,
      max: 1,
      dimension: 2,
      inRange: {
        color: ["#bd5f56", "#99564e", "#263247", "#316e69", "#43b9ac"],
      },
    },
    series: [
      {
        id: "skill",
        type: "heatmap",
        data,
        itemStyle: { borderColor: "#152234", borderWidth: 2 },
        label: {
          show: true,
          color: "#f0f5fc",
          fontSize: 12,
          formatter: (p: any) => fmt(p.data.r.skill * 100, 1) + "%",
        },
        emphasis: { itemStyle: { borderColor: "#e8eef7" } },
      },
    ],
  };
  return (
    <Card
      id={id}
      title={id === "C02" ? "十模型综合 Skill 矩阵" : "跨污染物 Skill 比较"}
      sub="FORECAST SKILL"
      source="E5 · skill_scores_v2"
      note="点击单元格查看对应预测。青绿表示优于同配置 Persistence，珊瑚色表示误差增加；颜色以零为中心，采用对称平方根色阶。"
    >
      <Plot
        height={268}
        option={option}
        click={(p) => onCell(p.data.r.pollutant, p.data.r.model)}
      />
    </Card>
  );
}
