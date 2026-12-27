import { useEffect, useState, lazy, Suspense } from "react";
import { Load, Models, Targets } from "./ui";
import Overview from "./pages/Overview";
const Performance = lazy(() => import("./pages/Performance")),
  Imputation = lazy(() => import("./pages/Imputation")),
  Residual = lazy(() => import("./pages/Residual")),
  Insights = lazy(() => import("./pages/Insights"));
const pages = [
  ["overview", "研究总览"],
  ["imputation", "数据与插补"],
  ["performance", "预测性能"],
  ["residual", "残差学习"],
  ["insights", "研究发现"],
];
function route() {
  const [raw, query] = location.hash.slice(1).split("?");
  const params = Object.fromEntries(new URLSearchParams(query));
  const valid: Record<string, string[]> = {
    pollutant: Targets,
    model: Models,
    imputation: ["mean", "ensemble"],
    split: ["test", "validation"],
  };
  for (const [key, values] of Object.entries(valid)) {
    if (!values.includes(params[key])) delete params[key];
  }
  return {
    id: pages.some(([id]) => id === raw) ? raw : "overview",
    params,
  };
}
function Mark() {
  return (
    <svg width="35" height="35" viewBox="0 0 40 40" aria-hidden="true">
      <rect
        x="1"
        y="1"
        width="38"
        height="38"
        rx="9"
        fill="#142c35"
        stroke="#386361"
      />
      <g
        fill="none"
        stroke="#65ddd0"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M7 28l9-17 8 17M12 22h10M21 18l3-6 9 16" />
        <path d="M7 32h26" opacity=".5" />
      </g>
    </svg>
  );
}
export default function App() {
  const [r, set] = useState(route);
  useEffect(() => {
    const listener = () => {
      set(route());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", listener);
    return () => window.removeEventListener("hashchange", listener);
  }, []);
  useEffect(() => {
    document.title = pages.find((p) => p[0] === r.id)![1] + " · PARIS AIR LAB";
  }, [r.id]);
  return (
    <>
      <header className="mast">
        <div className="mast-in">
          <a className="brand" href="#overview">
            <Mark />
            <span>
              PARIS AIR LAB<small>巴黎空气质量研究实验室</small>
            </span>
          </a>
          <nav aria-label="研究页面">
            {pages.map(([id, name]) => (
              <a
                key={id}
                href={"#" + id}
                aria-current={id === r.id ? "page" : undefined}
              >
                {name}
              </a>
            ))}
          </nav>
          <span className="edition">
            PARIS <b>/</b> 2023
          </span>
        </div>
      </header>
      <main className="wrap" key={r.id}>
        <Suspense fallback={<Load />}>
          {r.id === "overview" ? (
            <Overview />
          ) : r.id === "performance" ? (
            <Performance params={r.params} />
          ) : r.id === "residual" ? (
            <Residual />
          ) : r.id === "imputation" ? (
            <Imputation />
          ) : (
            <Insights />
          )}
        </Suspense>
      </main>
      <footer className="site-foot">
        <strong>PARIS AIR LAB</strong>
        <span>Urban Air Quality Forecasting Research</span>
        <span>Paris · 2023</span>
      </footer>
    </>
  );
}
