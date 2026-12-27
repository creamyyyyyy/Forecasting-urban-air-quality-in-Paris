// Run against the production dist on loopback. Inspect public chart options from the live
// component ref so the shipped app does not need to expose a browser-global test API.
import { chromium } from "playwright-core";
import fs from "node:fs/promises";
import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";
const root = process.env.DASHBOARD_URL || "http://127.0.0.1:4173";
const chrome =
  process.env.CHROME_PATH ||
  "C:/Program Files/Google/Chrome/Application/chrome.exe";
const browser = await chromium.launch({
  executablePath: chrome,
  headless: true,
  args: [
    "--disable-background-networking",
    "--disable-sync",
    "--no-first-run",
    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost",
  ],
});
const context = await browser.newContext({
  viewport: { width: 1920, height: 1080 },
  deviceScaleFactor: 1,
  locale: "zh-CN",
  serviceWorkers: "block",
});
const external = [],
  failed = [],
  errors = [],
  files = [],
  checks = [],
  timings = {},
  screens = [];
const page = await context.newPage();
await context.route("**/*", (r) => {
  const url = new URL(r.request().url());
  if (url.origin === new URL(root).origin) return r.continue();
  external.push(url.href);
  return r.abort();
});
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => {
  if (m.type() === "error") errors.push(m.text());
});
page.on("response", (r) => {
  if (r.status() >= 400) failed.push(r.url());
  if (r.url().includes("/data/")) files.push(r.url());
});
page.setDefaultTimeout(10000);
await page.addInitScript(() => {
  window.qaChart = (id) => {
    const plot = document.querySelector("#" + id + " .plot");
    if (!plot) return null;
    let f = plot[Object.keys(plot).find((k) => k.startsWith("__reactFiber"))];
    while (f) {
      let h = f.memoizedState;
      while (h) {
        const ref = h.memoizedState?.current;
        if (ref?.getZr && ref?.getOption) return ref;
        h = h.next;
      }
      f = f.return;
    }
    return null;
  };
  window.qaCount = () =>
    [...document.querySelectorAll(".plot")].filter((e) =>
      e.querySelector("canvas"),
    ).length;
});
const clickNav = async (id) => {
  await page.locator('nav a[href="#' + id + '"]').click();
  await page.waitForFunction(
    (id) =>
      document
        .querySelector('nav a[aria-current="page"]')
        ?.getAttribute("href") ===
      "#" + id,
    id,
  );
};
async function chart(id) {
  await page.locator("#" + id).scrollIntoViewIfNeeded();
  await page.waitForFunction((id) => Boolean(window.qaChart(id)), id);
}
async function option(id) {
  return page.evaluate((id) => {
    const c = window.qaChart(id);
    return c
      ?.getOption()
      .series?.map((s) => ({
        id: s.id,
        n: s.data?.length,
        name: s.name,
        first: s.data?.[0],
      }));
  }, id);
}
async function cell(id, coord, click = true) {
  await chart(id);
  const pos = await page.evaluate(
    ({ id, coord }) => {
      const c = window.qaChart(id);
      const p = c.convertToPixel({ gridIndex: 0 }, coord),
        r = c.getDom().getBoundingClientRect();
      return [r.x + p[0], r.y + p[1]];
    },
    { id, coord },
  );
  await page.mouse.move(...pos);
  if (click) await page.mouse.click(...pos);
}
async function check(val, label) {
  assert.ok(val, label);
  checks.push(label);
}
async function select(scope, label, value) {
  await scope.getByLabel(label, { exact: true }).selectOption(value);
}
async function screenshot(id) {
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(650);
  await page.screenshot({ path: "docs/screenshots/" + id + ".png" });
  screens.push(id);
}
async function waitForModel(id) {
  await chart(id);
  await page.waitForTimeout(380);
}
async function layout(width, height) {
  await page.setViewportSize({ width, height });
  for (const id of [
    "overview",
    "performance",
    "residual",
    "imputation",
    "insights",
  ]) {
    await clickNav(id);
    await page.waitForTimeout(100);
    await check(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth + 1,
      ),
      "layout " + width + " × " + height + " " + id,
    );
  }
}
const observedChartIds = new Set();
async function allCharts(ids) {
  for (const id of ids) {
    await chart(id);
    const n = await option(id);
    await check(n?.length > 0, id + " renders data series");
    observedChartIds.add(id);
  }
}
await fs.mkdir("docs/screenshots", { recursive: true });
try {
  const t = performance.now();
  await page.goto(root);
  await page.locator("#C01 canvas").first().waitFor();
  await page.waitForFunction(
    () => document.querySelector(".metrics strong")?.textContent === "8,760",
  );
  timings.home_ready_ms = Math.round(performance.now() - t);
  await check(
    files
      .filter((f) => f.endsWith(".json"))
      .every((f) => f.includes("/overview/")),
    "homepage only loads overview data",
  );
  await screenshot("01-overview");
  await allCharts(["C01", "C02"]);
  await cell("C02", [2, 2]);
  await page.waitForURL("**/#performance?**");
  await page.locator("#C08 canvas").first().waitFor();
  await check(
    (await page.getByLabel("污染物", { exact: true }).inputValue()) === "NO",
    "C02 click selects target on C08",
  );
  await clickNav("overview");
  await page.locator(".find-box button").nth(2).click();
  await page.waitForURL("**/#performance");
  await screenshot("03-performance");
  await allCharts(["C08", "C09", "C10", "C11", "C12"]);
  const pstart = performance.now();
  await select(page, "污染物", "CO");
  await page.waitForFunction(
    () =>
      document.querySelector("#C08 canvas") &&
      document
        .querySelector(".controls .subnote")
        ?.textContent?.includes("1,742"),
  );
  timings.first_shard_render_ms = Math.round(performance.now() - pstart);
  const pCached = performance.now();
  await select(page, "污染物", "PM2.5");
  await page.waitForFunction(
    () =>
      document.querySelector("#C08 canvas") &&
      document
        .querySelector(".controls .subnote")
        ?.textContent?.includes("1,723"),
  );
  timings.cached_switch_ms = Math.round(performance.now() - pCached);
  await select(page, "插补方案", "mean");
  await select(page, "数据划分", "validation");
  await chart("C08");
  await select(page, "数据划分", "test");
  await select(page, "插补方案", "ensemble");
  await waitForModel("C08");
  const before = JSON.stringify(await option("C09"));
  await page.locator("#C08").getByRole("button", { name: "完整时段" }).click();
  await page.waitForTimeout(180);
  const zoom = async () =>
    page.evaluate(
      () =>
        window.qaChart("C08").getOption().dataZoom[0].end -
        window.qaChart("C08").getOption().dataZoom[0].start,
    );
  await check((await zoom()) > 99, "C08 full time range");
  const rect = await page.locator("#C08 .plot").boundingBox();
  await page.mouse.move(rect.x + rect.width * 0.5, rect.y + 140);
  await page.mouse.wheel(0, -360);
  await page.waitForTimeout(250);
  await check((await zoom()) < 99, "C08 wheel zoom");
  await page.locator("#C08").getByText("重置时间窗口").click();
  await page.waitForTimeout(150);
  await check(
    JSON.stringify(await option("C09")) === before,
    "zoom preserves complete ranking",
  );
  await page.getByRole("button", { name: "曲线 LSTM", exact: true }).click();
  await check(
    (await option("C08")).some((s) => s.name === "LSTM"),
    "curve model selection",
  );
  await page.evaluate(() => {
    const c = window.qaChart("C08");
    c.dispatchAction({ type: "legendToggleSelect", name: "LSTM" });
    c.dispatchAction({ type: "showTip", seriesIndex: 0, dataIndexInside: 1 });
  });
  await check(
    await page.evaluate(
      () => window.qaChart("C08").getOption().legend[0].selected.LSTM === false,
    ),
    "C08 legend independently hides model",
  );
  await select(page.locator("#C09"), "指标", "skill");
  await waitForModel("C09");
  const rank = await page.evaluate(
    () => window.qaChart("C09").getOption().series[0].data,
  );
  const pick = rank.find((r) => r.value > 0);
  await cell("C09", [pick.value * 0.6, pick.name]);
  await check(
    (await page.getByLabel("模型", { exact: true }).inputValue()) ===
      pick.model,
    "C09 bar selects C11 model",
  );
  await cell("C10", [4, 3]);
  await check(
    (await page.getByLabel("污染物", { exact: true }).inputValue()) === "NO2",
    "C10 selects C08 target",
  );
  await clickNav("imputation");
  await screenshot("02-imputation");
  await allCharts(["C03", "C04", "C05", "C06", "C07"]);
  for (const target of ["NO2", "NO", "PM10", "CO", "PM2.5"]) {
    await select(page, "污染物", target);
    await chart("C05");
  }
  for (const s of ["random_5pct", "random_10pct", "block_12h"])
    await select(page, "遮蔽场景", s);
  await select(page.locator("#C06"), "指标", "mae");
  await select(page, "预测模型", "Random Forest");
  await clickNav("residual");
  await screenshot("04-residual");
  await allCharts(["C13", "C14", "C15", "C16", "C17"]);
  await select(page.locator("#C13"), "指标", "r2");
  await select(page, "插补方案", "mean");
  await waitForModel("C14");
  // Hit actual second-series glyph via its rendered geometry, including the group offset.
  const hit = await page.evaluate(() => {
    const c = window.qaChart("C14");
    const el = c.getModel().getSeriesByIndex(1).getData().getItemGraphicEl(3),
      s = el.shape,
      b = c.getDom().getBoundingClientRect();
    return [b.x + s.x + s.width / 2, b.y + s.y + s.height / 2];
  });
  await page.mouse.click(...hit);
  await check(
    (await page.getByLabel("污染物", { exact: true }).inputValue()) === "NO2" &&
      (await page.getByLabel("基础模型").inputValue()) === "LSTM",
    "C14 click controls residual analysis",
  );
  await page.locator("summary").click();
  await page.getByRole("button", { name: "应用残差修正" }).click();
  await check(
    (await page.locator(".current-state").innerText()).includes("已应用"),
    "residual correction applied",
  );
  await page.getByRole("button", { name: "重置", exact: true }).click();
  await check(
    (await page.locator(".current-state").innerText()).includes("基础模型预测"),
    "residual demo reset",
  );
  await page.getByRole("button", { name: "应用残差修正" }).click();
  await clickNav("insights");
  await screenshot("05-insights");
  await allCharts(["C18", "C19", "C20"]);
  await select(page, "峰值污染物", "NO");
  await select(page, "固定事件", "peak_2");
  await select(page, "污染物", "NO2");
  await select(page, "插补方案", "mean");
  for (const q of await page
    .getByLabel("候选 / 参照")
    .locator("option")
    .evaluateAll((es) => es.map((e) => e.value)))
    await select(page, "候选 / 参照", q);
  await page.getByText("在预测页定位事件").click();
  await page.waitForURL("**/#performance?**");
  await waitForModel("C08");
  await check(
    await page.evaluate(() => {
      const c = window.qaChart("C08").getOption(),
        q = new URLSearchParams(location.hash.split("?")[1]);
      return (
        c.xAxis[0].data[c.dataZoom[0].startValue] ===
          q.get("start").slice(0, 16) &&
        c.xAxis[0].data[c.dataZoom[0].endValue] === q.get("end").slice(0, 16)
      );
    }),
    "event opens exact saved hourly range",
  );
  await layout(1366, 768);
  await clickNav("performance");
  await screenshot("06-performance-1366");
  await chart("C09");
  for (const metric of ["mae", "rmse", "r2", "skill"]) {
    await select(page.locator("#C09"), "指标", metric);
    await page.waitForTimeout(650);
    const values = await page.evaluate(() => {
      const c = window.qaChart("C09"), s = c.getModel().getSeriesByIndex(0);
      return s.option.data.map((r, i) => {
        const shape = s.getData().getItemGraphicEl(i).shape;
        return {value:r.value, y:shape.y + shape.height / 2};
      }).sort((a,b)=>a.y-b.y).map(r=>r.value);
    });
    const ascending = ["mae","rmse"].includes(metric);
    await check(values.length === 10 && values.every((x,i)=>!i || (ascending ? x>=values[i-1] : x<=values[i-1])), "C09 visual sort " + metric);
  }
  await chart("C08");
  const c08Tip = await page.evaluate(() => {
    const c=window.qaChart("C08"), o=c.getOption(), i=o.dataZoom[0].startValue+2;
    const a=c.convertToPixel({gridIndex:0},[i,o.series[0].data[i]]), b=c.getDom().getBoundingClientRect();
    return [a[0]+b.x,a[1]+b.y];
  });
  await page.mouse.move(...c08Tip);
  await page.waitForFunction(()=>document.querySelector("#C08 .plot")?.innerText.includes("真实观测"));
  await check((await page.locator("#C08 .plot").innerText()).includes("LightGBM"),"C08 pointer tooltip compares models with truth");
  await clickNav("imputation");
  await cell("C03",[4520,2],false);
  await check((await page.locator(".mask-tip").innerText()).includes("能见度"),"mask tooltip identifies variable at actual hour");
  await layout(1600, 900);
  await layout(1920, 1080);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await clickNav("overview");
  await chart("C01");
  await check(
    await page.evaluate(
      () => window.qaChart("C01").getOption().animation === false,
    ),
    "reduced-motion honored",
  );
  await check(observedChartIds.size === 20, "20 chart IDs");
  const cdp=await context.newCDPSession(page);
  const heap=[];
  for(let cycle=0;cycle<4;cycle++){
    for(const id of ["performance","residual","imputation","insights","overview"])await clickNav(id);
    await chart("C01");await page.waitForTimeout(180);
    await cdp.send("HeapProfiler.collectGarbage");
    heap.push((await cdp.send("Runtime.getHeapUsage")).usedSize);
  }
  timings.warm_navigation_heap_bytes=heap;
  await check(heap.at(-1)-heap[0]<10*1024*1024,"warm navigation heap growth below 10 MiB over four cycles");
  // Check the explicit error state in a separate, deliberately faulted tab.
  const fault=await context.newPage();
  await fault.route("**/performance/predictions/PM25_ensemble_test.json",r=>r.fulfill({status:404,body:"missing"}));
  await fault.goto(root+"/#performance");
  await check((await fault.locator("#C11 .err").innerText()).includes("404"),"missing shard displays its real read error");
  await fault.close();
  await check(
    external.length === 0 && !failed.length && !errors.length,
    "no remote or failed requests or runtime errors",
  );
  console.log(
    "Passed",
    checks.length,
    "browser checks",
    JSON.stringify(timings),
  );
} finally {
  await fs.writeFile(
    "docs/browser_validation.json",
    JSON.stringify(
      {
        passed:
          checks.includes("no remote or failed requests or runtime errors") &&
          !errors.length &&
          !failed.length &&
          !external.length,
        checks,
        timings,
        screens,
        errors,
        failed,
        external,
        network:
          "Local HTTP only. Browser requests intercepted and non-loopback origins denied; DNS mapped to NOTFOUND.",
        browser: await browser.version(),
      },
      null,
      2,
    ),
  );
  await browser.close();
}
