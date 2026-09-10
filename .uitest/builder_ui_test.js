/* Chart-builder E2E: click swings on the real chart, craft conditions, save strategy. */
const pw = require("C:/Users/DELL XPS 9360/node_modules/playwright-core");
const path = require("path");
const OUT = "C:/Users/DELL XPS 9360/Documents/GitHub/Bot/gui-test-screenshots";

const results = [];
const errs = [];
function check(name, cond, detail = "") {
  results.push({ name, ok: !!cond });
  console.log((cond ? "PASS  " : "FAIL  ") + name + (cond ? "" : `  [${detail}]`));
}

(async () => {
  const browser = await pw.chromium.launch({
    executablePath: process.env.LOCALAPPDATA + "/ms-playwright/chromium-1228/chrome-win64/chrome.exe",
    headless: true,
  });
  const page = await browser.newPage({ viewport: { width: 1680, height: 1000 } });
  page.on("pageerror", e => errs.push("PAGEERROR: " + e.message.slice(0, 150)));
  page.on("dialog", d => d.accept());

  try {
    await page.goto("http://localhost:5000", { waitUntil: "load", timeout: 30000 });
    await page.waitForSelector("#cfgStrategy", { timeout: 15000 });

    // open Strategy Lab
    await page.getByRole("button", { name: "STRATEGY LAB" }).click();
    await page.waitForSelector("#labList button", { timeout: 20000 });

    // enable chart builder
    await page.locator("#labBuilderEnabled").check();
    await page.waitForSelector("#labBuilderChart canvas", { timeout: 60000 });
    await page.waitForFunction(() => document.getElementById("labBuilderMatchInfo") !== undefined &&
      window.__builderReady !== false, null, { timeout: 1000 }).catch(() => {});
    await page.waitForTimeout(2500);
    const canvasCount = await page.locator("#labBuilderChart canvas").count();
    check("b1 builder chart renders", canvasCount > 0, `canvases=${canvasCount}`);
    await page.screenshot({ path: path.join(OUT, "cb1_builder_loaded.png") });

    // grab builder state: anchor via direct chart click needs coordinates.
    // The chart click handler maps x->nearest pivot. We simulate real chart clicks
    // via lightweight-charts API is not possible; use param.point... Instead we
    // call the same internal handler with synthetic param objects? No - black-box:
    // click at actual pixel positions of pivots. Get pivot coords from series API.
    const pivotCoords = await page.evaluate(() => {
      // find pivot times visible: use builder.ctx pivots + series.timeScale().timeToCoordinate
      const pivots = builder.ctx.pivots.slice(-120);
      const ts = builder.chart.timeScale();
      const series = builder.series;
      return pivots.map((p, i) => {
        const t = (() => { const s = p.time.replace(" ", "T") + "Z"; return Math.floor(new Date(s).getTime() / 1000); })();
        const x = ts.timeToCoordinate(t);
        const y = series.priceToCoordinate(p.price);
        return { i: pivots.length - 120 + i >= 0 ? (builder.ctx.pivots.length - 120 + i) : i, x, y, price: p.price, time: p.time, type: p.type };
      }).filter(p => p.x !== null && p.y !== null);
    });
    check("b2 swing coordinates resolvable", pivotCoords.length >= 10, `coords=${pivotCoords.length}`);

    // pick the LAST pivot as anchor (most recent), then two earlier pivots as roles
    // anchor: a 'high' pivot => long pattern
    const highs = pivotCoords.filter(p => p.type === "high");
    const lows = pivotCoords.filter(p => p.type === "low");
    const anchor = highs[highs.length - 1];
    const anchorBox = await page.locator("#labBuilderChart").boundingBox();

    async function clickAt(coord) {
      await page.mouse.click(anchorBox.x + coord.x, anchorBox.y + coord.y);
      await page.waitForTimeout(600);
    }

    await clickAt(anchor);
    const anchorSet = await page.evaluate(() => builder.anchor !== null);
    check("b3 anchor set by chart click", anchorSet);

    // click two older highs -> first becomes pending role, second completes condition
    const olderHighs = highs.filter(h => h !== anchor && h.time < anchor.time).slice(-2);
    for (const c of olderHighs) await clickAt(c);
    await page.waitForFunction(() => builder.conds.length === 1, null, { timeout: 10000 });
    const condsAfter = await page.evaluate(() => JSON.parse(JSON.stringify(builder.conds)));
    check("b4 condition crafted from clicks", condsAfter.length === 1 &&
      /^(high|low)_\d+$/.test(condsAfter[0].left) && /^(high|low)_\d+$/.test(condsAfter[0].right),
      JSON.stringify(condsAfter));

    // add second condition using a low swing
    const olderLows = lows.filter(l => l.time < anchor.time).slice(-1);
    if (olderLows.length) {
      // need two clicks: first pending, second completes
      const olderLows2 = lows.filter(l => l.time < anchor.time).slice(-2);
      for (const c of olderLows2) await clickAt(c);
    }
    const condsAfter2 = await page.evaluate(() => builder.conds.length);
    const matchInfo = await page.locator("#labBuilderMatchInfo").textContent();
    console.log("   conditions now:", condsAfter2, "|", matchInfo);
    check("b5 preview match count shown", /match in window/.test(matchInfo), matchInfo);

    await page.screenshot({ path: path.join(OUT, "cb2_anchored_conditions.png") });

    // USE PATTERN -> EDITOR
    await page.locator("#btnLabBuilderUse").click();
    await page.waitForTimeout(400);
    const condText = await page.locator("#labCondRows input").first().inputValue();
    check("b6 pattern moved to editor", condText.includes("is_high") && condText.includes(">"),
      condText.slice(0, 100));
    const entryVal = await page.locator("#labEntry").inputValue();
    check("b7 entry expression generated", entryVal.includes("ob_retrace_level"), entryVal);

    // Save it
    const name = "ChartCraft_E2E";
    await page.fill("#labName", name);
    await page.locator("#btnLabSave").click();
    await page.waitForFunction(() => document.getElementById("labStatus").textContent.includes("saved"), null, { timeout: 20000 });
    await page.waitForSelector("#labList >> text=" + name, { timeout: 10000 });
    check("b8 strategy saved", true);

    // appears in list and dropdown
    const listText = (await page.locator("#labList").innerText()).toLowerCase();
    const ddOpts = await page.locator("#cfgStrategy option").allTextContents();
    check("b9 appears in list + main dropdown", listText.includes("chartcraft_e2e") &&
      ddOpts.some(o => o.includes(name)), listText.slice(0, 80));

    // Quick Test the crafted strategy
    await page.locator("#btnLabTest").click();
    await page.waitForSelector("#labTestResults table, #labTestResults .text-rose-400", { timeout: 90000 });
    const testText = await page.locator("#labTestResults").innerText();
    check("b10 quick test runs on crafted strategy", /Signals/.test(testText) || /no signals/i.test(testText), testText.slice(0, 120));
    await page.screenshot({ path: path.join(OUT, "cb3_saved_and_tested.png") });

    // cleanup: delete via UI
    await page.locator("#labList").getByRole("button", { name }).click();
    await page.waitForTimeout(300);
    await page.locator("#btnLabDelete").click();
    await page.waitForTimeout(1000);
    const listAfter = (await page.locator("#labList").innerText()).toLowerCase();
    check("b11 cleanup delete", !listAfter.includes("chartcraft_e2e"));

  } catch (e) {
    check("UNEXPECTED", false, e.message);
    try { await page.screenshot({ path: path.join(OUT, "cbx_unexpected.png") }); } catch (_) {}
  }

  await browser.close();
  const failed = results.filter(r => !r.ok);
  console.log("\nconsole/page errors:", errs.length ? errs : "none");
  console.log(`${results.length - failed.length}/${results.length} builder checks passed`);
  process.exit(failed.length ? 1 : 0);
})();
