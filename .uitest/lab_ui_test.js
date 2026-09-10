/* Strategy Lab UI test — drives the real web UI at localhost:5000 with Playwright. */
const { chromium } = require("C:/Users/DELL XPS 9360/node_modules/playwright-core");
const fs = require("fs");
const path = require("path");

const CHROME = process.env.LOCALAPPDATA + "/ms-playwright/chromium-1228/chrome-win64/chrome.exe";
const OUT = "C:/Users/DELL XPS 9360/Documents/GitHub/Bot/gui-test-screenshots";
fs.mkdirSync(OUT, { recursive: true });

const results = [];
const consoleErrors = [];
function check(name, cond, detail = "") {
  results.push({ name, ok: !!cond, detail });
  console.log((cond ? "PASS  " : "FAIL  ") + name + (cond ? "" : `  [${detail}]`));
}

(async () => {
  const browser = await chromium.launch({ executablePath: CHROME, headless: true });
  const page = await browser.newPage({ viewport: { width: 1680, height: 950 } });
  page.on("console", m => { if (m.type() === "error") consoleErrors.push(m.text()); });
  page.on("pageerror", e => consoleErrors.push("PAGEERROR: " + e.message));
  page.on("dialog", d => d.accept());

  const shot = async n => { const f = path.join(OUT, n + ".png"); await page.screenshot({ path: f, fullPage: false }); return f; };

  try {
    // 1. load terminal
    await page.goto("http://localhost:5000", { waitUntil: "domcontentloaded", timeout: 30000 });
    await page.waitForSelector("#cfgStrategy", { timeout: 15000 });
    await page.waitForTimeout(1500);
    await shot("t1_initial_load");
    check("t1 terminal loads", true);

    // 2. open Strategy Lab tab
    await page.getByRole("button", { name: "STRATEGY LAB" }).click();
    await page.waitForSelector("#labList button", { timeout: 20000 });
    await page.waitForTimeout(600);
    const listText = (await page.locator("#labList").innerText()).toLowerCase();
    check("t2 lab tab renders list", listText.includes("built-in") && listText.includes("custom") &&
      listText.includes("ob_retest_example"), listText.slice(0, 120));
    await shot("t2_lab_tab");

    // 3. select example custom strategy
    await page.locator("#labList").getByRole("button", { name: "OB_Retest_Example" }).click();
    await page.waitForTimeout(400);
    const paramCount = await page.locator("#labParamsRows .grid").count();
    const condCount = await page.locator("#labCondRows input").count();
    const entryVal = await page.locator("#labEntry").inputValue();
    check("t3 example loads into editor", paramCount === 3 && condCount >= 1 && entryVal.includes("where(is_high"),
      `params=${paramCount} conds=${condCount} entry=${entryVal.slice(0, 40)}`);
    await shot("t3_example_selected");

    // 4. quick test run
    await page.locator("#btnLabTest").click();
    await page.waitForSelector("#labTestResults table", { timeout: 90000 });
    const testText = await page.locator("#labTestResults").innerText();
    check("t4 quick test shows results", /Signals/.test(testText) && /Win Rate/.test(testText), testText.slice(0, 150));
    await shot("t4_quick_test_results");

    // 5. main dropdown has custom entries
    const opts = await page.locator("#cfgStrategy option").allTextContents();
    check("t5 cfgStrategy includes custom", opts.some(o => o.includes("OB_Retest_Example")), opts.join(","));

    // 6. built-in select + tuning panel
    await page.locator("#labList").getByRole("button", { name: "Structure2", exact: true }).click();
    await page.waitForTimeout(800);
    const infoVisible = await page.locator("#labBuiltinInfo").isVisible();
    const tuneVisible = await page.locator("#labTuneCard").isVisible();
    const tuneRows = await page.locator("#labTuneRows .lab-tune-input").count();
    check("t6 builtin info + tuning panel", infoVisible && tuneVisible && tuneRows === 3,
      `info=${infoVisible} tune=${tuneVisible} rows=${tuneRows}`);
    await shot("t6_builtin_tuning");

    // 7. duplicate built-in -> editable custom
    await page.locator("#btnLabDuplicate").click();
    await page.waitForTimeout(400);
    const dupName = await page.locator("#labName").inputValue();
    const nameEditable = await page.locator("#labName").isEditable();
    check("t7 duplicate builtin opens editor", nameEditable && dupName.includes("_v2"), `name=${dupName}`);
    // rename + save
    await page.fill("#labName", "UI_Made_Strategy");
    await page.locator("#btnLabSave").click();
    await page.waitForFunction(() => document.getElementById("labStatus").textContent.includes("saved"), null, { timeout: 20000 });
    await page.waitForSelector("#labList >> text=UI_Made_Strategy", { timeout: 10000 });
    const listAfterSave = await page.locator("#labList").innerText();
    check("t7b save creates custom strategy", listAfterSave.includes("UI_Made_Strategy"));
    await shot("t7_saved_custom");

    // 8. invalid expression -> inline error, no crash
    await page.locator("#labEntry").fill("high_0 +");
    await page.locator("#btnLabSave").click();
    await page.waitForFunction(() => document.getElementById("labStatus").textContent.includes("fail"),
      null, { timeout: 20000 });
    const errText = await page.locator("#labStatus").innerText();
    check("t8 invalid expr rejected with message", errText.toLowerCase().includes("failed"), errText);
    await shot("t8_invalid_expr_error");

    // 9. optimizer run via UI (selected strategy = UI_Made_Strategy)
    await page.locator("#labOptIters").fill("6");
    await page.locator("#btnLabOptimize").click();
    await page.waitForSelector("#labOptBest:not(.hidden)", { timeout: 420000 });
    await page.waitForTimeout(800);
    const bestText = await page.locator("#labOptBest").innerText();
    const logText = await page.locator("#labOptLog").innerText();
    check("t9 optimizer streams logs + best panel", bestText.includes("BEST") && logText.length > 100,
      bestText.slice(0, 120));
    await shot("t9_optimizer_best");

    // 10. optimization history list refreshed
    const histText = await page.locator("#labOptHistory").innerText();
    check("t10 opt history shows run", /Volatility 100 Index/.test(histText), histText.slice(0, 100));
    await shot("t10_opt_history");

    // 11. delete the UI-made strategy via UI
    await page.locator("#labList").getByRole("button", { name: "UI_Made_Strategy" }).click();
    await page.waitForTimeout(300);
    await page.locator("#btnLabDelete").click();
    await page.waitForTimeout(1200);
    const listAfterDel = await page.locator("#labList").innerText();
    check("t11 delete custom strategy", !listAfterDel.includes("UI_Made_Strategy"));
    await shot("t11_after_delete");

  } catch (e) {
    check("UNEXPECTED", false, e.message);
    try { await shot("tx_unexpected"); } catch (_) {}
  }

  await browser.close();

  console.log("\n--- console errors captured:", consoleErrors.length);
  consoleErrors.slice(0, 10).forEach(e => console.log("  ", e.slice(0, 200)));
  const failed = results.filter(r => !r.ok);
  console.log(`\n${results.length - failed.length}/${results.length} UI checks passed`);
  process.exit(failed.length ? 1 : 0);
})();
