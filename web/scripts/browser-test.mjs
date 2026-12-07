// Headless Chrome + SwiftShader WebGPU test: self-test (GPU vs CPU reference) + screenshots.
import { chromium } from "playwright";
import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";
const url0 = process.env.URL || "http://localhost:5181/";
const shots = new URL("../../screenshots/", import.meta.url).pathname;
mkdirSync(shots, { recursive: true });
let server;
if (!process.env.URL) {
  server = spawn("npx", ["vite", "preview", "--port", "5181", "--strictPort"], { cwd: new URL("..", import.meta.url).pathname, stdio: "ignore" });
  await new Promise((r) => setTimeout(r, 2500));
}
const browser = await chromium.launch({ executablePath: "/usr/bin/google-chrome", headless: true,
  args: ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan", "--use-angle=swiftshader", "--ignore-gpu-blocklist"] });
const runs = (process.env.RUNS || "selftest,scarf,closeup,skirt,cape,nogpu").split(",");
const extra = process.env.EXTRA || "";
const results = {};
for (const run of runs) {
  const page = await browser.newPage({ viewport: run === "mobile" ? { width: 390, height: 844 } : { width: 1280, height: 800 }, deviceScaleFactor: 1 });
  const logs = [];
  page.on("console", (m) => logs.push(m.text()));
  page.on("pageerror", (e) => logs.push("PAGEERROR " + e.message));
  const q = { selftest: "?selftest=1&q=low&garment=scarf", scarf: "?q=low&garment=scarf", closeup: "?q=low&garment=scarf&colour=burgundy", skirt: "?q=low&garment=scarf%2Bskirt&fabric=velvet&colour=sapphire", cape: "?q=low&garment=cape&fabric=velvet&colour=emerald", nogpu: "?nogpu=1", mobile: "?q=low&garment=scarf&lang=en" }[run] + extra;
  await page.goto(url0 + q);
  const simTarget = Number(process.env.SIMT || 1.2);
  const t0 = Date.now();
  if (run === "selftest") {
    await page.waitForFunction(() => window.__selftest, null, { timeout: 600000 });
    results.selftest = await page.evaluate(() => window.__selftest);
  } else if (run !== "nogpu") {
    await page.waitForFunction((s) => window.__nedo && window.__nedo.simTime >= s, simTarget, { timeout: 1500000, polling: 2000 });
    if (run === "closeup") { await page.click('button[data-act="close"]'); await page.click('button[data-act="turn"]'); }
    await page.waitForTimeout(run === "closeup" ? 6000 : 1500);
    results[run] = { ...(await page.evaluate(() => window.__nedo)), wallSec: (Date.now() - t0) / 1000 };
  } else {
    await page.waitForTimeout(3000);
    results.nogpu = await page.evaluate(() => window.__nedo);
  }
  await page.screenshot({ path: `${shots}${run}.png` });
  if (run === "scarf") {
    await page.click('button[data-act="turn"]'); await page.click('button[data-act="close"]');
    await page.waitForTimeout(8000);
    await page.screenshot({ path: `${shots}closeup.png` });
  }
  results[run + "_errors"] = logs.filter((l) => /error|PAGEERROR|warn|grad worst/i.test(l)).slice(0, 5);
  console.log(run, JSON.stringify(results[run]), JSON.stringify(results[run + "_errors"]));
  await page.close();
}
await browser.close();
server?.kill();
