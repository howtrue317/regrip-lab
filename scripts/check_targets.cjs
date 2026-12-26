/* Optional browser checks. Run from the repository root with Playwright installed. */
const { chromium } = require("playwright");
const { pathToFileURL } = require("node:url");
const path = require("node:path");
const fs = require("node:fs/promises");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
    headless: true,
    args: ["--disable-background-networking", "--disable-extensions"],
  });
  const base = process.argv[2] || pathToFileURL(path.resolve("docs/targets.html")).href;
  const widths = process.argv[3] ? process.argv[3].split(",").map(Number) : [1400, 390, 320, 768, 1024];
  try {
    for (const width of widths) {
      const page = await browser.newPage({ viewport: { width, height: 950 } });
      page.setDefaultTimeout(35000);
      let errors = [];
      page.on("pageerror", (e) => {
        errors.push(String(e));
        console.error(e);
      });
      page.on("requestfailed", (req) => {
        let u = req.url(),
          error = req.failure()?.errorText;
        if (!/ABORTED/.test(error)) errors.push(u + " " + error);
      });
      page.on("response", (r) => {
        if (r.status() >= 400) errors.push(r.url() + " " + r.status());
      });
      await page.goto(base, { waitUntil: "load" });
      await page.waitForFunction(
        () => document.getElementById("map0").getContext("2d").getImageData(2, 2, 1, 1).data[3] > 0,
      );
      const screen = async (s) => {
        if (process.env.SNAPSHOT_DIR)
          await page.screenshot({
            path: path.resolve(process.env.SNAPSHOT_DIR, s + "-" + width + ".png"),
          });
      };
      const check = async () => {
        const r = await page.evaluate(() => [innerWidth, document.documentElement.scrollWidth]);
        assert.equal(r[0], r[1], "page overflow " + r);
      };
      await check();
      if ([390, 1400, 320].includes(width)) await screen("home");
      await page.locator("#clipLink").click();
      assert.equal(await page.locator("#seed").inputValue(), "8030921");
      await page.waitForFunction(() =>
        document.querySelector("#sensors .cell-image")?.style.backgroundImage.includes("rgb-09"),
      );
      await page.waitForFunction(() => location.hash.startsWith("#case-"));
      await page.evaluate(() => document.getElementById("inspect").scrollIntoView());
      await page.waitForFunction(
        () => Array.from(document.querySelectorAll("#sensors .cell-image")).length === 4,
      );
      if ([390, 1400].includes(width)) await screen("inspect");
      for (const [kind, seed, count] of [
        ["scene", 8030921, 1],
        ["mission", 8060056, 2],
        ["four", 8080150, 3],
      ]) {
        const link = page.locator("#" + kind + "Download");
        const command = await page.locator("#" + kind + "Command").textContent();
        const url = await link.getAttribute("href");
        const entry = JSON.parse(decodeURIComponent(url.split(",")[1]));
        assert.equal(entry.seed, seed);
        assert.equal(entry.command, command);
        if (kind === "scene") assert.equal(entry.active.miss_mm.toFixed(1), "3.4");
        if (kind === "four") assert.equal(entry.outcomes.revised.read_angles.length, count);
        if (kind === "mission") assert.equal(entry.outcomes.active.picks.length, count);
        if (width === widths[0]) {
          await page.locator("#" + kind + "Export summary").click();
          const [download] = await Promise.all([page.waitForEvent("download"), link.click()]);
          assert.deepEqual(JSON.parse(await fs.readFile(await download.path(), "utf8")), entry);
          assert.match(download.suggestedFilename(), new RegExp(seed));
          await page.locator("#" + kind + "Export summary").click();
        }
      }
      await page.locator('a[href="#case-losses"]').click();
      await page.waitForFunction(() => document.getElementById("filter").value === "losses");
      assert.equal(await page.locator("#position").textContent(), "1 / 4");
      await page.locator("#clipLink").click();
      await page.waitForFunction(() => document.getElementById("seed").value === "8030921");
      const audit = await page.evaluate(() => {
        let checked = 0,
          bad = 0;
        const el = document.createElement("div");
        for (let i = 0; i < 3600; i++) {
          for (const mask of [false, true]) {
            const n = mask ? i : Math.floor(i / 3),
              perFile = mask ? 300 : 100;
            for (const view of [0, 1]) {
              el.innerHTML = sheet(i, view, mask);
              const style = el.firstChild.style;
              const x = Math.round(parseFloat(style.backgroundPositionX) * 0.39);
              const y = Math.round((parseFloat(style.backgroundPositionY) * (perFile / 10 - 1)) / 100);
              const file = +style.backgroundImage.match(/-(\d+)\.png/)[1];
              const tile = file * perFile + y * 10 + Math.floor(x / 4);
              if (tile !== n || x % 4 !== view) bad++;
              checked++;
            }
          }
        }
        return [checked, bad];
      });
      assert.deepEqual(audit, [14400, 0]);
      console.log(width, "checked tiles", audit);

      await page.locator("#chips button").nth(2).click();
      assert.match(page.url(), /8030921-2$/);
      await page.locator("#filter").selectOption("losses");
      assert.match(await page.locator("#position").textContent(), /1 \/ 4/);
      await page.locator("#next").click();
      assert.match(await page.locator("#position").textContent(), /2 \/ 4/);
      await page.locator("#prev").click();
      await page.locator("#filter").selectOption("retained");
      assert.equal(await page.locator("#next").isDisabled(), true);
      await page.locator("#seed").fill("8031197");
      await page.locator("#lookup button").click();
      assert.match(page.url(), /8031197/);
      await page.locator("[data-step='31']").click();
      assert.equal(await page.locator("#scrub").inputValue(), "31");
      await page.locator("#play").click();
      await page.waitForFunction(() => +document.getElementById("scrub").value > 34);
      await page.locator("#play").click();
      await page.locator("[data-step='106']").click();
      for (const [cut, rate, n] of [
        [0, "94.00%", "0"],
        [4097, "99.39%", "3,600"],
        [55, "99.19%", "497"],
      ]) {
        await page.locator('[data-cut="' + cut + '"]').click();
        assert.equal(await page.locator("#rate").textContent(), rate);
        assert.equal(await page.locator("#calls").textContent(), n);
      }
      await page.evaluate(() => document.getElementById("budget").scrollIntoView());
      if (width === 1400) await screen("cost");
      await page.locator("#missionFilter").selectOption("loss");
      assert.match(await page.locator("#mCount").textContent(), /1 \/ 1/);
      await page.locator("#missionFilter").selectOption("gain");
      await page.locator("#mNext").click();
      await page.locator("[data-mode='retrieval']").click();
      assert.match(await page.locator("#fieldBody").textContent(), /2,911/);
      await page.locator("[data-mode='point']").click();
      assert.match(await page.locator("#fieldBody").textContent(), /1,432/);
      await check();
      const fourAudit = await page.evaluate(() => {
        const el = document.createElement("div");
        let count = 0,
          bad = 0;
        for (let i = 0; i < 2400; i++) {
          for (let k = 0; k < 4; k++) {
            el.innerHTML = fourSheet(i, k);
            const style = el.firstChild.style;
            const x = Math.round(parseFloat(style.backgroundPositionX) * 0.39);
            const y = Math.round(parseFloat(style.backgroundPositionY) * 0.09);
            const file = +style.backgroundImage.match(/-(\d+)\.png/)[1];
            if (file * 100 + y * 10 + Math.floor(x / 4) !== Math.floor(i / 4) || x % 4 !== k) bad++;
            count++;
          }
        }
        return [count, bad];
      });
      assert.deepEqual(fourAudit, [9600, 0]);
      await page.evaluate(() => document.getElementById("four").scrollIntoView());
      await page.waitForFunction(() => document.querySelector("#fViews .selected") !== null);
      assert.match(await page.locator("#fRows").textContent(), /146.1 mm/);
      if ([390, 1400, 320, 1024].includes(width)) await screen("four");
      for (const [mode, total] of [
        ["wins", "65"],
        ["fail", "15"],
        ["wrong", "1"],
        ["third", "206"],
        ["sweep", "1"],
        ["all", "2,400"],
      ]) {
        await page.locator("#fFilter").selectOption(mode);
        assert.equal(await page.locator("#fCount").textContent(), "1 / " + total);
        assert.equal(await page.locator("#fNext").isDisabled(), total === "1");
      }
      await page.locator('a[href="#four-fail"]').click();
      await page.waitForFunction(() => document.getElementById("fFilter").value === "fail");
      assert.equal(await page.locator("#fCount").textContent(), "1 / 15");
      await page.locator("#fFilter").selectOption("all");
      await page.locator("#fNext").click();
      assert.match(page.url(), /#four-8080000-1$/);
      await page.locator("#fPrev").click();
      assert.match(page.url(), /#four-8080000-0$/);
      await page.locator("#fChips button").nth(3).click();
      assert.match(page.url(), /#four-8080000-3$/);
      for (const [v, winner] of [
        [0, "置信度门槛"],
        [30, "只看单帧"],
        [40, "只看单帧"],
      ]) {
        await page.locator('[data-price="' + v + '"]').click();
        assert.equal(await page.locator("#rankCost .best span").textContent(), winner);
      }
      await page.evaluate(() => document.getElementById("transfer").scrollIntoView());
      if ([390, 1400].includes(width)) await screen("transfer");

      await check();
      if (widths.indexOf(width) === 0) {
        for (const k of ["rescue", "color", "loss", "sequence", "third", "four"]) {
          await page.locator('[data-key="' + k + '"]').click();
          await page.waitForFunction(() => document.getElementById("movie").readyState >= 1);
          const result = await page.locator("#movie").evaluate(async (v) => {
            await v.play();
            await new Promise((r) => v.addEventListener("timeupdate", r, { once: true }));
            v.pause();
            return [v.currentTime, v.videoWidth, v.duration];
          });
          console.log(k, result);
          assert(result[0] > 0 && result[1] === 1280);
          await page.locator("#clipLink").click();
          if (k === "sequence" || k === "third") assert.match(page.url(), /#chain-/);
          else if (k === "four") assert.match(page.url(), /#four-/);
          else assert.match(page.url(), /#case-/);
        }
      }
      console.log(width, "OK", errors);
      assert.equal(errors.length, 0);
      await page.close();
    }
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
