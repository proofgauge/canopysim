// Run against an already started local Studio. Playwright is a test-only dependency.
const assert = require("node:assert/strict");
const { chromium, firefox, webkit } = require("playwright");

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const type = { chromium, firefox, webkit }[engine];
  assert.ok([chromium, firefox, webkit].includes(type), "Unsupported STUDIO_BROWSER");
  const browser = await type.launch(type === chromium ? { executablePath: process.env.CHROMIUM_PATH } : {});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    // Firefox may intercept metadata before navigation has committed.
    // Keep the first frame on hold until the new page has its real controls.
    let allowMetadata;
    const controlsSet = new Promise(resolve => { allowMetadata = resolve; });
    await page.route(root.origin + "/api/meta", async route => {
      await controlsSet;
      await route.continue();
    }, {times: 1});
    // Hold the second automatic frame until after the user pauses.
    let next;
    let frames = 0;
    let release;
    const second = new Promise(resolve => { release = resolve; });
    await page.route(root.origin + "/api/frame.png?*", async route => {
      frames++;
      if (frames === 2) {
        next = route;
        release();
      } else if (frames === 3) {
        await route.fulfill({ status: 503, body: "preview unavailable" });
      } else {
        await route.continue();
      }
    });
    await page.goto(root.href, {waitUntil:"domcontentloaded"});
    try {
      // Use a small real tree for playback tests, independent of CPU speed.
      await page.evaluate(() => {
        document.querySelector("#depthPreset").checked = false;
        document.querySelector("#depth").value = "2";
        document.querySelector("#density").value = "0.25";
        document.querySelector("#size").value = "720x1280";
      });
    } finally {
      allowMetadata();
    }
    await page.waitForLoadState("networkidle", {timeout:12000}).catch(() => {});
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({width, height: 800});
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const layout = await page.evaluate(() => {
        const controls = Array.from(document.querySelectorAll("button,select,input,textarea"))
          .filter(item => item.offsetWidth && item.offsetHeight);
        return {
          page: document.documentElement.scrollWidth,
          count: controls.length,
          outside: controls.filter(item => {
            const box = item.getBoundingClientRect();
            return box.left < -1 || box.right > window.innerWidth + 1;
          }).map(item => item.id || item.textContent.trim().slice(0, 40))
        };
      });
      assert.ok(layout.count > 0, "No controls rendered");
      assert.equal(layout.page, width, "Unexpected horizontal page scroll at " + width);
      assert.deepEqual(layout.outside, [], "Offscreen controls at " + width);
    }
    const unlabelled = await page.locator("input,select,textarea").evaluateAll(fields =>
      fields.filter(field => field.type !== "hidden" && !field.labels?.length &&
        !field.getAttribute("aria-label") && !field.getAttribute("aria-labelledby"))
        .map(field => field.id || field.tagName));
    assert.deepEqual(unlabelled, [], "Missing label");
    await Promise.race([second, page.waitForSelector("#notice:not(:empty)").then(() => {
      throw new Error("Studio failed to produce the second preview");
    })]);
    await page.locator("#play").click();
    const png = page.locator('[data-export="png"]');
    assert.equal(await page.inputValue("#position"), "1");
    assert.equal(await png.isEnabled(), true);
    const late = page.waitForResponse(r => r.url() === next.request().url());
    await next.fulfill({ status: 503, body: "late failure" });
    await (await late).finished();
    const seek = value => page.locator("#position").evaluate((slider, value) => {
      slider.value = value;
      slider.dispatchEvent(new Event("input", { bubbles: true }));
      return document.querySelectorAll("[data-export]:enabled").length;
    }, value);
    assert.equal(await seek(13), 0);
    await page.waitForFunction(() => document.querySelector("#notice").textContent.includes("Preview failed"));
    assert.equal(await png.isDisabled(), true);
    assert.equal(await page.locator("#preview").getAttribute("src"), null);
    await page.locator("#still").click();
    await page.waitForFunction(() => document.querySelector("#preview").naturalWidth > 0 &&
      !document.querySelector('[data-export="png"]').disabled);
    assert.equal(await page.inputValue("#position"), "13");
    const save = page.waitForRequest(r => r.url().includes("/api/export.png?"));
    const download = page.waitForEvent("download");
    await png.click();
    const query = new URL((await save).url()).searchParams;
    assert.equal(Number(query.get("u")), 12 / 48);
    assert.equal(query.get("fps"), "12");
    assert.ok(!query.has("pw"));
    assert.equal(query.get("depth"), "2");
    assert.equal(query.get("density"), "0.25");
    assert.equal(query.get("w"), "720");
    assert.equal(query.get("h"), "1280");
    const file = await download;
    assert.equal(await file.failure(), null);
    const data = await require("node:fs/promises").readFile(await file.path());
    assert.equal(data.subarray(1, 4).toString(), "PNG");
    assert.equal(data.readUInt32BE(16), Number(query.get("w")));
    assert.equal(data.readUInt32BE(20), Number(query.get("h")));
    assert.deepEqual(errors, []);
    const schemes = await page.locator("select").evaluateAll(fields =>
      fields.map(field => getComputedStyle(field).colorScheme));
    assert.ok(schemes.length > 0, "Expected a native menu");
    assert.ok(schemes.every(s => s.split(" ").includes("dark")),
      "Use a dark native menu background with the light Studio text");
    console.log("Studio passed at eight widths");
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
