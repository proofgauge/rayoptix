// Run this against a local Studio with Playwright installed for testing.
const assert = require("node:assert/strict");
const { chromium, firefox, webkit } = require("playwright");

async function save(page, id, filename) {
  const [file] = await Promise.all([
    page.waitForEvent("download"),
    page.locator(id).click()
  ]);
  assert.equal(file.suggestedFilename(), filename);
  const chunks = [];
  for await (const chunk of await file.createReadStream()) chunks.push(chunk);
  return Buffer.concat(chunks);
}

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
    page.setDefaultTimeout(60000);
    const ready = () => page.waitForFunction(() => {
      const image = document.querySelector("#img");
      return !image.hidden && image.complete && image.naturalWidth === 960 &&
        image.naturalHeight === 540 && document.querySelector("#dlPng").hasAttribute("href") &&
        document.querySelector("#dlJson").hasAttribute("href");
    });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await page.goto(root.href, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => [...document.images].some(i => i.complete && i.naturalWidth > 0));
    await ready();
    assert.equal(await page.locator("#rays").inputValue(), "7");
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({ width, height: 760 });
      await page.waitForFunction(w => innerWidth === w, width);
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const view = await page.evaluate(() => {
        const fields = [...document.querySelectorAll("input:not([type=hidden]),textarea,select")];
        const missing = fields.filter(el => {
          const named = [...el.labels].some(label =>
            label.control === el && label.textContent.trim() !== "");
          return !named && !el.getAttribute("aria-label")?.trim();
        });
        const controls = [...fields, ...document.querySelectorAll("button, a[href]")];
        const outside = controls.filter(el => {
          const r = el.getBoundingClientRect();
          return r.width > 0 && (r.left < -2 || r.right > innerWidth + 2);
        });
        return {
          pageWidth: document.documentElement.scrollWidth,
          preview: Math.max(...[...document.images].map(i => i.clientWidth)),
          count: fields.length,
          unlabeled: missing.map(el => el.id),
          outside: outside.map(el => el.id || el.textContent.trim()),
        };
      });
      assert.ok(view.count > 0);
      assert.deepEqual(view.unlabeled, [], "Fields need an accessible name");
      assert.deepEqual(view.outside, [], "Controls must fit at " + width + " px");
      assert.equal(view.pageWidth, width);
      assert.ok(view.preview >= Math.min(200, width * 0.6), JSON.stringify(view));
      if (width <= 800) {
        assert.ok(view.preview >= width - 30, JSON.stringify(view));
        const navigation = page.getByRole("navigation");
        await navigation.getByText("Preview", { exact: true }).click();
        await page.waitForFunction(() => {
          const image = document.getElementById("img").getBoundingClientRect();
          return image.y >= 45 && image.y < innerHeight;
        });
        await navigation.getByText("Settings", { exact: true }).click();
        await page.waitForFunction(() => {
          const box = document.getElementById("panel").getBoundingClientRect();
          return box.top >= 45 && box.top < innerHeight;
        });
      }
    }
    await page.route("**/api/render?**", route => route.abort(), { times: 1 });
    await page.locator("#angle").press("ArrowRight");
    await page.getByText("Preview unavailable.").waitFor();
    assert.equal(await page.locator("#img").getAttribute("src"), null);
    assert.equal(await page.locator("#dlPng").getAttribute("href"), null);
    assert.equal(await page.locator("#dlJson").getAttribute("href"), null);
    await page.getByRole("button", { name: "Retry preview" }).click();
    await page.waitForFunction(() => document.querySelector("#img").naturalWidth > 0);
    assert.equal(await page.locator("#angle").inputValue(), "0.5");
    await ready();

    // Hold the next edit until a newer diagram and trace are both ready.
    let release;
    const hold = new Promise(resolve => { release = resolve; });
    const atAngle = angle => response => {
      const url = new URL(response.url());
      return url.pathname === "/api/render" && url.searchParams.get("angle") === angle;
    };
    await page.route("**/api/render?**", async route => {
      await hold;
      await route.fulfill({status: 400, json: {error: "Old response"}});
    }, {times: 1});
    const delayed = page.waitForRequest(atAngle("1"));
    await page.locator("#angle").press("ArrowRight");
    await delayed;
    const reply = page.waitForResponse(atAngle("4"));
    await page.evaluate(() => {
      for (const [key, value] of [["angle", "4"], ["rays", "1"], ["width", "1.2"]]) {
        const control = document.getElementById(key);
        control.value = value;
        control.dispatchEvent(new Event("input", {bubbles: true}));
      }
      if (document.querySelector("#dlPng[href], #dlJson[href], #img[src]")) {
        throw Error("An old export is still available during editing");
      }
    });
    const rendered = await (await reply).json();
    await ready();
    const old = page.waitForResponse(atAngle("1"));
    release();
    await (await old).finished();
    await page.evaluate(() => new Promise(resolve =>
      requestAnimationFrame(() => requestAnimationFrame(resolve))));
    assert.ok((await page.locator("#hud").textContent()).includes("5.27°"));
    const png = await save(page, "#dlPng", "newton-prism.png");
    assert.ok(png.equals(Buffer.from(rendered.image, "base64")), "PNG differs from the preview");
    const report = JSON.parse(await save(page, "#dlJson", "newton-prism-trace.json"));
    assert.deepEqual(report, rendered.trace);
    assert.equal(report.settings.angle_offset_deg, 4);
    assert.equal(report.settings.width_scale, 1.2);
    assert.equal(report.settings.rays_per_source, 1);
    assert.ok(Math.abs(report.measurements.fan_450_650_deg - 5.268287) < 0.000001);

    await page.locator("#reset").click();
    await ready();
    assert.equal(await page.locator("#angle").inputValue(), "0");
    assert.equal(await page.locator("#width").inputValue(), "1");
    assert.equal(await page.locator("#rays").inputValue(), "7");
    assert.deepEqual(errors, []);
    console.log(engine + " passed at eight widths with retry, stale response, PNG and JSON checks");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
