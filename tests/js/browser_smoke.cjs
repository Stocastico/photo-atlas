// Real-browser smoke test for the web UI (Chromium via Playwright).
//
// Usage: node browser_smoke.cjs <base-url>
// Loads the page against a live server, then asserts there are no console errors /
// uncaught exceptions / failed or 4xx-5xx requests while it: renders the grid,
// visits every tab, filters via the sidebar, searches, and opens + closes the
// lightbox. Prints "<n> passed, <m> failed" like the Node harnesses.
const { chromium } = require("playwright");

const base = process.argv[2];
let passed = 0, failed = 0;
const ok = (cond, msg) => {
  if (cond) passed++; else { failed++; console.log("FAIL:", msg); }
};

(async () => {
  const browser = await chromium.launch({ args: ["--no-sandbox"] });
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const problems = [];
  page.on("console", (m) => { if (m.type() === "error") problems.push("console: " + m.text()); });
  page.on("pageerror", (e) => problems.push("pageerror: " + e.message));
  page.on("requestfailed", (r) => problems.push("requestfailed: " + r.url()));
  page.on("response", (r) => { if (r.status() >= 400) problems.push(`${r.status()}: ${r.url()}`); });

  await page.goto(base, { waitUntil: "networkidle" });
  await page.waitForSelector("#grid .card", { timeout: 10000 });
  ok((await page.locator("#grid .card").count()) > 0, "grid renders photo cards");
  // Justified rows: tiles in one row share a top and the row fills the grid width.
  const geo = await page.evaluate(() => {
    const g = document.querySelector("#grid").getBoundingClientRect();
    const rects = [...document.querySelectorAll("#grid .card")].map((c) => c.getBoundingClientRect());
    const top = rects[0].top;
    const row = rects.filter((r) => Math.abs(r.top - top) < 1);
    return { n: row.length, right: Math.max(...row.map((r) => r.right)) - g.left, width: g.width,
      headers: document.querySelectorAll("#grid .group-header").length };
  });
  ok(geo.n >= 1 && (geo.n === 1 || Math.abs(geo.right - geo.width) < 2), "first row is justified to the grid width");
  ok(geo.headers >= 1, "month group headers are shown by default");
  // Switching to no grouping removes headers without refetching.
  await page.selectOption("#group-by", "none");
  await page.waitForTimeout(150);
  ok((await page.locator("#grid .group-header").count()) === 0, "no grouping -> no headers");
  await page.selectOption("#group-by", "month");
  // Hover checkbox starts a selection and reveals the bar; Clear ends it.
  const first = page.locator("#grid .card").first();
  await first.hover();
  await first.locator(".select-check").click();
  ok(!(await page.locator("#selection-bar").isHidden()), "ticking a checkbox shows the selection bar");
  await page.click("#select-clear");
  ok(await page.locator("#selection-bar").isHidden(), "clearing hides the selection bar");
  ok(/\d/.test(await page.textContent("#result-count")), "result count is shown");

  // Every tab shows its own panel (and hides the photos panel).
  for (const view of ["memories", "trips", "duplicates", "map", "people", "clusters", "photos"]) {
    await page.click(`.tab[data-view="${view}"]`);
    await page.waitForTimeout(400);
    ok(await page.isVisible(`#view-${view}`), `tab ${view}: panel visible`);
    ok((await page.getAttribute(`#tab-${view}`, "aria-selected")) === "true", `tab ${view}: selected`);
    if (view === "map") ok((await page.locator("#map .leaflet-container, #map.leaflet-container").count()) > 0, "map initialises leaflet");
  }

  // "Auto-tag faces from my names": reports an outcome (the demo has no confirmed faces yet).
  await page.click('.tab[data-view="clusters"]');
  await page.waitForSelector("#recognize-btn");
  await page.click("#recognize-btn");
  await page.waitForFunction(
    () => /Name a few people first|Tagged/.test(document.querySelector("#recognize-status").textContent),
    null, { timeout: 5000 });
  await page.waitForFunction(() => !document.querySelector("#recognize-btn").disabled, null, { timeout: 5000 })
    .catch(() => {});
  ok(!(await page.isDisabled("#recognize-btn")), "auto-tag button is re-enabled afterwards");
  // Quick review: opens an overlay (the demo has unnamed groups), N focuses the name box, Esc closes.
  if ((await page.locator("#clusters .cluster-card").count()) > 0) {
    await page.click("#quick-review-btn");
    await page.waitForSelector("#qr:not([hidden]) .qr-card", { timeout: 5000 });
    await page.keyboard.press("n");
    ok(await page.evaluate(() => document.activeElement && document.activeElement.id === "qr-name"),
      "quick review: N focuses the new-person box");
    // Name the first group, then undo it: the same group comes back.
    const before = await page.locator("#qr .qr-progress").first().innerText();
    await page.fill("#qr-name", "Zed");
    await page.keyboard.press("Enter");
    await page.waitForFunction((b) => !document.querySelector("#qr .qr-progress")
      || document.querySelector("#qr .qr-progress").innerText !== b || document.querySelector("#qr").hidden,
      before, { timeout: 5000 });
    await page.keyboard.press("z");
    await page.waitForFunction((b) => document.querySelector("#qr:not([hidden]) .qr-progress")
      && document.querySelector("#qr .qr-progress").innerText === b, before, { timeout: 5000 });
    ok(true, "quick review: Z undoes the last naming");
    await page.keyboard.press("Escape"); // closes the overlay
    await page.waitForSelector("#qr", { state: "hidden", timeout: 3000 });
    ok(true, "quick review closes with Esc");
  }
  await page.click('.tab[data-view="photos"]');
  await page.waitForTimeout(300);

  // Sidebar filter -> URL state + fewer-or-equal results; clear restores.
  await page.waitForSelector("#sidebar .chip", { timeout: 5000 });
  await page.locator("#sidebar .chip").first().click();
  await page.waitForTimeout(500);
  ok(new URL(page.url()).search.length > 1, "filter is reflected in the URL");
  ok((await page.locator("#active-filters .pill, #active-filters [class*=pill]").count()) > 0, "active-filter pill shown");

  // Search box.
  await page.fill("#search", "zzzz-no-such-photo");
  await page.waitForTimeout(900);
  ok(new URL(page.url()).searchParams.get("q") === "zzzz-no-such-photo", "search term in URL");
  await page.fill("#search", "");
  await page.waitForTimeout(900);

  // Lightbox open / close.
  await page.goto(base, { waitUntil: "networkidle" });
  await page.waitForSelector("#grid .card");
  await page.locator("#grid .card").first().click();
  await page.waitForSelector("#lightbox.open", { timeout: 5000 });
  ok(true, "lightbox opens");
  await page.waitForTimeout(500);
  await page.keyboard.press("Escape");
  await page.waitForTimeout(300);
  ok((await page.locator("#lightbox.open").count()) === 0, "Escape closes lightbox");

  // Face boxes: one overlay box per listed face, revealed on hover of the image.
  await page.goto(base + "?people=1", { waitUntil: "networkidle" });
  await page.waitForSelector("#grid .card");
  await page.locator("#grid .card").first().click();
  await page.waitForSelector("#lb-faces .face-item", { timeout: 5000 });
  await page.waitForSelector("#lb-boxes .fbox", { state: "attached", timeout: 5000 });
  const nItems = await page.locator("#lb-faces .face-item").count();
  ok((await page.locator("#lb-boxes .fbox").count()) === nItems, "one face box per listed face");
  // Observe the actual CSS transition rather than sampling its first frame.
  const waitForBoxes = visible => page.waitForFunction(expected => {
    const boxes = [...document.querySelectorAll("#lb-boxes .fbox")];
    return boxes.length && boxes.every(box =>
      Number(getComputedStyle(box).opacity) === (expected ? 1 : 0));
  }, visible, { timeout: 5000 });
  await page.hover(".lb-img");
  await waitForBoxes(true);
  ok(await page.locator(".lb-img:hover").count() === 1, "face boxes appear on hover");
  // Check that the hover state has actually ended before testing the shortcut.
  await page.mouse.move(5, 5);
  await waitForBoxes(false);
  await page.keyboard.press("b");
  await waitForBoxes(true);
  ok(await page.locator(".boxes-always .fbox").count() === nItems, "B pins face boxes on");
  ok((await page.getAttribute("#lb-boxes-toggle", "aria-pressed")) === "true", "boxes toggle reflects state");
  await page.keyboard.press("b");
  await page.keyboard.press("Escape");
  await page.waitForTimeout(200);

  for (const width of [360, 390, 768, 1280]) {
    await page.setViewportSize({ width, height: 844 });
    await page.evaluate(() => new Promise(requestAnimationFrame));
    ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      "no horizontal page overflow at " + width);
  }
  // Exercise translated controls against real photos with a deterministic burst.
  await page.evaluate(() => localStorage.setItem("pa.language", "it"));
  await page.goto(base, { waitUntil: "networkidle" });
  ok(await page.textContent("#tab-photos") === "Foto", "Italian gallery controls");
  const pair = (await (await page.request.get(base + "/api/photos?limit=2")).json()).photos;
  await page.route("**/api/duplicates?*", route => route.fulfill({ json: {
    groups: [{ photos: pair, count: 2, cover_id: pair[0].id }], redundant: 1
  }}));
  await page.click("#tab-duplicates");
  await page.waitForSelector(".dup-group");
  ok(await page.locator(".dup-group input:checked").count() === 0, "no automatic removals");
  await page.getByRole("button", { name: "Confronta" }).click();
  await page.waitForFunction(() => [...document.querySelectorAll(".comparison img")]
    .filter(img => img.naturalWidth > 0).length === 2);
  ok(await page.locator(".comparison select").count() === 2, "compare two large previews");
  await page.keyboard.press("Escape");
  await page.waitForSelector(".comparison", { state: "detached" });

  ok(problems.length === 0, "no console/page/request errors: " + JSON.stringify(problems.slice(0, 8)));
  await browser.close();
  console.log(`${passed} passed, ${failed} failed`);
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.log("CRASH", e); console.log(`${passed} passed, ${failed + 1} failed`); process.exit(1); });
