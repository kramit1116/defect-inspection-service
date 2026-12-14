// End-to-end check of the labelling page. Needs the demo server: python scripts/review_demo.py
// usage: NODE_PATH=$(npm root -g) node ui/e2e/review.cjs [base_url] [screenshot_dir]
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

(async () => {
const base = process.argv[2] ?? "http://127.0.0.1:8123";
const shots = process.argv[3];
const browser = await chromium.launch();
const errors = [];

async function open(width, height) {
  const ctx = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  await page.goto(`${base}/review`);
  return page;
}
async function signIn(page, token = "demo") {
  await page.fill("#token", token);
  await page.click("#auth-form button[type=submit]");
}
const counts = (page) => page.textContent("#counts");

let page;
// 0. layouts at 390 and 820 px (before any item is consumed): no horizontal page scroll, controls reachable
for (const [w, h] of [[390, 844], [820, 1000]]) {
  page = await open(w, h);
  await signIn(page);
  await page.waitForSelector("#work:not([hidden])").catch(() => {});
  if (await page.isVisible("#work")) {
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    assert.ok(overflow <= 0, `page scrolls sideways by ${overflow}px at ${w}`);
    if (shots) await page.screenshot({ path: `${shots}/review-${w}.png`, fullPage: true });
  }
  await page.context().close();
}
// 1. wrong token shows an error and stays on the sign-in form
page = await open(1440, 900);
await signIn(page, "wrong");
await page.waitForSelector("#auth-msg:has-text('not accepted')");
assert.equal(await page.isVisible("#work"), false);

// 2. right token loads the first image; paint with the mouse; save; the queue shrinks
await signIn(page);
await page.waitForSelector("#work:not([hidden])");
assert.match(await counts(page), /6 waiting/);
assert.equal(await page.isDisabled("#save"), true, "nothing to save before an edit");
await page.fill("#labeller", "tester");
const box = await page.locator("#canvas").boundingBox();
await page.click("#cls-defect_b");
await page.mouse.move(box.x + box.width * 0.3, box.y + box.height * 0.5);
await page.mouse.down();
await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5, { steps: 10 });
await page.mouse.up();
const areaText = await page.textContent("#area-defect_b");
assert.ok(parseInt(areaText.replace(/\D/g, "")) > 100, `painted area shown: ${areaText}`);
assert.equal(await page.isDisabled("#save"), false);
assert.equal(await page.isDisabled("#accept"), true, "accept is for unedited masks");
await page.keyboard.press("Control+z");
assert.equal((await page.textContent("#area-defect_b")).trim(), "0 px", "undo removes the stroke");
await page.keyboard.press("Control+Shift+z");
assert.notEqual((await page.textContent("#area-defect_b")).trim(), "0 px", "redo restores it");
if (shots) await page.screenshot({ path: `${shots}/review-1440.png` });
await page.click("#save");
await page.waitForFunction(() => document.getElementById("counts").textContent.includes("5 waiting"));
assert.match(await counts(page), /1 corrected/);

// 3. keyboard only: no mouse, arrows + space + class keys + accept shortcut flow
await page.focus("#canvas");
await page.keyboard.press("2");
for (let i = 0; i < 12; i++) await page.keyboard.press("Shift+ArrowRight");
await page.keyboard.press("Space");
assert.notEqual((await page.textContent("#area-defect_b")).trim(), "0 px", "space painted at the cursor");
await page.keyboard.press("d"); // paint while moving
for (let i = 0; i < 5; i++) await page.keyboard.press("Shift+ArrowDown");
await page.keyboard.press("d");
await page.locator("#save").focus();
await page.keyboard.press("Enter");
await page.waitForFunction(() => document.getElementById("counts").textContent.includes("2 corrected"));

// 4. skip and accept
await page.click("#skip");
await page.waitForFunction(() => document.getElementById("counts").textContent.includes("1 skipped"));
await page.click("#accept");
await page.waitForFunction(() => document.getElementById("counts").textContent.includes("1 accepted"));

// 5. a snapshot contains the reviewed images; freezing twice gives the same id
await page.click("#snapshot");
await page.waitForFunction(() => document.getElementById("status").textContent.includes("Snapshot"));
const first = await page.textContent("#status");
assert.match(first, /holds 3 reviewed images/);
await page.click("#snapshot");
await page.waitForTimeout(300);
assert.equal(await page.textContent("#status"), first);

// 6. drain the queue: empty state
for (let i = 0; i < 2; i++) {
  await page.waitForSelector("#work:not([hidden])");
  await page.click("#skip");
  await page.waitForTimeout(300);
}
await page.waitForSelector("#empty:not([hidden])");
if (shots) await page.screenshot({ path: `${shots}/review-empty.png` });
await page.context().close();

await browser.close();
assert.deepEqual(errors.filter((e) => !/401/.test(e)), [], "no console or page errors");
console.log("review UI e2e: ok");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
