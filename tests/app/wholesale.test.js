// Deal analyzer (Olympus Acquisition) tests. Run: node --test tests/app
// Needs Node 18+, python3 and Playwright's Chromium (npm i playwright && npx playwright install chromium).
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {build, serve, launch, phone, lookUp, saved, sale, S, ADDR} = require('./harness');

let dir, server, url, browser;
test.before(async () => { dir = build({SUPABASE_URL: 'https://test.supabase.co', SUPABASE_ANON_KEY: 'eyJtest'}); ({srv: server, url} = await serve(dir)); browser = await launch(); });
test.after(async () => { await browser.close(); server.close(); fs.rmSync(dir, {recursive: true, force: true}); });

const LAKEBOW = {formattedAddress: '433 Lakebow Ct, Lexington, KY 40515', bedrooms: 3, bathrooms: 2, squareFootage: 1704, yearBuilt: 1994, ...S};
const AREA = () => [
  sale('258 S Eagle Creek Dr', 3, 2, 1664, 301000, 60, 0.004), sale('3013 Dale Hollow Dr', 3, 2, 1629, 318000, 120, 0.0065),
  sale('3228 Shoal Lake Dr', 3, 2, 1769, 342000, 150, 0.009), sale('333 Squires Rd', 3, 2, 1757, 329000, 200, 0.001),
  sale('1 Cheap Transfer', 3, 2, 1700, 10, 30, 0.002),      // a $10 deed transfer: not a sale
  sale('9 Old Sale', 3, 2, 1700, 250000, 900, 0.002),        // older than 2 years
  sale('5 Far Away Ln', 3, 2, 1700, 500000, 40, 0.03),       // about 2 miles away
];

test('a lookup uses recorded sales only: 2 requests, real sale prices, junk filtered', async () => {
  const p = await phone(browser, url, {store: {rcKey: 'k'}, rentcast: {houses: {lakebow: LAKEBOW}, sales: () => [...AREA(), LAKEBOW]}});
  await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
  assert.equal(p.calls.length, 2, 'one request for the house, one for the sales around it');
  assert.match(p.calls[1], /saleDateRange=730/);
  const x = await saved(p);
  assert.deepEqual([x.beds, x.baths, x.sqft], [3, 2, 1704], 'beds, baths and size come from the public record');
  const names = x.comps.map(c => c.a.split(',')[0]);
  assert.ok(!names.includes('1 Cheap Transfer') && !names.includes('9 Old Sale'), 'deed transfers and old sales are dropped');
  assert.ok(x.comps.every(c => c.st === 'Sold'), 'every comp is a recorded sale');
  const text = await p.textContent('#whComps');
  assert.match(text, /Sold /); assert.doesNotMatch(text, /Off market/);
  assert.deepEqual(p.errors, []);
  await p.context().close();
});

test('a 1-mile search first; 3 miles only when fewer than 3 similar homes sold nearby', async () => {
  const p = await phone(browser, url, {store: {rcKey: 'k'}, rentcast: {houses: {lakebow: LAKEBOW}, sales: n => n === 1 ? [sale('1 Big House Rd', 5, 4, 4200, 900000, 60, 0.002)] : AREA()}});
  await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
  assert.equal(p.calls.length, 3, 'house, 1-mile search, then the wider search');
  assert.match(p.calls[1], /radius=1&/); assert.match(p.calls[2], /radius=3&/);
  assert.ok((await saved(p)).comps.some(c => /Squires/.test(c.a)), 'comps come from the wider search');
  await p.context().close();
});

test('a misspelled address stops after 1 request and fills nothing', async () => {
  const p = await phone(browser, url, {store: {rcKey: 'k'}, rentcast: {houses: {lakebowl: {...LAKEBOW, formattedAddress: '3151 Raven Creek Dr, Lexington, KY 40515'}}}});
  await lookUp(p, '433 Lakebowl Ct, Lexington, KY 40515');
  assert.equal(p.calls.length, 1);
  assert.match(await p.textContent('#whComps'), /couldn't find/);
  assert.equal((await saved(p)).sqft, 0);
  await p.context().close();
});

test("a new address never keeps the last house's comps or size", async () => {
  const p = await phone(browser, url, {store: {rcKey: 'k'}, rentcast: {houses: {lakebow: LAKEBOW, oak: {...LAKEBOW, formattedAddress: '5 Oak Ave, Lexington, KY 40515', bedrooms: 4, squareFootage: 2400}}, sales: n => n === 1 ? AREA() : [sale('10 Beta St', 4, 2, 2380, 420000, 50, 0.002)]}});
  await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
  await lookUp(p, '9 Nowhere Rd, Lexington, KY 40515');       // RentCast has no record
  let x = await saved(p);
  assert.equal(x.comps.length, 0, 'no comps borrowed from the last house'); assert.equal(x.sqft, 0);
  await lookUp(p, '5 Oak Ave, Lexington, KY 40515');
  x = await saved(p);
  assert.deepEqual(x.comps.map(c => c.a.split(',')[0]), ['10 Beta St']); assert.equal(x.sqft, 2400);
  await p.fill(ADDR, '5 Oak Ave, Lexington, KY 40515-1234'); await p.waitForTimeout(200);
  assert.equal((await saved(p)).comps.length, 1, 'adding a zip+4 is the same house');
  await p.context().close();
});

test('comps: strict first, widened (and labelled) when too few, never off-market; 2 renovated confirm it', async () => {
  const area = [
    sale('1 Match Ct', 3, 2, 1700, 320000, 90, 0.002), sale('2 Match Ct', 3, 2, 1750, 330000, 150, 0.003),
    sale('3 Four Bed Rd', 4, 2, 1720, 360000, 60, 0.002),        // wrong bed count
    sale('4 Big Rd', 3, 2, 2300, 400000, 60, 0.002),             // 35% bigger
    sale('5 Old Rd', 3, 2, 1700, 300000, 500, 0.002),            // sold 16 months ago
    sale('6 Builder Ln', 3, 2, 1700, 55000, 40, 0.002),          // $32/sq ft: not a market price
  ];
  const p = await phone(browser, url, {store: {rcKey: 'k'}, rentcast: {houses: {lakebow: LAKEBOW}, sales: () => area}});
  await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
  await p.click('#whFinish'); await p.waitForTimeout(500);
  // only 2 strict comps, so the search widens (to 18 months here) and says so, instead of refusing
  assert.ok(await p.$('#whDash .wh-big'), 'always a number');
  assert.match(await p.textContent('#whBot'), /Widened search/);
  assert.match(await p.textContent('#whDash .wh-call'), /Offer up to|Make the offer|Negotiate|Pass/, 'always an offer-or-pass call');
  assert.match(await p.textContent('#whDash .wh-call'), /widened search/, 'with the widening named in the call');
  const comps = await p.textContent('#whComps');
  for (const why of [/4 bd \(needs 3\)/, /size \(max ±20%\)/, /Not a market price/]) assert.match(comps, why);
  assert.doesNotMatch(await p.textContent('#whBot'), /Builder Ln|Four Bed|Big Rd/, 'wrong beds, far off size and non-market prices are never used');
  // the report lists the sales that pass, with Renovated / Dated right there
  for (const n of [1, 2]) { await p.click(`#whBot li:has-text("${n} Match Ct") [data-v="r"]`); await p.waitForTimeout(300); }
  assert.match(await p.textContent('#whDash'), /Confirmed/);
  assert.match(await p.textContent('#whDash .wh-call'), /The call/, 'every report ends in a call: offer, negotiate or pass');
  const arv = Number((await p.textContent('#whDash .wh-big')).replace(/\D/g, ''));
  assert.ok(arv > 310000 && arv < 345000, `ARV ${arv} comes from the two renovated matches`);
  assert.deepEqual(p.errors, []);
  await p.context().close();
});

test('the saved list never shows a leftover ARV; a new address starts clean', async () => {
  // an older save whose list said $193,000 although it had no comps of its own (a number left over from another house)
  const stale = {id: 'a1', name: '4620 Landing Dr', tab: 'wholesale', s: {arv: 193000, offer: 105100}, v: {addr: '4620 Landing Dr, Lexington, KY 40515', wArv: 193000, wArvOwn: 0, beds: 3, baths: 2.5, sqft: 1728}};
  const p = await phone(browser, url, {store: {rcKey: 'k', reDeals: [stale]}, rentcast: {houses: {lakebow: LAKEBOW}, sales: () => AREA()}});
  assert.doesNotMatch(await p.textContent('#reDeals'), /193,000/, 'list numbers are recomputed with the current comp rules');
  await p.fill('#whForm [data-k="wArv"]', '1').catch(() => {});  // not shown unless "own ARV" is on
  await p.evaluate(() => { const el = document.querySelector('#whForm [data-k="wAsk"]'); if (el) { el.value = '250000'; el.dispatchEvent(new Event('input', {bubbles: true})); } });
  await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
  await p.fill(ADDR, '9 Other St, Lexington, KY 40515'); await p.waitForTimeout(300);
  const x = await saved(p);
  assert.deepEqual([x.wArv, x.wArvOwn, x.wAsk], [0, 0, 0], 'asking price and ARV belong to the last house, not the new one');
  assert.deepEqual(p.errors, []);
  await p.context().close();
});

test('the report maps the lead and its top 3 graded comps, with Map, Satellite and Terrain', async () => {
  const p = await phone(browser, url, {store: {rcKey: 'k'}, rentcast: {houses: {lakebow: LAKEBOW}, sales: () => AREA()}});
  await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
  await p.click('#whFinish'); await p.waitForTimeout(1200);
  assert.match(await p.textContent('#whMapBox'), /this house and its top 3 comps/);
  assert.equal(await p.$$eval('#whMapEl .mk-lead', l => l.length), 1, 'a pin for the house');
  assert.deepEqual(await p.$$eval('#whMapEl .mk:not(.mk-lead) b', l => l.map(b => b.textContent)), ['1', '2', '3'], 'three numbered comp pins');
  assert.deepEqual(await p.$$eval('#whMapBox [data-ml]', l => l.map(x => x.textContent.trim())), ['Map', 'Satellite', 'Terrain']);
  assert.ok(await p.$('#whMapEl .leaflet-control-zoom-in'), 'zoom buttons (and pinch to zoom)');
  await p.click('#whMapBox [data-ml="Satellite"]'); await p.waitForTimeout(200);
  assert.equal(await p.getAttribute('#whMapBox [data-ml="Satellite"]', 'aria-pressed'), 'true');
  assert.equal(await p.evaluate(() => localStorage.getItem('mapLayer')), 'Satellite', 'the chosen view is remembered');
  await p.click('#whMapEl .mk:not(.mk-lead)'); await p.waitForTimeout(300);
  assert.match(await p.textContent('#whMapEl .leaflet-popup-content'), /grade [ABCD] \(\d+\/100\)[\s\S]*Sold \$/);
  // a Renovated tag survives a reload
  await p.click('#whBot li:nth-child(1) [data-v="r"]'); await p.waitForTimeout(300);
  await p.reload(); await p.waitForTimeout(1200);
  await p.evaluate(() => { location.hash = '#realestate/wholesale'; }); await p.waitForTimeout(800);
  assert.equal(await p.$$eval('#whBot [data-v="r"][aria-pressed="true"]', l => l.length), 1, 'the Renovated tag is still there after a reload');
  assert.deepEqual(p.errors, []);
  await p.context().close();
});

test('the ARV beats plain $/sq ft on neighbourhoods where the true value is known', async () => {
  // truth: $40k + $110/sq ft + $4k a bed + $9k a bath, -0.4% a month back in time, ±5% noise
  const truth = (sf, bd, ba, age) => (40000 + 110 * sf + 4000 * bd + 9000 * ba) * (1 - .004 * age / 30.4);
  const errs = [], plain = [];
  for (const seed0 of [11, 37, 53, 79]) {
    let seed = seed0; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const recs = [];
    for (let i = 0; i < 400; i++) {  // a busy neighbourhood: enough sales for 3+ to pass the strict comp rules
      const bd = 2 + Math.floor(rnd() * 3), ba = 1 + Math.floor(rnd() * 3), sf = Math.round(900 + bd * 250 + ba * 150 + rnd() * 700), age = Math.floor(rnd() * 700);
      recs.push({...sale(`${100 + i} Test St`, bd, ba, sf, Math.round(truth(sf, bd, ba, age) * (1 + (rnd() - .5) * .1)), age, (rnd() - .5) * .03), longitude: S.longitude + (rnd() - .5) * .03});
    }
    const SB = 2 + Math.floor(rnd() * 3), SA = 1 + Math.floor(rnd() * 3), SF = Math.round(900 + SB * 250 + SA * 150 + rnd() * 700);
    const subj = {...LAKEBOW, bedrooms: SB, bathrooms: SA, squareFootage: SF};
    const p = await phone(browser, url, {store: {rcKey: 'k'}, rentcast: {houses: {lakebow: subj}, sales: () => recs}});
    await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
    await p.click('#whFinish'); await p.waitForTimeout(500);
    assert.ok(await p.$('#whDash .wh-big'), 'enough strict comps for an ARV: ' + (await p.textContent('#whDash')).slice(0, 160));
    const arv = Number((await p.textContent('#whDash .wh-big')).replace(/\D/g, ''));
    const x = await saved(p), used = x.comps.filter(c => c.sf);   // plain method: median $/sq ft of the same comps
    const pp = used.map(c => c.p / c.sf).sort((a, b) => a - b), med = pp[pp.length >> 1];
    const t = truth(SF, SB, SA, 0);
    errs.push(Math.abs(arv - t) / t); plain.push(Math.abs(med * SF - t) / t);
    assert.deepEqual(p.errors, []);
    await p.context().close();
  }
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  assert.ok(mean(errs) < 0.04, `average ARV miss ${(mean(errs) * 100).toFixed(1)}% should be under 4%`);
  assert.ok(Math.max(...errs) < 0.07, `worst ARV miss ${(Math.max(...errs) * 100).toFixed(1)}% should be under 7%`);
  assert.ok(mean(errs) <= mean(plain) + 0.005, 'adjusted ARV should be at least as good as plain $/sq ft');
});

test('opening a different property always shows its own comps', async () => {
  const lake = {addr: '433 Lakebow Ct, Lexington, KY 40515', beds: 3, baths: 2, sqft: 1704, compsFor: '433 Lakebow Ct, Lexington, KY 40515', autoFor: '433 lakebow ct, lexington, ky 40515',
    comps: [{a: '333 Squires Rd, Lexington, KY', p: 329000, bd: 3, ba: 2, sf: 1757, d: '2026-07-01', st: 'Sold', src: 'rc', mi: .08}]};
  // saved before the fixes: Lakebow's old listing comps stuck on Landing Dr
  const landing = {addr: '4620 Landing Dr, Lexington, KY 40515', beds: 3, baths: 2, sqft: 1704, autoFor: '4620 landing dr, lexington, ky 40515',
    comps: [{a: '333 Squires Rd, Lexington, KY', p: 335000, bd: 3, ba: 2, sf: 1757, d: '2026-07-01', st: 'Inactive', src: 'rc', mi: .08}]};
  const p = await phone(browser, url, {store: {rcKey: 'k', reInputs2: lake, reDeals: [{id: 'a', name: 'Lakebow', tab: 'wholesale', v: lake}, {id: 'b', name: 'Landing', tab: 'wholesale', v: landing}]},
    rentcast: {houses: {landing: {...LAKEBOW, formattedAddress: '4620 Landing Dr, Lexington, KY 40515', squareFootage: 1728, bathrooms: 2.5}}, sales: () => [sale('4600 Landing Dr', 3, 2.5, 1750, 360000, 120, 0.001), sale('1141 Ashford Ln', 3, 2.5, 1374, 288000, 240, 0.002), sale('4529 Cranbrook Ct', 3, 2, 1572, 325000, 240, 0.004)]}});
  assert.equal(p.calls.length, 0, 'Lakebow already has its own recorded sales: nothing to look up');
  await p.click('#reDeals li:nth-child(2) .dl-open'); await p.waitForTimeout(1200);
  let x = await saved(p);
  assert.equal(p.calls.length, 2, 'Landing Dr gets its own lookup');
  assert.equal(x.sqft, 1728);
  assert.deepEqual(x.comps.map(c => c.a.split(',')[0]).sort(), ['1141 Ashford Ln', '4529 Cranbrook Ct', '4600 Landing Dr']);
  await p.click('#reDeals li:nth-child(2) .dl-open'); await p.waitForTimeout(800);   // back to Lakebow (list is newest first)
  x = await saved(p);
  assert.match(x.addr, /Lakebow/); assert.deepEqual(x.comps.map(c => c.a.split(',')[0]), ['333 Squires Rd']);
  await p.click('#reDeals li:nth-child(2) .dl-open'); await p.waitForTimeout(800);   // and Landing again: saved, no new lookup
  assert.equal(p.calls.length, 2);
  assert.ok((await saved(p)).comps.some(c => /4600 Landing/.test(c.a)));
  assert.deepEqual(p.errors, []);
  await p.context().close();
});

test('analyze saves the house; it can be reopened and deleted', async () => {
  const p = await phone(browser, url, {store: {rcKey: 'k'}, rentcast: {houses: {lakebow: LAKEBOW, main: {...LAKEBOW, formattedAddress: '100 Main St, Lexington, KY 40515'}}, sales: () => AREA()}});
  await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
  await p.fill('#whForm [data-k="wAsk"]', '230000'); await p.click('#whFinish'); await p.waitForTimeout(400);
  await p.evaluate(() => { location.hash = '#realestate'; }); await p.waitForTimeout(300);
  await lookUp(p, '100 Main St, Lexington, KY 40515'); await p.click('#whFinish'); await p.waitForTimeout(400);
  await p.evaluate(() => { location.hash = '#realestate'; }); await p.waitForTimeout(300);
  const rows = await p.$$eval('#reDeals li b', l => l.map(b => b.textContent));
  assert.deepEqual(rows.map(r => r.split(',')[0]), ['100 Main St', '433 Lakebow Ct'], 'two separate houses, newest first');
  await p.click('#reDeals li:nth-child(2) .dl-open'); await p.waitForTimeout(400);
  assert.match(await p.inputValue(ADDR), /433 Lakebow/);
  assert.equal((await saved(p)).wAsk, 230000);
  await p.click('#reDeals li:nth-child(1) .dl-x'); await p.waitForTimeout(300);
  assert.equal(await p.$$eval('#reDeals li .dl-open', l => l.length), 1);
  await p.context().close();
});

test('cloud saves: sign in once with a password, houses and the RentCast key follow you, deletes too', async () => {
  const cloud = {rows: [], meta: {}};
  const signIn = async (p, pw = 'secret1') => { await p.fill('#clMail', 'me@example.com'); await p.fill('#clPass', pw); await p.click('#clIn'); await p.waitForTimeout(600); };
  const p1 = await phone(browser, url, {cloud, store: {rcKey: 'phoneOneRentcastKey123', reDeals: [{name: '433 Lakebow Ct', v: {addr: '433 Lakebow Ct, Lexington, KY 40515'}}, {name: '100 Main St', v: {addr: '100 Main St, Lexington, KY'}}]}});
  await signIn(p1, 'wrong12');
  assert.match(await p1.textContent('#cloudBox'), /Wrong email or password/);
  await signIn(p1);
  assert.match(await p1.textContent('#cloudBox'), /Synced/);
  assert.equal(cloud.rows.length, 2, 'houses already on the phone are uploaded');
  assert.equal(cloud.meta.rc_key, 'phoneOneRentcastKey123', 'the RentCast key is kept in the account');
  const p2 = await phone(browser, url, {cloud});
  await signIn(p2);
  assert.equal(await p2.$$eval('#reDeals li .dl-open', l => l.length), 2, 'a second phone gets the houses');
  assert.equal(await p2.evaluate(() => localStorage.getItem('rcKey')), 'phoneOneRentcastKey123', 'and the RentCast key, without typing it');
  await p2.reload(); await p2.waitForTimeout(900);
  assert.match(await p2.textContent('#cloudBox'), /Synced/, 'still signed in after a reload or update');
  await p2.click('#reDeals li:last-child .dl-x'); await p2.waitForTimeout(400);
  assert.equal(cloud.rows.length, 1);
  await p1.evaluate(() => document.dispatchEvent(new Event('visibilitychange'))); await p1.waitForTimeout(600);
  assert.equal(await p1.$$eval('#reDeals li .dl-open', l => l.length), 1, 'the delete reaches the first phone');
  assert.deepEqual([...p1.errors, ...p2.errors], []);
  await p1.context().close(); await p2.context().close();
});

test('the page is unchanged between data refreshes and shows its version in Settings', async () => {
  const a = fs.readFileSync(`${dir}/index.html`, 'utf8');
  const again = build({SUPABASE_URL: 'https://test.supabase.co', SUPABASE_ANON_KEY: 'eyJtest'});
  fs.copyFileSync(`${dir}/version.json`, `${again}/version.json`);
  require('node:child_process').execFileSync('python3', [require('node:path').join(__dirname, '..', '..', 'scripts', 'build_site.py')], {env: {...process.env, SITE_DIR: again, SUPABASE_URL: 'https://test.supabase.co', SUPABASE_ANON_KEY: 'eyJtest'}, stdio: 'pipe'});
  assert.equal(fs.readFileSync(`${again}/index.html`, 'utf8'), a, 'same app, same page: phones are not told to reload');
  fs.rmSync(again, {recursive: true, force: true});
  const p = await phone(browser, url);
  await p.click('#setBtn'); await p.waitForTimeout(300);
  assert.match(await p.textContent('#verStat'), /^Built /);
  await p.context().close();
});
