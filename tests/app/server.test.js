// Comps through the app's own RentCast key (supabase/functions/rentcast), with the site built with RC_SERVER=1.
// The server function is faked here; its own rules are tested in supabase/functions/rentcast/index.test.ts.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {build, serve, launch, phone, lookUp, saved, sale, S} = require('./harness');

let dir, server, url, browser;
test.before(async () => { dir = build({SUPABASE_URL: 'https://test.supabase.co', SUPABASE_ANON_KEY: 'eyJtest', RC_SERVER: '1'}); ({srv: server, url} = await serve(dir)); browser = await launch(); });
test.after(async () => { await browser.close(); server.close(); fs.rmSync(dir, {recursive: true, force: true}); });

const LAKEBOW = {formattedAddress: '433 Lakebow Ct, Lexington, KY 40515', bedrooms: 3, bathrooms: 2, squareFootage: 1704, yearBuilt: 1994, ...S};
const AREA = () => [sale('258 S Eagle Creek Dr', 3, 2, 1664, 301000, 60, 0.004), sale('3013 Dale Hollow Dr', 3, 2, 1629, 318000, 120, 0.0065),
  sale('3228 Shoal Lake Dr', 3, 2, 1769, 342000, 150, 0.009), sale('333 Squires Rd', 3, 2, 1757, 329000, 200, 0.001), LAKEBOW];

// A fake of the server function: same answers as RentCast, plus the monthly count in headers.
async function fakeServer(page, {limit = 20, used = 0} = {}) {
  const calls = []; let n = used;
  await page.context().route('https://test.supabase.co/functions/v1/rentcast**', r => {
    const u = decodeURIComponent(r.request().url()); calls.push({url: u, auth: r.request().headers().authorization});
    const cors = {'access-control-allow-origin': '*', 'access-control-expose-headers': 'x-lookups-used, x-lookups-limit'};
    if (n >= limit) return r.fulfill({status: 429, headers: {...cors, 'x-lookups-used': String(limit), 'x-lookups-limit': String(limit)}, contentType: 'application/json', body: JSON.stringify({message: 'Monthly lookup limit reached'})});
    n++;
    const body = /[?&]address=/.test(u) ? [LAKEBOW] : AREA();
    r.fulfill({status: 200, headers: {...cors, 'x-lookups-used': String(n), 'x-lookups-limit': String(limit)}, contentType: 'application/json', body: JSON.stringify(body)});
  });
  return calls;
}
const signIn = async p => { await p.fill('#clMail', 'me@example.com'); await p.fill('#clPass', 'secret1'); await p.click('#clIn'); await p.waitForTimeout(700); };

test('signed in with no key of your own: comps come through the server, never straight from RentCast', async () => {
  const p = await phone(browser, url, {cloud: {rows: [], meta: {}}, rentcast: {houses: {lakebow: LAKEBOW}, sales: AREA}});
  const calls = await fakeServer(p);
  await signIn(p);
  await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
  assert.equal(calls.length, 2, 'the house, then the sales around it');
  assert.match(calls[0].url, /path=properties&address=433%20Lakebow|path=properties&address=433 Lakebow/);
  assert.match(calls[1].url, /saleDateRange=730/);
  assert.ok(calls.every(c => /^Bearer /.test(c.auth || '')), 'every call carries the sign-in token');
  assert.equal(p.calls.length, 0, 'no request went to RentCast directly');
  const x = await saved(p);
  assert.deepEqual([x.beds, x.baths, x.sqft], [3, 2, 1704]);
  assert.ok(x.comps.length >= 3, 'comps filled in');
  assert.match(await p.textContent('#whComps'), /2 of 20 lookups used/, "the server's monthly count is shown");
  assert.deepEqual(p.errors, []);
  await p.context().close();
});

test('signed out: the app asks you to sign in instead of asking for a key, and makes no calls', async () => {
  const p = await phone(browser, url, {cloud: {rows: [], meta: {}}, rentcast: {houses: {lakebow: LAKEBOW}, sales: AREA}});
  const calls = await fakeServer(p);
  await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
  assert.match(await p.textContent('#whComps'), /sign in in Settings to look up comps, no key needed/);
  assert.equal(calls.length + p.calls.length, 0);
  assert.deepEqual(p.errors, []);
  await p.context().close();
});

test('the monthly limit stops lookups with a plain message', async () => {
  const p = await phone(browser, url, {cloud: {rows: [], meta: {}}});
  const calls = await fakeServer(p, {limit: 20, used: 20});
  await signIn(p);
  await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
  assert.equal(calls.length, 1, 'stops after the refused request');
  assert.match(await p.textContent('#whForm'), /Monthly lookup limit reached: 20 of 20 used/);
  assert.deepEqual(p.errors, []);
  await p.context().close();
});

test('people with their own RentCast key keep using it directly', async () => {
  const p = await phone(browser, url, {cloud: {rows: [], meta: {}}, store: {rcKey: 'ownKey123'}, rentcast: {houses: {lakebow: LAKEBOW}, sales: AREA}});
  const calls = await fakeServer(p);
  await signIn(p);
  await lookUp(p, '433 Lakebow Ct, Lexington, KY 40515');
  assert.equal(p.calls.length, 2, 'straight to RentCast with their key');
  assert.equal(calls.length, 0, 'the server was not used');
  assert.deepEqual(p.errors, []);
  await p.context().close();
});
