// Shared setup for the app tests: builds the site into a temporary folder, serves it locally and opens
// phone-sized pages with every outside service (RentCast, address suggestions, Supabase) replaced by fakes,
// so the tests never spend a real lookup and never need a key.
const {chromium, devices} = require('playwright');
const {execFileSync} = require('node:child_process');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '..', '..');

function build(env = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'olympus-site-'));
  execFileSync('python3', [path.join(ROOT, 'scripts', 'build_site.py')], {env: {...process.env, SITE_DIR: dir, ...env}, stdio: 'pipe'});
  // market data so the rest of the app has something to show
  const data = path.join(ROOT, 'site', 'data');
  if (fs.existsSync(data)) for (const f of fs.readdirSync(data)) { const t = path.join(dir, 'data', f); if (!fs.existsSync(t)) fs.copyFileSync(path.join(data, f), t); }
  return dir;
}

function serve(dir) {
  const types = {'.html': 'text/html', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.js': 'text/javascript'};
  const srv = http.createServer((req, res) => {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (p.endsWith('/')) p += 'index.html';
    const f = path.join(dir, path.normalize(p));
    if (!f.startsWith(dir) || !fs.existsSync(f)) { res.writeHead(404); return res.end(); }
    res.writeHead(200, {'content-type': types[path.extname(f)] || 'application/octet-stream'});
    fs.createReadStream(f).pipe(res);
  });
  return new Promise(r => srv.listen(0, '127.0.0.1', () => r({srv, url: `http://127.0.0.1:${srv.address().port}`})));
}

const day = n => new Date(Date.now() - n * 864e5).toISOString();
const S = {latitude: 38.0, longitude: -84.45};
// one recorded sale; dlat in degrees (0.0145 ≈ 1 mile)
const sale = (a, bd, ba, sf, p, daysAgo, dlat, extra = {}) => ({formattedAddress: a + ', Lexington, KY 40515', propertyType: 'Single Family',
  bedrooms: bd, bathrooms: ba, squareFootage: sf, lastSalePrice: p, lastSaleDate: day(daysAgo), latitude: S.latitude + dlat, longitude: S.longitude, ...extra});

// Fake RentCast: `houses` maps a typed address fragment to its public record; `sales(subject, n)` gives the nth area search.
function fakeRentcast(ctx, {houses = {}, sales = () => []} = {}) {
  const calls = []; let n = 0;
  return ctx.route('https://api.rentcast.io/**', r => {
    const u = decodeURIComponent(r.request().url()); calls.push(u.replace('https://api.rentcast.io/v1/', ''));
    const m = u.match(/[?&]address=([^&]+)/);
    let status = 200, body;
    if (m) { const k = Object.keys(houses).find(k => m[1].toLowerCase().includes(k.toLowerCase())); body = k ? [houses[k]] : []; if (!k) status = 404; }
    else body = sales(++n);
    r.fulfill({status, headers: {'access-control-allow-origin': '*'}, contentType: 'application/json', body: JSON.stringify(body)});
  }).then(() => calls);
}

// Fake supabase-js with the calls the app makes; the "cloud" lives in this Node process so two phones can share it.
const FAKE_SUPABASE = `window.supabase = {createClient() {
  const user = {id: 'u1', email: 'me@example.com'};
  return {
    from: () => { const api = {select: () => api, order: () => api,
      limit: () => window.__cloud('select').then(d => ({data: d, error: null})),
      upsert: rows => window.__cloud('upsert', JSON.stringify([].concat(rows))).then(() => ({error: null})),
      delete: () => ({eq: (k, v) => window.__cloud('delete', v).then(() => ({error: null}))})}; return api; },
    auth: {
      signInWithPassword: async ({password}) => password === 'secret1' ? (localStorage.setItem('olympus-auth', '1'), {data: {session: {user}}, error: null}) : {data: {}, error: {message: 'Invalid login credentials'}},
      signUp: async () => (localStorage.setItem('olympus-auth', '1'), {data: {session: {user}}, error: null}),
      getUser: async () => ({data: {user: Object.assign({}, user, {user_metadata: window.__meta ? await window.__meta('get') : {}})}}),
      updateUser: async ({data}) => (window.__meta && await window.__meta('set', JSON.stringify(data)), {error: null}),
      getSession: async () => ({data: {session: localStorage.getItem('olympus-auth') ? {user} : null}}),
      signOut: async () => (localStorage.removeItem('olympus-auth'), {error: null})}};
}};`;

const TILE = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkqH9cDwAEjQHDcXgjvQAAAABJRU5ErkJggg==', 'base64');
function leafletFile(want) {  // leaflet.js / leaflet.css from the installed package
  const dirs = [process.env.LEAFLET_DIR]; try { dirs.push(require('node:path').dirname(require.resolve('leaflet/dist/leaflet.js'))); } catch (e) {}
  for (const d of dirs) if (d && fs.existsSync(`${d}/${want}`)) return `${d}/${want}`;
  return null;
}

async function launch() { return chromium.launch(); }

// A phone with the deal analyzer open on the wholesale tab. `store` seeds localStorage once.
async function phone(browser, url, {store = {}, cloud = null, rentcast = null} = {}) {
  const ctx = await browser.newContext({...devices['iPhone 13'], deviceScaleFactor: 1, colorScheme: 'dark'});
  await ctx.addInitScript(s => { try { if (!sessionStorage.getItem('seeded')) { sessionStorage.setItem('seeded', '1');
    localStorage.setItem('site', 're'); localStorage.setItem('reTab', 'wholesale');
    for (const [k, v] of Object.entries(s)) localStorage.setItem(k, typeof v === 'string' ? v : JSON.stringify(v)); } } catch (e) {} }, store);
  await ctx.route('https://photon.komoot.io/**', r => r.fulfill({status: 200, contentType: 'application/json', body: '{"features":[]}'}));
  // the map library from node_modules (or LEAFLET_DIR) and blank map tiles, so tests never touch the internet
  await ctx.route(/https:\/\/(unpkg\.com\/leaflet@1\.9\.4\/dist|cdnjs\.cloudflare\.com\/ajax\/libs\/leaflet\/1\.9\.4)\/leaflet\.(js|css)$/, r => {
    const f = r.request().url().split('/').pop(), file = leafletFile(f);
    return file ? r.fulfill({status: 200, contentType: f.endsWith('.css') ? 'text/css' : 'text/javascript', body: fs.readFileSync(file)}) : r.fulfill({status: 404, body: ''});
  });
  await ctx.route(/tile\.openstreetmap\.org|arcgisonline\.com|opentopomap\.org/, r => r.fulfill({status: 200, contentType: 'image/png', body: TILE}));
  await ctx.route('https://cdn.jsdelivr.net/npm/@supabase/**', r => r.fulfill({status: 200, contentType: 'text/javascript', body: FAKE_SUPABASE}));
  if (cloud) await ctx.exposeFunction('__cloud', (op, arg) => {
    if (op === 'select') return cloud.rows.slice();
    if (op === 'upsert') { for (const r of JSON.parse(arg)) { cloud.rows = cloud.rows.filter(x => x.id !== r.id); cloud.rows.push(r); } return true; }
    if (op === 'delete') { cloud.rows = cloud.rows.filter(x => x.id !== arg); return true; }
  });
  if (cloud) await ctx.exposeFunction('__meta', (op, arg) => { cloud.meta = cloud.meta || {}; if (op === 'set') Object.assign(cloud.meta, JSON.parse(arg)); return Object.assign({}, cloud.meta); });
  const calls = rentcast ? await fakeRentcast(ctx, rentcast) : [];
  const page = await ctx.newPage(); page.errors = [];
  page.on('pageerror', e => page.errors.push(e.message)); page.on('dialog', d => d.accept());
  await page.goto(url + '/#realestate'); await page.waitForTimeout(1200);
  await page.evaluate(() => { const s = document.getElementById('splash'); if (s) s.remove(); });
  page.calls = calls;
  return page;
}

const ADDR = '#whForm input[data-k="addr"]';
async function lookUp(page, address) { await page.fill(ADDR, address); await page.press(ADDR, 'Enter'); await page.waitForTimeout(900); }
const saved = page => page.evaluate(() => JSON.parse(localStorage.getItem('reInputs2') || '{}'));

module.exports = {ROOT, build, serve, launch, phone, lookUp, saved, sale, day, S, ADDR};
