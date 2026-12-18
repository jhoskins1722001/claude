// Run: RC_TEST=1 deno test --allow-env --allow-net supabase/functions/rentcast/index.test.ts
// Supabase and RentCast are replaced by a fake fetch, so no key and no network are used.
import { assert, assertEquals, assertMatch } from "jsr:@std/assert@1";
import { cleanParams, handle, query } from "./index.ts";

Deno.env.set("SUPABASE_URL", "https://proj.supabase.co");
Deno.env.set("SUPABASE_ANON_KEY", "anon");
Deno.env.set("SUPABASE_SERVICE_ROLE_KEY", "service");
Deno.env.set("RC_MONTHLY_LIMIT", "2");

// one fake for everything the function talks to; `seen` records RentCast calls and the key sent
function fakeWorld({ user = true, rentcast = 200, everyone = 0 } = {}) {
  let used = 0, all = everyone;
  const seen: { url: string; key: string | null }[] = [];
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const req = input instanceof Request ? input : new Request(input, init);
    const u = req.url;
    if (u.includes("/auth/v1/user")) {
      return user ? Response.json({ id: "11111111-1111-1111-1111-111111111111", aud: "authenticated" }) : new Response('{"msg":"bad jwt"}', { status: 401 });
    }
    if (u.includes("/rest/v1/rpc/rentcast_take")) {
      const { p_limit, p_total } = await req.json();
      if (all >= p_total) return Response.json(-2);
      if (used >= p_limit) return Response.json(-1);
      all++; return Response.json(++used);
    }
    if (u.startsWith("https://api.rentcast.io/")) {
      seen.push({ url: u, key: req.headers.get("X-Api-Key") });
      return new Response(rentcast === 200 ? '[{"formattedAddress":"433 Lakebow Ct"}]' : '{"message":"no"}', { status: rentcast });
    }
    throw new Error("unexpected call " + u);
  }) as typeof fetch;
  return seen;
}
const call = (qs: string, auth = "Bearer user-token") =>
  handle(new Request("https://proj.supabase.co/functions/v1/rentcast?" + qs, { headers: { authorization: auth } }));

Deno.test("only the app's own lookups get through, clamped to its bounds", () => {
  const p = (s: string) => cleanParams(new URLSearchParams(s));
  assertEquals(p("path=properties&address=433 Lakebow Ct, Lexington, KY 40515"), { address: "433 Lakebow Ct, Lexington, KY 40515" });
  assertEquals(p("path=properties&latitude=38&longitude=-84.4&radius=50&saleDateRange=9999&limit=5000"),
    { latitude: "38", longitude: "-84.4", radius: "3", saleDateRange: "730", limit: "500" });
  assertEquals(p("path=avm/value&address=433 Lakebow Ct"), null, "other RentCast endpoints are refused");
  assertEquals(p("path=properties"), null, "needs an address or a location");
  assertEquals(p("path=properties&latitude=999&longitude=1"), null, "nonsense coordinates are refused");
  assertEquals(query({ address: "433 Lakebow Ct, KY" }), "address=433%20Lakebow%20Ct%2C%20KY", "real %20 spaces, never +");
});

Deno.test("a signed-in user's lookup uses the server key and reports the monthly count", async () => {
  Deno.env.set("RENTCAST_API_KEY", "server-secret");
  const seen = fakeWorld();
  const r = await call("path=properties&address=433 Lakebow Ct, Lexington, KY 40515");
  assertEquals(r.status, 200);
  assertEquals(await r.json(), [{ formattedAddress: "433 Lakebow Ct" }]);
  assertEquals([r.headers.get("x-lookups-used"), r.headers.get("x-lookups-limit")], ["1", "2"]);
  assertEquals(seen.length, 1);
  assertEquals(seen[0].key, "server-secret");
  assertMatch(seen[0].url, /properties\?address=433%20Lakebow%20Ct/);
});

Deno.test("the monthly limit is enforced before RentCast is called", async () => {
  Deno.env.set("RENTCAST_API_KEY", "server-secret");
  const seen = fakeWorld();
  assertEquals((await call("path=properties&address=433 Lakebow Ct")).status, 200);
  assertEquals((await call("path=properties&address=433 Lakebow Ct")).status, 200);
  const r = await call("path=properties&address=433 Lakebow Ct");
  assertEquals(r.status, 429);
  assertMatch((await r.json()).message, /Monthly lookup limit reached \(2 of 2\)/);
  assertEquals(seen.length, 2, "the refused lookup never reached RentCast");
});

Deno.test("signed out, bad lookups and a missing key are refused without calling RentCast", async () => {
  Deno.env.set("RENTCAST_API_KEY", "server-secret");
  let seen = fakeWorld({ user: false });
  assertEquals((await call("path=properties&address=433 Lakebow Ct", "")).status, 401);
  seen = fakeWorld();
  assertEquals((await call("path=avm/value&address=433 Lakebow Ct")).status, 400);
  Deno.env.delete("RENTCAST_API_KEY");
  assertEquals((await call("path=properties&address=433 Lakebow Ct")).status, 503);
  assertEquals(seen.length, 0);
  const pre = await handle(new Request("https://proj.supabase.co/functions/v1/rentcast", { method: "OPTIONS" }));
  assertEquals(pre.headers.get("access-control-expose-headers"), "x-lookups-used, x-lookups-limit");
});

Deno.test("a refused server key is hidden from users and logged for the owner", async () => {
  Deno.env.set("RENTCAST_API_KEY", "server-secret");
  fakeWorld({ rentcast: 403 });
  const err = console.error; let logged = ""; console.error = (...a: unknown[]) => { logged = a.join(" "); };
  const r = await call("path=properties&address=433 Lakebow Ct");
  console.error = err;
  assertEquals(r.status, 502);
  assertMatch((await r.json()).message, /temporarily unavailable/);
  assert(logged.includes("403"));
});

Deno.test("the total cap for all users protects the owner's RentCast plan", async () => {
  Deno.env.set("RENTCAST_API_KEY", "server-secret");
  Deno.env.set("RC_TOTAL_LIMIT", "45");
  const seen = fakeWorld({ everyone: 45 });
  const err = console.error; let logged = ""; console.error = (...a: unknown[]) => { logged = a.join(" "); };
  const r = await call("path=properties&address=433 Lakebow Ct");
  console.error = err;
  assertEquals(r.status, 429);
  assertMatch((await r.json()).message, /paused for the rest of the month/);
  assertEquals(seen.length, 0);
  assert(logged.includes("RC_TOTAL_LIMIT"));
  Deno.env.delete("RC_TOTAL_LIMIT");
});
