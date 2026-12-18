// RentCast comps through the app's own key, so users never need one.
// The app calls  <SUPABASE_URL>/functions/v1/rentcast?path=properties&address=...  with the signed-in user's token.
// This function checks the user, counts the lookup against their monthly allowance (rentcast_take in
// supabase/setup.sql), and only then asks RentCast. The RentCast key never leaves the server.
//
// Server secrets (Supabase dashboard -> Edge Functions -> Secrets, or the "Deploy server functions" workflow):
//   RENTCAST_API_KEY   your RentCast key (required)
//   RC_MONTHLY_LIMIT   RentCast requests each user gets per calendar month (default 20; one address is 2-3)
//   RC_TOTAL_LIMIT     RentCast requests for all users together per month (default 45): keep it under your
//                      RentCast plan's allowance so users can never run up overage charges
// SUPABASE_URL, SUPABASE_ANON_KEY and SUPABASE_SERVICE_ROLE_KEY are provided by Supabase automatically.
import { createClient } from "npm:@supabase/supabase-js@2";

// Only the lookups the app makes, with the same bounds the app uses, so a stolen session can't run up the bill.
const PARAMS: Record<string, (v: string) => string | null> = {
  address: (v) => (v.trim().length >= 5 && v.length <= 200 ? v.trim().replace(/\s+/g, " ") : null),
  latitude: (v) => (Math.abs(+v) <= 90 && v.trim() !== "" ? String(+v) : null),
  longitude: (v) => (Math.abs(+v) <= 180 && v.trim() !== "" ? String(+v) : null),
  radius: (v) => (+v > 0 ? String(Math.min(3, +v)) : null),
  saleDateRange: (v) => (+v > 0 ? String(Math.min(730, Math.round(+v))) : null),
  limit: (v) => (+v > 0 ? String(Math.min(500, Math.round(+v))) : null),
};

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, apikey, content-type, x-client-info",
  "Access-Control-Allow-Methods": "GET, OPTIONS",
  "Access-Control-Expose-Headers": "x-lookups-used, x-lookups-limit",
};

const reply = (status: number, body: unknown, extra: Record<string, string> = {}) =>
  new Response(typeof body === "string" ? body : JSON.stringify(body), {
    status,
    headers: { ...CORS, "content-type": "application/json", ...extra },
  });

// RentCast wants real %20 spaces in addresses, never "+", so the query is built by hand.
export const query = (p: Record<string, string>) =>
  Object.entries(p).map(([k, v]) => k + "=" + encodeURIComponent(v)).join("&");

export function cleanParams(search: URLSearchParams): Record<string, string> | null {
  if (search.get("path") !== "properties") return null;
  const out: Record<string, string> = {};
  for (const [k, check] of Object.entries(PARAMS)) {
    const raw = search.get(k);
    if (raw == null) continue;
    const v = check(raw);
    if (v == null) return null;
    out[k] = v;
  }
  return out.address || (out.latitude && out.longitude) ? out : null;
}

export async function handle(req: Request): Promise<Response> {
  if (req.method === "OPTIONS") return new Response("ok", { headers: CORS });
  if (req.method !== "GET") return reply(405, { message: "Use GET." });

  const key = Deno.env.get("RENTCAST_API_KEY");
  if (!key) return reply(503, { message: "Comps lookups aren't set up on the server yet." });
  const limit = Math.max(0, Number(Deno.env.get("RC_MONTHLY_LIMIT") ?? "20") || 0);
  const total = Math.max(0, Number(Deno.env.get("RC_TOTAL_LIMIT") ?? "45") || 0);
  const url = Deno.env.get("SUPABASE_URL")!;

  const auth = req.headers.get("authorization") ?? "";
  const { data } = await createClient(url, Deno.env.get("SUPABASE_ANON_KEY")!, {
    global: { headers: { Authorization: auth } },
  }).auth.getUser();
  const user = data?.user;
  if (!user) return reply(401, { message: "Sign in to look up comps." });

  const params = cleanParams(new URL(req.url).searchParams);
  if (!params) return reply(400, { message: "That lookup isn't supported." });

  // count first, then call RentCast: every request RentCast receives may be billed
  const admin = createClient(url, Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!);
  const { data: used, error } = await admin.rpc("rentcast_take", { p_owner: user.id, p_limit: limit, p_total: total });
  if (error) return reply(500, { message: "The lookup counter is unavailable. Try again shortly." });
  const counts = { "x-lookups-limit": String(limit), "x-lookups-used": String(used < 0 ? limit : used) };
  if (used === -2) {
    console.error(`RentCast total monthly cap reached (${total}); raise RC_TOTAL_LIMIT after upgrading the RentCast plan`);
    return reply(429, { message: "Comps lookups are paused for the rest of the month. Try again on the 1st." }, counts);
  }
  if (used < 0) {
    return reply(429, { message: `Monthly lookup limit reached (${limit} of ${limit}). It resets on the 1st.` }, counts);
  }

  try {
    const r = await fetch("https://api.rentcast.io/v1/properties?" + query(params), {
      headers: { "X-Api-Key": key, Accept: "application/json" },
      signal: AbortSignal.timeout(25000),
    });
    // RentCast's own key problems are the owner's to fix, not the user's
    if (r.status === 401 || r.status === 403) {
      console.error("RentCast refused the server key:", r.status, await r.text());
      return reply(502, { message: "Comps are temporarily unavailable. The owner has been notified." }, counts);
    }
    return reply(r.status, await r.text(), counts);
  } catch (e) {
    console.error("RentCast request failed:", e);
    return reply(504, { message: "RentCast took too long. Try again." }, counts);
  }
}

// The tests import handle() directly; everywhere else this file is the server.
if (!Deno.env.get("RC_TEST")) Deno.serve(handle);
