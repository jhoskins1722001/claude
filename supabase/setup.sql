-- Olympus app: one-time Supabase setup. Paste all of this into the SQL Editor and press Run.
-- Safe to run again: it skips anything that already exists.

-- 1. Saved houses (each signed-in person can only see and change their own rows)
create table if not exists public.deals (
  owner uuid not null default auth.uid() references auth.users on delete cascade,
  id text not null,
  name text not null,
  tab text not null default 'wholesale',
  address text,
  data jsonb not null,
  summary jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  primary key (owner, id)
);
alter table public.deals enable row level security;
drop policy if exists "Users manage their own deals" on public.deals;
create policy "Users manage their own deals" on public.deals
  for all using (owner = auth.uid()) with check (owner = auth.uid());

-- 2. Tickers added in the app's watchlist, so the next refresh scans them (ticker symbols only, nothing personal)
create table if not exists public.watch_requests (
  ticker text primary key check (ticker ~ '^[A-Z0-9][A-Z0-9.\-^=]{0,11}$'),
  at timestamptz not null default now()
);
alter table public.watch_requests enable row level security;
drop policy if exists "Anyone can request a ticker" on public.watch_requests;
create policy "Anyone can request a ticker" on public.watch_requests for insert with check (true);
drop policy if exists "Anyone can read requested tickers" on public.watch_requests;
create policy "Anyone can read requested tickers" on public.watch_requests for select using (true);

-- 3. Comps lookups through the app's own RentCast key (supabase/functions/rentcast): counted per user per month
create table if not exists public.rentcast_usage (
  owner uuid not null references auth.users on delete cascade,
  period text not null,             -- 'YYYY-MM' (UTC)
  n integer not null default 0,
  primary key (owner, period)
);
alter table public.rentcast_usage enable row level security;
drop policy if exists "Users read their own lookup count" on public.rentcast_usage;
create policy "Users read their own lookup count" on public.rentcast_usage
  for select using (owner = auth.uid());
-- Takes one lookup if the user is under their monthly limit and everyone together is under the total:
-- returns the user's new count, -1 when their limit is reached, -2 when the total is. Only the server function may call it.
drop function if exists public.rentcast_take(uuid, integer);
create or replace function public.rentcast_take(p_owner uuid, p_limit integer, p_total integer default 1000000) returns integer
  language plpgsql security definer set search_path = public as $$
declare v integer; p text := to_char(now() at time zone 'utc', 'YYYY-MM');
begin
  perform pg_advisory_xact_lock(hashtext('rentcast_take'));   -- one lookup counted at a time, so the total can't be overshot
  if (select coalesce(sum(n), 0) from public.rentcast_usage where period = p) >= p_total then return -2; end if;
  insert into public.rentcast_usage (owner, period, n) values (p_owner, p, 1)
  on conflict (owner, period) do update set n = public.rentcast_usage.n + 1 where public.rentcast_usage.n < p_limit
  returning n into v;
  if v is null or v > p_limit then return -1; end if;
  return v;
end $$;
revoke all on function public.rentcast_take(uuid, integer, integer) from public, anon, authenticated;
grant execute on function public.rentcast_take(uuid, integer, integer) to service_role;
