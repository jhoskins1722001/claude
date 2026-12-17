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
