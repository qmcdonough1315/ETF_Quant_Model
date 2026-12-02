-- Run once in the Quirk Macro Supabase project.
-- Stores daily ATM implied vol for Phase 1 optionable ETFs (IV Rank inputs).

create table if not exists public.option_iv_history (
  id bigserial primary key,
  as_of_date date not null,
  ticker text not null,
  atm_iv double precision not null,
  dte integer,
  call_iv double precision,
  put_iv double precision,
  spot double precision,
  call_strike double precision,
  put_strike double precision,
  call_mid double precision,
  put_mid double precision,
  source text not null default 'thetadata_eod',
  created_at timestamptz not null default now(),
  unique (as_of_date, ticker, source)
);

create index if not exists option_iv_history_ticker_date_idx
  on public.option_iv_history (ticker, as_of_date desc);

alter table public.option_iv_history enable row level security;

do $$
begin
  if not exists (
    select 1 from pg_policies
    where tablename = 'option_iv_history' and policyname = 'option_iv_history_read'
  ) then
    create policy option_iv_history_read on public.option_iv_history
      for select using (true);
  end if;
end $$;

-- Latest IV Rank: one row per ticker (WEB-M1 / ETF-M4).
-- Quinn: paste the create or replace view block below into the Supabase SQL editor.
-- Vendor pick: latest as_of_date, then databento_cbbo, then thetadata_eod.
-- Min/max/count use only rows sharing the current row's iv_pricing (null → r0q0).
create or replace view public.option_iv_rank_latest as
with base as (
  select
    h.ticker,
    h.as_of_date,
    h.atm_iv,
    h.source,
    coalesce(h.iv_pricing, 'r0q0') as iv_pricing,
    case h.source
      when 'databento_cbbo' then 0
      when 'thetadata_eod' then 1
      else 2
    end as source_rank
  from public.option_iv_history h
),
ranked as (
  select
    *,
    row_number() over (
      partition by ticker
      order by as_of_date desc, source_rank asc
    ) as rn
  from base
),
latest as (
  select * from ranked where rn = 1
),
windowed as (
  select
    l.ticker,
    l.source,
    l.as_of_date,
    l.atm_iv as current_iv,
    l.iv_pricing,
    min(h.atm_iv) as iv_min,
    max(h.atm_iv) as iv_max,
    count(*) as n_obs
  from latest l
  join base h
    on h.ticker = l.ticker
   and h.iv_pricing = l.iv_pricing
   and h.as_of_date > (l.as_of_date - interval '400 days')
   and h.as_of_date <= l.as_of_date
  group by l.ticker, l.source, l.as_of_date, l.atm_iv, l.iv_pricing
)
select
  ticker,
  source,
  as_of_date,
  current_iv,
  iv_min,
  iv_max,
  n_obs,
  iv_pricing,
  case
    when iv_max > iv_min then 100.0 * (current_iv - iv_min) / (iv_max - iv_min)
    else null
  end as iv_rank
from windowed;

-- ETF-H1 pricing columns.
-- Quinn: apply this migration in the Supabase SQL editor before any upsert
-- that writes rate, dividend_yield, or iv_pricing. CI does not run this file.
-- Do not execute it against the live database from a repo script. The unique
-- key stays (as_of_date, ticker, source).
-- iv_pricing is 'r0q0' (legacy zero rate and dividend) or 'dtb3_ttm'
-- (FRED DTB3 on or before as_of_date, trailing twelve-month dividend yield).
alter table public.option_iv_history
  add column if not exists rate double precision,
  add column if not exists dividend_yield double precision,
  add column if not exists iv_pricing text;
