from pathlib import Path
import json, math
import numpy as np
import pandas as pd
from research.session_calendar import schedule
CUTS = {'FIG': '2025-07-31', 'WOLF': '2025-09-29', 'SPCX': '2026-06-12'}
from bot.monthly_momentum_signal_worker import ROOT
p = ROOT / 'backtest-data'
a = json.loads((p / 'coverage.json').read_text())
assert a['end'] == '2026-12-17' and (not a['failed']), a['failed']
names = a['roster']
n = len(names)
assert n == 83
dates = schedule(a['requested_start'], a['end']).index
names = list(names)
v = {}
for j, s in enumerate(names):
    x = pd.read_csv(p / 'daily' / f'{s}.csv')
    idx = pd.DatetimeIndex(pd.to_datetime(x.date))
    assert not idx.has_duplicates and idx.isin(dates).all(), s
    f = x.set_axis(idx)[['open', 'high', 'low', 'close', 'volume']].astype(float)
    ok = np.isfinite(f).all(axis=1) & (f.low > 0) & (f.low <= f[['open', 'close']].min(axis=1)) & (f.high >= f[['open', 'close']].max(axis=1)) & (f.volume >= 0)
    if s in CUTS:
        ok &= f.index >= pd.Timestamp(CUTS[s])
    v[s] = f.loc[ok].reindex(dates)
o, h, l, c, vol = [pd.DataFrame({s: v[s][k] for s in names}) for k in ('open', 'high', 'low', 'close', 'volume')]
ma200 = c.rolling(200).mean()
ma50 = c.rolling(50).mean()
m126 = c / c.shift(126) - 1
m20 = c / c.shift(20) - 1
high55 = h.shift(1).rolling(55).max()
low20 = l.shift(1).rolling(20).min()
high20 = h.shift(1).rolling(20).max()
low10 = l.shift(1).rolling(10).min()
dvol = (c * vol).rolling(20).mean()
O, H, L, C, MA50, MA200, M126, M20, H55, L20, H20, L10, DV, MARK = [x.to_numpy(float) for x in (o, h, l, c, ma50, ma200, m126, m20, high55, low20, high20, low10, dvol, c.ffill())]
cap = 3000.0

def cent(x, up=False):
    return (math.ceil(x * 100 - 1e-08) if up else math.floor(x * 100 + 1e-08)) / 100

def replay(strategy, start, bps):
    rate = bps / 10000
    cash = ledger = peak = cap
    dd = 0.0
    held = np.zeros(n, dtype=int)
    basis = np.zeros(n)
    last = np.full(n, -10000, dtype=int)
    buys = sells = wins = stops = blocked = 0
    fills = []
    equity = []

    def order(j, q, price, tag):
        nonlocal cash, ledger, buys, sells, wins, stops
        qty = int(q)
        paid = abs(qty) * price * rate
        if qty > 0:
            basis[j] = (basis[j] * held[j] + qty * price + paid) / (held[j] + qty)
            buys += 1
        else:
            sells += 1
            wins += price * (1 - rate) > basis[j]
            stops += tag == 'STOP_15'
        held[j] += qty
        cash -= qty * price + paid
        ledger -= qty * price + (2.5 + 0.01 * abs(qty))
        if held[j] == 0:
            basis[j] = 0.0
            last[j] = i
        assert cash >= -1e-06 and held[j] >= 0
        fills.append([str(dates[i].date()), names[j], qty, round(price, 4), tag])

    def buy(j, limit, maxq=None, all_in=False):
        if not np.isfinite(O[i, j]) or limit <= 0:
            return False
        px = cent(O[i, j], True)
        free = min(cash, ledger)
        q = math.floor(max(0, min(limit, free)) / px)
        if maxq is not None:
            q = min(q, maxq)
        while q > 0 and (q * px + 2.5 + 0.01 * q > free + 1e-07 or (all_in and q * px + 2.5 + 0.01 * q > limit + 1e-07)):
            q -= 1
        if q <= 0:
            return False
        order(j, q, px, 'ENTRY')
        return True
    k = dates.searchsorted(start)
    assert k >= 201 and np.isfinite(O[k, names.index('SPY')])
    for i in range(k, len(dates)):
        s = i - 1
        mark = np.nan_to_num(MARK[s])
        opening = np.where(np.isfinite(O[i]), O[i], mark)
        covered = np.isfinite(MA200[s])
        use = np.count_nonzero(covered) >= math.ceil(0.8 * n)
        if not use:
            blocked += 1
        if strategy == 'Monthly Momentum':
            if dates[i].month != dates[s].month and use:
                target = sorted(np.flatnonzero(covered & (C[s] > MA200[s]) & (M126[s] > 0)), key=lambda j: (-M126[s, j], names[j]))[:15]
                slot = cent(max(0, min(cap, ledger + held @ opening)) / 15)
                want = {j: int(slot // cent(O[i, j], True)) for j in target if np.isfinite(O[i, j])}
                for j in np.flatnonzero(held):
                    if np.isfinite(O[i, j]):
                        q = held[j] - want.get(j, 0)
                        if q > 0:
                            order(j, -q, cent(O[i, j]), 'REBALANCE')
                for j in target:
                    if want.get(j, 0) > held[j]:
                        buy(j, slot, int(want[j] - held[j]))
        elif strategy == 'Five-Stock Breakout':
            h0, l0, m = (H55, L20, M126)
            for j in np.flatnonzero((held > 0) & (C[s] < l0[s]) & np.isfinite(O[i])):
                order(j, -held[j], cent(O[i, j]), 'BREAKDOWN')
            if use:
                slot = min(500, cent(max(0, min(cap, ledger + held @ mark)) / 5))
                ok = covered & (C[s] > h0[s]) & (m[s] > 0)
                for j in sorted(np.flatnonzero(ok), key=lambda j: (-m[s, j], names[j])):
                    if sum(held > 0) >= 5:
                        break
                    if not held[j]:
                        buy(j, slot)
        eq = float(cash + held @ np.nan_to_num(MARK[i]))
        peak = max(peak, eq)
        dd = max(dd, 1 - eq / peak)
        equity.append([str(dates[i].date()), round(eq, 4)])
    return dict(ending=round(eq, 2), return_pct=round(100 * (eq / cap - 1), 2), max_drawdown_pct=round(100 * dd, 2), first_fill=fills[0][0] if fills else None, buys=buys, sells=sells, profitable_sell_pct=round(wins / sells * 100, 2) if sells else None, stop_exits=stops, blocked_coverage_sessions=blocked, fills=fills, daily_equity=equity)
first_ready = next((dates[i].date().isoformat() for i in range(1, len(dates)) if np.count_nonzero(np.isfinite(MA200[i - 1])) >= math.ceil(0.8 * n)))
print('First common trade-ready session', first_ready, flush=True)
out = dict(first_common_ready=first_ready, source='Massive split-adjusted daily bars', start='2021-12-20', end=a['end'], universe=names, identity_cutoffs=CUTS, starting_cash_per_worker=3000, results={})
for period, start in [('five_year', '2021-12-20'), ('common_ready', first_ready), ('trailing_year', '2025-12-17')]:
    out['results'][period] = {}
    for bps in (10, 25):
        sims = {}
        for kind in ('Monthly Momentum', 'Five-Stock Breakout'):
            r = replay(kind, start, bps)
            sims[kind] = r
            print(period, bps, kind, {k: v for k, v in r.items() if k not in ('fills', 'daily_equity')}, flush=True)
        spy = names.index('SPY')
        k = dates.searchsorted(start)
        sp = cent(O[k, spy], True)
        q = int(cap // (sp * (1 + bps / 10000)))
        eq = cap - q * sp * (1 + bps / 10000) + q * C[k:, spy]
        dd = np.max(1 - eq / np.maximum.accumulate(np.r_[cap, eq])[1:]) * 100
        sims['SPY buy-and-hold'] = dict(ending=round(eq[-1], 2), return_pct=round((eq[-1] / cap - 1) * 100, 2), max_drawdown_pct=round(dd, 2), buys=1, sells=0)
        print(period, bps, 'SPY', sims['SPY buy-and-hold'], flush=True)
        out['results'][period][str(bps)] = sims
out['assumptions'] = 'Current frozen Moomoo All, no historical Morning Five archive. Next-day daily open proxy (not scheduled intraday execution); OHLC stop and gap proxy; whole shares; no dividends, no extra reinvestment rule, no ownership contention; adjusted bar prices for modeling. Previous-close signals only, $3000 per worker, 10 and 25 bps price-proportional costs, paper fee buffer in available capital. No broker calls.'
(p / 'results.json').write_text(json.dumps(out, indent=2, allow_nan=False), encoding='utf-8')
print('SAVED', len(dates[dates >= '2021-12-20']), 'trading sessions', flush=True)
