# Saved backtests — Monthly Momentum and Five-Stock Breakout

Publication date: December 23, 2026. These metrics were read from saved December 18 research artifacts. They were **not rerun against market data during publication**, and are not live or paper-account returns.

## Inputs and dates

Massive split-adjusted daily OHLCV; frozen current Moomoo All roster of 83 symbols; $3,000 starting cash independently per worker. Requested evaluation history: December 20, 2021–December 17, 2026, with earlier bars for warm-up. Security identity cutoffs: FIG July 31, 2025; WOLF September 29, 2025; SPCX June 12, 2026. The original replay rejects invalid/non-session bars and applies these identity cutoffs.

Both retained workers first filled on September 2, 2025. Each was blocked by universe coverage for 927 sessions in the requested five-year run. The common-ready comparison covers September 2, 2025–December 17, 2026 (327 sessions). The trailing-year replay starts December 17, 2025 and contains 252 equity observations; monthly's first fill in that run is January 2, 2026.

## Fixed caps

Returns are cumulative, not annualized. Ending equity includes marked open positions. Drawdown is the maximum peak-to-trough decline in the modeled equity series. Buy/sell counts are order actions, including partial rebalances; profitable sell percentage is not a round-trip win rate. Costs are 10 or 25 bps of each transaction's value. A separate modeled fee buffer affects sleeve cash availability.

### Common-ready period

| Worker | Cost (bps) | Ending equity | Return | Max drawdown | Buys / sells | Profitable sell actions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monthly Momentum | 10 | $5,687.77 | 89.59% | 21.48% | 100 / 125 | 76.00% |
| Five-Stock Breakout | 10 | $6,044.75 | 101.49% | 29.94% | 32 / 27 | 55.56% |
| Monthly Momentum | 25 | $5,645.50 | 88.18% | 21.57% | 100 / 125 | 76.00% |
| Five-Stock Breakout | 25 | $6,000.58 | 100.02% | 30.06% | 32 / 27 | 55.56% |

### Trailing-year replay

| Worker | Cost (bps) | Ending equity | Return | Max drawdown | Buys / sells | Profitable sell actions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monthly Momentum | 10 | $4,305.01 | 43.50% | 17.38% | 74 / 85 | 69.41% |
| Five-Stock Breakout | 10 | $4,877.42 | 62.58% | 19.00% | 28 / 23 | 39.13% |
| Monthly Momentum | 25 | $4,275.12 | 42.50% | 17.56% | 74 / 85 | 69.41% |
| Five-Stock Breakout | 25 | $4,840.90 | 61.36% | 19.33% | 28 / 23 | 39.13% |

The requested five-year run produces the same retained-worker ending metrics as the common-ready run because no trades occurred earlier. It is misleading to call these five years of active trading. SPY's common-ready reference was +10.80% with 10.16% drawdown at 10 bps, and +10.67% with 10.17% drawdown at 25 bps. The strategies took substantially greater drawdown and very different sector/concentration exposure; excess return alone does not establish superior risk-adjusted performance.

## Reinvestment research variant

This separate saved experiment increases caps using positive cumulative realized P&L after modeled costs: monthly divides gains among 15 slots; breakout among five. It adds no outside money and does not use unrealized profits to raise the caps. **This variant is not enabled in the shipped workers.** The original file's text also referred to a third strategy's divisor; the figures below cover only these two workers.

| Worker | Period | Cost (bps) | Ending equity | Return | Max drawdown |
| --- | --- | ---: | ---: | ---: | ---: |
| Monthly Momentum | common_ready | 10 | $5,714.52 | 90.48% | 25.29% |
| Five-Stock Breakout | common_ready | 10 | $7,006.71 | 133.56% | 30.16% |
| Monthly Momentum | common_ready | 25 | $5,664.13 | 88.80% | 25.38% |
| Five-Stock Breakout | common_ready | 25 | $6,897.39 | 129.91% | 30.29% |
| Monthly Momentum | trailing_year | 10 | $4,213.17 | 40.44% | 20.30% |
| Five-Stock Breakout | trailing_year | 10 | $5,113.44 | 70.45% | 19.00% |
| Monthly Momentum | trailing_year | 25 | $4,178.85 | 39.29% | 20.42% |
| Five-Stock Breakout | trailing_year | 25 | $5,059.83 | 68.66% | 19.33% |

Reinvestment did not uniformly improve outcomes: monthly's trailing-year return fell from 43.50% to 40.44% at 10 bps while drawdown rose from 17.38% to 20.30%.

## Execution assumptions and limitations

- Signals use the previous completed session; fills use next-day daily open with cent rounding and whole shares. This approximates, rather than reproduces, the workers' later intraday execution windows and current bid/ask limit orders.
- Current frozen watchlist membership is not a point-in-time universe. Survivorship, selection bias and recent-listing coverage gates materially affect results.
- Split-adjusted prices are modeling inputs, not necessarily executable historical dollar prices. Independent corporate-action verification is not established.
- No dividends, historical Morning Five additions, account-wide worker ownership contention or realistic order queue/partial-fill simulation are included. Price-proportional costs do not establish actual broker fees, spreads or market impact.
- Both strategies use overlapping concentrated symbols. Results model independent sleeves, not a jointly reconciled deployable portfolio.
- No certified chronological walk-forward train/test result, untouched holdout, parameter-selection audit, confidence intervals, or multiple-testing correction was found for these two current worker configurations. Walk-forward status: **NOT ESTABLISHED**.
- Daily breakdown exits are not hard stops. Open-position marks and a small number of breakout sells can make results sensitive to the selected period and final date.

## Evidence and reproduction

`reports/backtests.json` retains the saved source metadata, all three research windows, both cost levels, the two workers' fixed and reinvested summary metrics, and SPY fixed-cap comparisons. Other strategies, individual fills and daily equity arrays were deliberately excluded. The dashboard uses an identical copy. These are summary evidence, not a full audit trail.

The included `research/replay.py` is a focused extraction of the original fixed-cap replay, retaining the two strategy paths and benchmark. No broker calls occur in it. Download licensed history locally, then run:

```powershell
python -m tools.download_history
python -m research.replay
```

The downloader uses the report's 83-symbol roster and October 20, 2020–December 17, 2026 history for warm-up. Put `coverage.json`, `universe.json` and each `daily/SYMBOL.csv` in the ignored `backtest-data` directory. Expected CSV columns: `date,open,high,low,close,volume`. Coverage must report no failed symbols and the expected end date. A subscription must allow those dates; vendor revisions, symbol availability and corrected history can change the output. This publication did not download or redistribute licensed vendor bars or run this replay anew. Results written to `backtest-data/results.json` are local; compare them to saved summaries before publishing a new study.

The reinvestment figures are published saved evidence; a reinvestment replay implementation is not included. Do not claim a reproduction of that variant from the fixed-cap command. A proper next study should freeze point-in-time membership, match real intraday windows, reserve an untouched chronological holdout, include execution failures and both workers' coordination, and publish the predeclared evaluation criteria.
