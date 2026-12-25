# QuantBot V3 — Two Paper-Test Workers

QuantBot V3 is an experimental equity research and paper-trading project. This release includes exactly two strategy workers: **Monthly Momentum** and **Five-Stock Breakout**. They are test workers, not a live-trading product or a promise of returns. Operational readiness must be verified locally before every session.

The current checkout replaces the older multi-strategy distribution. Previous source remains in Git history. Running this checkout does not alter an existing installation or its scheduled tasks.

## Included workers

| Worker | Rules | Paper allocation | Execution window (New York time, normal session) |
| --- | --- | --- | --- |
| Monthly Momentum | Prior month-end close above SMA200; positive 126-session return; rank descending; top 15, ticker A–Z ties | $3,000; at most $200 initial target per slot; whole shares; unused slots stay cash | First exchange session of month, 10:00–10:40 ET |
| Five-Stock Breakout | Prior completed close above previous 55-session high; positive 126-session return; rank descending; exit below previous 20-session low | $3,000; five positions maximum; $500 entry cap; whole shares | Each exchange session, 10:45–11:15 ET |

Both require at least 80% valid entry-data coverage. Exchange calendar checks apply to holidays and early closes. The breakout worker reserves capacity beyond its $2,500 maximum initial five-slot investment for cash and modeled fees. There is no automatic reinvestment-cap increase in either deployed worker.

## Start here

1. Read [setup and operation](docs/OPERATIONS.md).
2. Read [how the system works](docs/ARCHITECTURE.md), including ownership limitations.
3. Review [historical results and limitations](docs/BACKTESTS.md).
4. Open the [dashboard source](dashboard/index.html) or run it locally as below.
5. Review [publication and credential handling](docs/SECURITY.md).

Windows PowerShell, from the repository root:

```powershell
git clone https://github.com/kofstadray-svg/quantbot.git
cd quantbot
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m http.server 8765 --bind 127.0.0.1 --directory dashboard
```

Open **http://127.0.0.1:8765/**. The server exposes only the public dashboard directory. It does not connect to a broker. Close it with Ctrl+C. Never serve the repository root, which may contain a private local `.env`.

## Dashboard

The included dashboard filters by worker, historical window and cost assumption. It shows dated, sanitized worker snapshots, historical equity/return/drawdown, pending counts and readiness warnings. Reports are static; no background broker connection, trading controls, or automatic GitHub upload exists. Missing reports fail visibly. Reports older than 24 hours are marked stale; even newer snapshots require session-specific checks.

Per-worker private JSONL logs are written to `logs/monthly_momentum/` and `logs/five_stock_breakout/`. They are not published. Run `python -m tools.export_dashboard` locally to refresh the allowlisted snapshot, then review the changed JSON before committing it. Public snapshots omit holdings, account identifiers, order identifiers and raw logs. GitHub Pages is optional and has **not** been enabled by this release; see the dashboard setup instructions.

## Saved backtests

$3,000 starting capital each; common-ready period September 2, 2025–December 17, 2026; fixed caps; 10 basis points per transaction value:

| Worker | Ending modeled equity | Cumulative return | Maximum drawdown | Buy / sell actions |
| --- | ---: | ---: | ---: | ---: |
| Monthly Momentum | $5,687.77 | 89.59% | 21.48% | 100 / 125 |
| Five-Stock Breakout | $6,044.75 | 101.49% | 29.94% | 32 / 27 |

These are saved historical simulations, not brokerage results, annual returns or certified walk-forward results. The requested history began December 20, 2021, but data coverage blocked 927 sessions for both workers before their first modeled trades. The frozen current watchlist creates selection/survivorship bias. Next-day-open fills approximate different intraday paper windows. See the full report for higher costs, trailing-year results, reinvestment variants and evidence gaps.

## Trading platforms

The strategy concepts can be implemented on any trading platform that supplies the required historical data, account state and order capabilities. **This code currently implements Moomoo OpenD paper trading only.** A different platform requires a separately implemented and tested adapter; changing a platform name or API key is insufficient. Broker and data vendor can be different services. See the [adapter contract](docs/ARCHITECTURE.md#other-trading-platforms).

## Execution modes

| Mode | Behavior |
| --- | --- |
| Cached research | Historical CSV inputs, no broker access; monthly cached targets cannot authorize execution |
| Read-only planning | Default worker invocation; may read the simulator and data services; does not submit orders |
| Paper test | Explicit `--paper-execution`; verified local account binding; every order uses `TrdEnv.SIMULATE` |
| Live | Unsupported; no real-account order path in this release |

`LIVE_TRADING=false` in the example configuration is descriptive. Safety comes from the code's explicit simulated environment, local binding, validation and default-disabled submission. No real keys, account bindings, private logs or broker ledgers are shipped.
