# Installation and operation

## Requirements

Use Windows 11 and Python 3.12 for the worker runtime: the shared process lock uses Windows `msvcrt`. Offline strategy tests and the static dashboard can run on other operating systems. Python 3.12 is the documented target; this publication did not execute an end-to-end broker test on a fresh Windows machine.

Install Git, Python, and the requirements using the README commands. Moomoo OpenD must run locally on `127.0.0.1:11111`, authenticated with access to a US stock/option **simulated** account and appropriate quotes. Historical data uses a separately licensed Massive API key. Entitlements, rate limits and vendor availability may prevent execution. No credentials are supplied.

## Configure locally

Copy `.env.example` to `.env` and enter your own `MASSIVE_API_KEY` with a local editor, or set that environment variable in your shell. The monthly signal module reads the private `.env` itself. Do not paste keys into issues, README files, screenshots or command output. The example's live flag is not a runtime switch.

Start OpenD and run:

```powershell
python -m tools.bind_paper
```

This reads account metadata, requires exactly one active US stock/option simulator and creates a local SHA-256 account binding in `runtime/moomoo_paper_sleeves_account.json`. It does not place orders, overwrite a binding, or select a real account. A hash is an identity check, not encryption; keep it private. Account lists with multiple matching simulators require explicit adapter work rather than automatic selection.

Start from a clean simulated portfolio or explicitly reconcile existing paper holdings and orders. Do not copy another installation's ledgers, delete a ledger to clear an error, or reset a ledger while orders may exist. The workers reject mismatched ownership; they cannot automatically adopt existing trades.

## Universe and completed bars

The code reads Moomoo's **All** watchlist, accepting US stock/ETF symbols, excluding QQQ, deduplicating and sorting them. This is the current code behavior; it is broader than Favorites-only. The allowed watchlist is 1–90 symbols. Each entry requires complete valid 200-session OHLC history, the latest completed exchange session and adequate coverage across the universe.

Optional Morning Five additions are accepted only when two local archived publications match exactly, have the expected session/price dates and research-only source/mode, and pass validation. No Morning Five generator, scanner or historical Morning Five archive is shipped. Missing additions default to the base watchlist; an unavailable base watchlist blocks new entries. These optional additions were absent from the published replay.

## Run without submitting orders

On the first exchange session of a month, generate official targets before the paper execution window:

```powershell
python -m bot.monthly_momentum_signal_worker
python -m bot.monthly_momentum_paper_worker
```

On other days the signal worker prints `NO_MONTHLY_REBALANCE_TODAY`. A cached preview is research-only and cannot pass the execution worker's official-target checks.

For the daily breakout:

```powershell
python -m bot.five_stock_breakout_paper_worker
```

Default invocations can read account/quote/history data during their windows but submit no orders. Outside the applicable window, a worker can exit without a fresh status report unless pending orders need reconciliation. A clean exit or an old `latest.json` therefore does not prove readiness or current operation.

## Explicit simulated execution

After local data, account, positions and pending-order checks pass:

```powershell
python -m bot.monthly_momentum_signal_worker
python -m bot.monthly_momentum_paper_worker --paper-execution
python -m bot.five_stock_breakout_paper_worker --paper-execution
```

All order submissions are simulator-only DAY limit orders, regular hours, whole shares. Monthly uses the 30–70 minute interval after the exchange open; breakout uses 75–105 minutes. The source enforces these windows; changing a computer clock or invoking a script later does not authorize a late entry. Breakout exits also depend on its execution window: the 20-session breakdown is a daily signal, not an intraday protective stop.

The code does not continuously supervise positions outside those windows. Neither strategy has an independent hard stop in this release. Do not describe them as continuously protected.

## Windows scheduling

This repository does not install or replace scheduled tasks. For an isolated paper installation, use Task Scheduler with **Start in** set to the repository directory and **Program** set to the absolute `.venv\Scripts\python.exe` path. Arguments are the module commands above, without the leading `python`.

Use New York time or a schedule adjusted correctly for daylight saving time and your local time zone. Schedule monthly signal generation before open+30 minutes on exchange sessions; monthly paper checks at open+30 minutes; daily breakout at open+75 minutes. If rerunning periodically for pending reconciliation, allow no overlapping instance; process locks reject concurrency. Both workers return early outside authorized windows. Calendar checks still gate actual execution. Monitor failures, machine sleep, OpenD disconnections, missed task starts and logs. These steps describe a setup; they do not certify an unattended deployment.

## State and logs

| Location | Meaning |
| --- | --- |
| `runtime/monthly_momentum_research/targets_YYYY-MM-DD.json` | Official monthly signal publication |
| `runtime/monthly_momentum_research/paper_ledger.json` | Monthly local cash, positions, attempts and pending refs |
| `runtime/monthly_momentum_research/paper_latest.json` | Monthly last saved execution status |
| `runtime/five_stock_breakout_paper/signals_YYYY-MM-DD.json` | Daily breakout signals |
| `runtime/five_stock_breakout_paper/ledger.json` | Breakout ownership and pending orders |
| `runtime/five_stock_breakout_paper/latest.json` | Breakout last saved status |
| `runtime/paper_allocations/entry_reservations.sqlite3` | Shared same-session ticker entry claims |
| `logs/monthly_momentum/YYYY-MM-DD.jsonl` | Monthly starts, statuses, errors and exits |
| `logs/five_stock_breakout/YYYY-MM-DD.jsonl` | Breakout starts, statuses, errors and exits |

An order is not a fill. The workers persist an uncertain submission before sending, then reconcile unique references, order IDs, filled quantities, terminal status and actual account positions. Missing same-day orders can be sought in history. Ambiguous submission or unexpected quantities block further action. Inspect the simulator and private logs; do not retry blindly.

## Readiness and troubleshooting

Before each relevant session verify: current exchange calendar and local clock; fresh history and >=80% coverage; OpenD/quotes; unchanged simulator binding; holdings matching each worker ledger; uniquely reconciled outstanding orders; task start/exit logs; sufficient sleeve/account cash; no same-ticker ownership conflict. Monthly also needs that month's official dated targets. Review a blocked worker locally before restarting it.

The included monthly snapshot is only a December 16 reset, and breakout's snapshot is dated December 22. Neither certifies December 23 communications or readiness. No supervisor process or cross-platform communications certification is included.

## Dashboard and publishing updates

Run `python -m http.server 8765 --bind 127.0.0.1 --directory dashboard` and open `http://127.0.0.1:8765/`. Keep it bound to loopback. For private phone access use a separately secured private network/proxy; this release does not configure it.

Run `python -m tools.export_dashboard` to create a sanitized status snapshot. Review the diff before publishing. Unknown status text is replaced by a generic review label. The exporter does not copy positions, account IDs, order refs, or raw exception text. Historical results live in `reports/backtests.json` and the dashboard's copy. Replace both together when adding independently reviewed studies; do not present old results as newly rerun tests.

Optional GitHub Pages deployment: in repository Settings → Pages, select GitHub Actions, then use GitHub's static HTML workflow with its upload path set to `dashboard`. Review the generated workflow before enabling it. This uploads only the sanitized dashboard assets. This release does not enable Pages, create a hosted URL or expose the live machine. GitHub source view alone does not run HTML or Python.
