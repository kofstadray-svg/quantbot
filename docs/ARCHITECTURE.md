# How QuantBot V3 works

## Signal → plan → reconciliation

The data layer acquires split-adjusted daily bars from Massive and exchange sessions from `exchange_calendars` (XNYS). Daily timestamp validation includes the source project's December 7, 2026 overnight-label rule. This vendor-specific assumption must be checked against actual data when migrating vendors.

Monthly scoring uses the prior month's final completed session: 200-session simple average, 126-session close return, positive momentum and close above the average. Valid symbols rank by momentum with ticker alphabetical ties. Up to 15 slots each target 1/15; unused slots remain cash. First-session official targets must have the expected source, version, dates and `orders_enabled=false`. These targets are instructions for the separate paper worker, not orders themselves.

The monthly execution worker reads its own sleeve cash/positions, verifies the simulator and reconciles pending orders before planning. Its equity allocation is capped at $3,000 and its initial slot at $200; whole-share sizing can leave extra cash. Sells/reductions take priority over buys/additions. Quotes use bid for sells and ask for buys, cent rounding, valid positive prices, age at most 90 seconds, a five-second future tolerance, and a maximum 2% spread. Orders outside time, price, reference or cash gates are refused.

Breakout uses completed daily bars: close strictly greater than the maximum high of the preceding 55 sessions (excluding the signal bar), positive 126-session return, ranked by that return. A holding exits when close is strictly below the preceding 20-session minimum low. It retains existing holdings until exit and fills available slots rather than rotating all five every day. At least the last 21 bars must be valid to evaluate exits; complete 200-session coverage is needed for entries. The code attempts exits even if the entry watchlist is unavailable, when valid holding history is available. Invalid holding data can still prevent an exit.

Both workers use conservative internal fee buffers ($2.50 plus $0.01/share per filled order for sleeve accounting). Their actual broker fee schedule can differ. Per iteration they send at most four actions, save state around submissions and wait for further reconciliation. Uncertain acceptance is never equivalent to a failed order that can safely be repeated.

## Ownership and coordination

Each worker owns only its ledger positions and uses a distinct order-reference prefix. Shared SQLite claims enforce one symbol per session across entry requests. Process locks prevent duplicate local worker instances. Broker positions must agree with the worker's expected quantities before it acts.

**The shared claim is a same-session entry reservation, not a complete cross-day ownership registry.** Two workers can select the same ticker on different days; aggregate broker quantities then cause ownership checks to block. The shared store also does not centrally reserve account-wide cash. Existing supervisor monitoring is not bundled or certified by this focused release. A production-grade adapter needs durable ownership across days, global cash reservations, worker halt detection and reconciled account-level reporting. The read-only dashboard cannot supply those protections.

## Files and release changes

`bot/paper_support.py` contains only the broker reads, history recovery, quote validation, whole-share checks and Windows process lock used by these workers. It was extracted from the source project's shared implementation; unrelated strategy entrypoints were excluded. `research/massive_data.py` was reduced to the client and daily-bar functions these workers use. Account suffix selection was removed; a local verified hash binding is required. The two workers retain their signal and paper-order rules. This refactor received offline tests, not a new end-to-end broker acceptance test.

`bot/worker_telemetry.py` writes best-effort private logs. Telemetry failures do not stop trading decisions, so independent process monitoring is necessary. `dashboard/` contains a static read-only status/research view with no trading SDK, credentials or order endpoint. It is a publication view, not the private operational console from the running Windows installation.

## Other trading platforms

Any platform with sufficient data and execution capabilities could host these concepts. The shipped worker/broker implementation is Moomoo-specific; another platform is not supported until its adapter is implemented and validated.

| Capability | Required contract |
| --- | --- |
| Historical data | Correct session dates, OHLC validation, consistent split adjustment, security identity, completed-bar availability and error handling |
| Universe | Explicit reproducible symbol list or watchlist equivalent |
| Calendar | Actual exchange sessions, holidays, early closes and timezone rules |
| Quotes | Bid/ask/last timestamps, spread/age checks and symbol mapping |
| Account | Explicit simulator selection, identity binding, cash and positions |
| Orders | Simulator-only regular-hours DAY limits; whole shares; accepted IDs and unique client references |
| Reconciliation | Open and historical orders, partial/terminal fills, rejection/cancellation states and holdings agreement |
| Coordination | Persistent ownership, cash reservations, idempotency and halt/report handling |

Validate with mocks and then a separate paper account: no real-account selection; duplicate submission recovery; disconnect after send; partial fill; delayed holdings; stale/wide quote; early close; ticker overlap; restart recovery; local-ledger mismatch. Re-run chronological strategy validation under the new venue's costs and actual execution window. An API-less platform may need a different architecture and cannot simply be plugged into this repository.
