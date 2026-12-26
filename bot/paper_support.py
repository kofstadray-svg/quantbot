"""Shared SIMULATE-only broker reads and quote validation extracted for the two workers."""
from __future__ import annotations
from contextlib import contextmanager
from decimal import Decimal
import hashlib, math, re
import pandas as pd

class MoomooWorkerError(RuntimeError):
    pass

TERMINAL = {"FILLED_ALL", "CANCELLED_ALL", "CANCELLED_PART", "FAILED", "DISABLED",
            "DELETED", "SUBMIT_FAILED", "REJECTED", "CANCELLED", "CANCELED", "CANCELED_ALL", "CANCELED_PART"}

def money(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Invalid money field")
    return result

def whole(value, minimum=1):
    qty=money(value)
    if qty<minimum or qty!=qty.to_integral_value():
        raise ValueError("Expected whole-share quantity")
    return int(qty)

@contextmanager
def process_lock(path):
    import msvcrt
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        if f.tell()==0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

class BrokerReadUnavailable(RuntimeError):
    """A failed read before order planning; never used for an uncertain write."""

class Broker:

    def __init__(self, armed=False, expected_account_key=None):
        self.armed = armed
        import moomoo as sdk
        self.sdk = sdk
        self.ctx = sdk.OpenSecTradeContext(filter_trdmarket=sdk.TrdMarket.US, host='127.0.0.1', port=11111, security_firm=sdk.SecurityFirm.FUTUINC)
        try:
            data = self.ok(self.ctx.get_acc_list())
            matches = [int(r['acc_id']) for _, r in data.iterrows() if str(r['trd_env']).upper() == 'SIMULATE' and 'US' in str(r['trdmarket_auth']).upper() and ('STOCK_AND_OPTION' in str(r['sim_acc_type']).upper()) and (str(r.get('acc_status', '')).upper() == 'ACTIVE')]
            if len(matches) != 1 or expected_account_key is None or hashlib.sha256(str(matches[0]).encode()).hexdigest() != expected_account_key:
                raise RuntimeError('Expected existing US paper account')
            self.account = matches[0]
            self.account_key = hashlib.sha256(str(self.account).encode()).hexdigest()
        except Exception:
            self.ctx.close()
            raise

    def ok(self, response):
        ret, rows = response
        if ret != self.sdk.RET_OK or rows is None:
            raise RuntimeError('Moomoo SIMULATE query unavailable')
        return rows

    def read(self, operation, **scope):
        ret, data = getattr(self.ctx, operation)(**scope)
        if ret != self.sdk.RET_OK or data is None:
            detail = re.sub('\\b\\d{6,}\\b', '[redacted]', str(data)).replace('\n', ' ')[:180]
            raise BrokerReadUnavailable(f'{operation}: {detail}')
        return data

    def snapshot(self):
        scope = dict(trd_env=self.sdk.TrdEnv.SIMULATE, acc_id=self.account, refresh_cache=True)
        funds = self.read('accinfo_query', **scope)
        pos = self.read('position_list_query', **scope)
        orders = self.read('order_list_query', **scope)
        positions = {}
        for _, r in pos.iterrows():
            code = str(r['code'])
            if not code.startswith('US.'):
                continue
            qty = money(r['qty'])
            if str(r.get('position_side', '')).upper() == 'SHORT':
                qty = -abs(qty)
            positions[code[3:]] = positions.get(code[3:], Decimal(0)) + qty
        return (money(funds.iloc[0]['cash']), positions, self._rows(orders))

    @staticmethod
    def _rows(orders):
        normalized = []
        for _, r in orders.iterrows():
            code = str(r['code'])
            if not code.startswith('US.'):
                continue
            normalized.append(dict(symbol=code[3:], id=str(r['order_id']), side=str(r['trd_side']).upper(), remark=str(r['remark']), qty=money(r['qty']), dealt=money(r['dealt_qty']), avg=money(r.get('dealt_avg_price', 0) or 0) if money(r['dealt_qty']) > 0 else Decimal(0), status=str(r['order_status']).upper()))
        return normalized

    def recover_missing(self, state, orders):
        refs = {x['remark'] for x in orders}
        result = list(orders)
        for sym, item in state['active'].items():
            if item['phase'] == 'OPEN' or item['ref'] in refs:
                continue
            day = item.get('order_day', item['entry_day'])
            old = self.read('history_order_list_query', code='US.' + sym, start=day, end=day, trd_env=self.sdk.TrdEnv.SIMULATE, acc_id=self.account)
            result.extend((row for row in self._rows(old) if row['remark'] == item['ref']))
        return result

    def close(self):
        self.ctx.close()

class MoomooPaper:
    def quote_symbols(self, symbols: list[str], now: pd.Timestamp, *,
                          max_spread: float = 0.02, max_age: float = 90, diagnostics: dict | None = None) -> dict[str, dict]:
            normalized = sorted({str(s).strip().upper() for s in symbols})
            if not normalized or any(not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,15}", s) for s in normalized):
                raise MoomooWorkerError("Invalid symbol list for Moomoo quotes")
            def record(symbol, status, **detail):
                if diagnostics is not None:
                    diagnostics[symbol] = dict(status=status, **detail)
            for symbol in normalized:
                record(symbol, "missing_row")
            ret, frame = self.quote.get_market_snapshot(["US." + s for s in normalized])
            if ret != self.RET_OK or frame is None or frame.empty:
                for symbol in normalized:
                    record(symbol, "snapshot_unavailable")
                raise MoomooWorkerError("Moomoo market snapshot unavailable")
            result = {}
            for _, row in frame.iterrows():
                code = str(row.get("code", "")).strip().upper()
                if not code.startswith("US."):
                    continue
                symbol = code[3:]
                try:
                    bid, ask, last = (float(row.get(k, 0) or 0)
                                      for k in ("bid_price", "ask_price", "last_price"))
                except (TypeError, ValueError, OverflowError):
                    record(symbol, "invalid_price")
                    continue
                raw_time = row.get("update_time")
                if (not all(math.isfinite(x) and x > 0 for x in (bid, ask, last))
                        or ask < bid or not raw_time):
                    record(symbol, "crossed_book" if ask < bid else "missing_time" if not raw_time else "invalid_price")
                    continue
                try:
                    stamp = pd.Timestamp(raw_time)
                    if stamp.tzinfo is None:
                        stamp = stamp.tz_localize("America/New_York")
                    if pd.isna(stamp):
                        raise ValueError("invalid quote timestamp")
                    age = (now - stamp.tz_convert("UTC")).total_seconds()
                except (TypeError, ValueError):
                    record(symbol, "invalid_time")
                    continue
                spread = (ask - bid) / ((ask + bid) / 2)
                if age < -5 or age > max_age or spread > max_spread:
                    record(symbol, "future" if age < -5 else "stale" if age > max_age else "wide_spread", age_seconds=round(age, 2))
                    continue
                record(symbol, "accepted", age_seconds=round(age, 2))
                result[symbol] = {"symbol": symbol, "bid": bid, "ask": ask, "last": last,
                    "spread_pct": round(spread * 100, 4), "quote_time": stamp.isoformat(),
                    "age_seconds": round(age, 2)}
            return result
