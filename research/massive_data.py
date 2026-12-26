"""Read-only historical data client extracted from the deployed project."""
from datetime import date, timedelta
import json, re, time
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener
import pandas as pd
from research.session_calendar import schedule
DAILY_OVERNIGHT_CUTOVER = date(2026,12,7)

class DataError(Exception):
    """Only locally generated, credential-free error messages."""

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise DataError('HTTP redirects are not permitted')

class Client:
    def __init__(self, key, *, opener=None, sleep=time.sleep, clock=time.monotonic):
        if not key or not key.strip():
            raise DataError('Missing MASSIVE_API_KEY')
        self.key = key.strip()
        self.opener = opener or build_opener(NoRedirect())
        self.sleep, self.clock, self.last, self.calls = sleep, clock, None, 0

    def get(self, path, params):
        if path not in ('/v3/reference/tickers', '/v2/reference/news') and not re.fullmatch(
                r'/v2/aggs/grouped/locale/us/market/stocks/\d{4}-\d{2}-\d{2}', path) and not re.fullmatch(
                r'/v2/aggs/ticker/[A-Za-z0-9.%_-]+/range/1/day/\d{4}-\d{2}-\d{2}/\d{4}-\d{2}-\d{2}', path) and not re.fullmatch(
                r'/v2/last/nbbo/[A-Z.]+', path) and not re.fullmatch(
                r'/v2/aggs/ticker/[A-Z.]+/range/1/minute/\d{13}/\d{13}', path) and not re.fullmatch(
                r'/v2/snapshot/locale/us/markets/stocks/tickers', path) and not re.fullmatch(
                r'/v3/reference/tickers/[A-Z][A-Z0-9.-]{0,15}', path):
            raise DataError('Unapproved data endpoint')
        for attempt in range(3):
            if self.last is not None:
                self.sleep(max(0., .3 - (self.clock() - self.last)))
            self.last = self.clock()
            self.calls += 1
            try:
                request = Request('https://api.massive.com' + path + '?' + urlencode(params),
                    headers={'Authorization': 'Bearer ' + self.key,
                             'User-Agent': 'QuantBot-V3-Massive-Historical/1'})
                max_response_bytes = (50_000_000 if path == '/v2/snapshot/locale/us/markets/stocks/tickers'
                                      else 15_000_000)
                with self.opener.open(request, timeout=45) as response:
                    raw = response.read(max_response_bytes + 1)
                if len(raw) > max_response_bytes:
                    raise DataError('Data response exceeds size limit')
                payload = json.loads(raw)
                if not isinstance(payload, dict) or payload.get('status') not in ('OK', 'DELAYED'):
                    raise DataError('Vendor response was not OK; response body withheld')
                return payload
            except HTTPError as exc:
                code = exc.code
                exc.close()
                if code in (429, 500, 502, 503, 504) and attempt < 2:
                    self.sleep(30 if code == 429 else 2 ** attempt)
                    continue
                raise DataError('Massive historical request failed: HTTP ' + str(code)) from None
            except DataError:
                raise
            except Exception:
                raise DataError('Network or response error; sensitive details withheld') from None

def chunks(start, end):
    while start <= end:
        last = min(end, start + timedelta(days=364))
        yield start, last
        start = last + timedelta(days=1)

def fetch_daily(client, symbol, start, end, adjusted):
    if not re.fullmatch(r'[A-Z][A-Z0-9.-]{0,15}', symbol):
        raise DataError('Invalid symbol')
    collected = []
    seen = set()
    sessions = set(schedule(start, end).index.date)
    for first, last in chunks(start, end):
        payload = client.get('/v2/aggs/ticker/' + quote(symbol, safe='') +
            '/range/1/day/' + str(first) + '/' + str(last),
            {'adjusted': str(adjusted).lower(), 'sort': 'asc', 'limit': 50000})
        if payload.get('adjusted') is not adjusted or payload.get('next_url'):
            raise DataError('Adjustment metadata mismatch or truncated annual bar response')
        rows = payload.get('results', [])
        if not isinstance(rows, list):
            raise DataError('Invalid bar response')
        for row in rows:
            try:
                # The vendor defines daily aggregates in Eastern Time.
                stamp = pd.Timestamp(row['t'], unit='ms', tz='UTC').tz_convert('America/New_York')
                # Since the Dec 7, 2026 trade date, the daily window starts
                # at 21:00 ET on the preceding calendar date.
                day = stamp.date()
                if stamp == stamp.normalize() and day < DAILY_OVERNIGHT_CUTOVER:
                    pass
                elif (stamp.hour, stamp.minute, stamp.second, stamp.microsecond,
                      stamp.nanosecond) == (21, 0, 0, 0, 0) and day + timedelta(days=1) >= DAILY_OVERNIGHT_CUTOVER:
                    day += timedelta(days=1)
                else:
                    raise DataError('Unexpected daily bar timestamp')
                if not first <= day <= last or day not in sessions:
                    raise DataError('Daily bar outside requested exchange sessions')
                if day in seen:
                    raise DataError('Duplicate daily exchange session')
                seen.add(day)
                collected.append({'date': str(day), **{full: row[short] for full, short in
                    [('open', 'o'), ('high', 'h'), ('low', 'l'), ('close', 'c'), ('volume', 'v')]}})
            except DataError:
                raise
            except Exception:
                raise DataError('Invalid daily bar schema') from None
    if not collected:
        raise DataError('No bars returned')
    return pd.DataFrame(collected)
