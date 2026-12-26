"""Offline XNYS daily-session checks. No broker or network access."""
from functools import lru_cache
import pandas as pd
import exchange_calendars as xcals


@lru_cache(maxsize=16)
def calendar(start, end):
    return xcals.get_calendar('XNYS', start=start, end=end)


def schedule(start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tzinfo is not None or end.tzinfo is not None or start > end:
        raise ValueError('Expected ordered timezone-naive session dates')
    # Pad bounds so weekend-only requests still construct a calendar.
    cal = calendar(str((start - pd.Timedelta(days=7)).date()),
                   str((end + pd.Timedelta(days=7)).date()))
    return cal.schedule.loc[str(start.date()):str(end.date())]


def close_labels(dates):
    dates = pd.DatetimeIndex(pd.to_datetime(list(dates))).normalize()
    if dates.empty or dates.tz is not None:
        raise ValueError('Require nonempty timezone-naive session dates')
    sched = schedule(dates.min(), dates.max())
    invalid = dates.difference(sched.index)
    if len(invalid):
        raise ValueError('Non-session dates: ' + ', '.join(str(d.date()) for d in invalid))
    return pd.DatetimeIndex(sched.loc[dates, 'close'])


def label_alpaca_daily(frame):
    """Replace vendor session-start timestamps with scheduled close labels.

    This is a research label, not a guarantee of vendor publication latency or
    regular-hours-only aggregation. Retain raw responses for provenance.
    """
    out = frame.copy()
    timestamps = pd.DatetimeIndex(pd.to_datetime(out['timestamp'], utc=True))
    local = timestamps.tz_convert('America/New_York')
    if not (local == local.normalize()).all():
        raise ValueError('Alpaca daily bars must be labeled at New York midnight')
    out['timestamp'] = close_labels(local.tz_localize(None).normalize())
    return out


def audit_daily_sessions(frame, *, start=None, end=None):
    """Check closes and completeness; optional bounds are inclusive session dates.

    Bounds must cover the full dataset. Unspecified bounds check only the span
    present in the file; they cannot detect truncated leading/trailing history.
    """
    idx = pd.DatetimeIndex(frame.index)
    if idx.empty or idx.tz is None or idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError('Require nonempty sorted unique timezone-aware daily bars')
    dates = idx.tz_convert('America/New_York').tz_localize(None).normalize()
    if dates.has_duplicates:
        raise ValueError('More than one daily bar per session')
    lo = pd.Timestamp(start) if start is not None else dates.min()
    hi = pd.Timestamp(end) if end is not None else dates.max()
    sched = schedule(lo, hi)
    if (dates < lo).any() or (dates > hi).any():
        raise ValueError('Dataset outside requested session-date bounds')
    missing = sched.index.difference(dates)
    unexpected = dates.difference(sched.index)
    valid = dates.isin(sched.index)
    wrong_close = [str(idx[i]) for i in range(len(idx))
                   if valid[i] and idx[i] != sched.loc[dates[i], 'close']]
    return {'calendar': 'XNYS', 'calendar_version': xcals.__version__,
            'start_session': str(lo.date()), 'end_session': str(hi.date()),
            'bounds_explicit': start is not None and end is not None,
            'expected_sessions': len(sched), 'observed_sessions': len(dates),
            'missing_sessions': [str(d.date()) for d in missing],
            'unexpected_sessions': [str(d.date()) for d in unexpected],
            'wrong_close_timestamps': wrong_close,
            'passed': not (len(missing) or len(unexpected) or len(wrong_close))}
