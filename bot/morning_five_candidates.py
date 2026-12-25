"""Validated same-session Morning Five additions for paper signal generation."""
import json
import re
from pathlib import Path

CODE = re.compile(r"[A-Z][A-Z0-9.]{0,9}")

def morning_five(root, folder, session, decision):
    # Both files must be independently readable and match the dated publication.
    try:
        archive = Path(root)/"runtime"/"morning_five_research"/str(session)/"published.json"
        a = json.loads(archive.read_text(encoding="utf-8"))
        b = json.loads((Path(folder)/"morning_five_research.json").read_text(encoding="utf-8"))
        if a != b or a.get("session") != str(session) or a.get("price_session") != str(decision):
            return []
        if (a.get("mode") != "RESEARCH_ONLY" or a.get("orders_enabled") is not False
                or a.get("source") != "MASSIVE_NYSE_NASDAQ_COMMON_STOCKS"):
            return []
        rows = a["picks"]
        if not isinstance(rows, list) or len(rows) > 5:
            return []
        seen = set()
        result = []
        for row in rows:
            code = row["symbol"]
            status = row["status"]
            if not isinstance(code,str) or not CODE.fullmatch(code) or code in seen or status not in {"WATCH","WAIT","PASS"}:
                return []
            seen.add(code)
            if status != "PASS" and code != "QQQ":
                result.append(code)
        return result
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, AttributeError):
        return []

def extend(base, picks):
    have = set(base)
    if not have:
        return [], []
    added = [s for s in picks if s not in have][:max(0,90-len(have))]
    return sorted(have | set(added)), added
