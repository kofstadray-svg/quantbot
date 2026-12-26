"""Generate long-only monthly portfolio targets. No trade context, no orders."""
from __future__ import annotations
import argparse,json,os,re,socket,sys,tempfile
from datetime import date,datetime,timedelta,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from research.massive_data import Client,fetch_daily
from research.session_calendar import schedule
from bot.morning_five_candidates import morning_five, extend

ROOT=Path(__file__).resolve().parents[1]
ET="America/New_York"
VERSION="QV3_MONTHLY_MOMENTUM_126_SMA200_TOP15_SIGNAL_1"
SLOTS=15
CODE=re.compile(r"[A-Z][A-Z0-9.]{0,9}")
SOURCE="MOOMOO_WATCHLIST_ALL"

def read_key(root):
    k=os.environ.get("MASSIVE_API_KEY","").strip()
    if k:return k
    try:
        with (root/".env").open(encoding="utf-8-sig") as f:
            for line in f:
                name,_,val=line.partition("=")
                if name.strip()=="MASSIVE_API_KEY":return val.strip().strip("\"'")
    except OSError:pass
    return ""

def check_names(items):
    if (not isinstance(items,list) or not (1<=len(items)<=90)
            or any(not isinstance(s,str) or not CODE.fullmatch(s) or s=="QQQ" for s in items)
            or len(set(items))!=len(items)):
        raise ValueError("invalid watchlist")
    return sorted(items)

def fresh_watchlist():
    from moomoo import OpenQuoteContext,RET_OK
    with socket.create_connection(("127.0.0.1",11111),2): pass
    q=OpenQuoteContext(host="127.0.0.1",port=11111)
    try:
        rc,x=q.get_user_security("All")
        if rc!=RET_OK:raise RuntimeError("Moomoo All watchlist unavailable")
        names=sorted({c[3:] for c,kind in zip(x["code"],x["stock_type"])
                      if str(kind).upper().rsplit(".",1)[-1] in {"STOCK","ETF"}
                      and isinstance(c,str) and c.startswith("US.") and CODE.fullmatch(c[3:])
                      and c!="US.QQQ"})
        return check_names(names)
    finally:q.close()

def frame_score(frame,expected):
    if frame is None:raise ValueError("FETCH_FAILED")
    if not {"date","open","high","low","close"}.issubset(frame.columns):raise ValueError("SCHEMA")
    idx=pd.DatetimeIndex(pd.to_datetime(frame["date"],errors="raise")).normalize()
    if idx.tz is not None or idx.has_duplicates:raise ValueError("INVALID_DATES")
    f=frame.set_axis(idx)[["open","high","low","close"]].sort_index()
    f=f.reindex(expected)
    if pd.isna(f.iloc[-1]).any():raise ValueError("LATEST_BAR_MISSING")
    if len(f)<200 or f.isna().any().any():raise ValueError("INCOMPLETE_200_SESSIONS")
    a=f.to_numpy(dtype=float)
    if (not np.isfinite(a).all() or (a<=0).any() or
            (a[:,1]<np.maximum(a[:,0],a[:,3])).any() or (a[:,2]>np.minimum(a[:,0],a[:,3])).any()):
        raise ValueError("INVALID_PRICES")
    c=f["close"]
    ma=float(c.mean())
    last=float(c.iloc[-1])
    mom=last/float(c.iloc[-127])-1
    return dict(close=last,sma200=ma,return_126=mom,qualifies=bool(last>ma and mom>0))

def current_plan(day):
    start=day.replace(day=1)
    past=schedule(day-timedelta(days=420),day)
    first=past.loc[str(start):str(day)]
    if len(first)!=1 or first.index[0]!=pd.Timestamp(day):return None
    return past.index[past.index<pd.Timestamp(day)][-1].date()

def previous_build(day):
    cal=schedule(day-timedelta(days=40),day+timedelta(days=40))
    ms=cal.index[(cal.index>pd.Timestamp(day)) & (cal.index.month!=day.month)]
    return ms[0].date()

def report(names,decision,signal_session,reader,mode):
    cal=schedule(decision-timedelta(days=420),decision)
    expected=cal.index[-200:]
    if len(expected)!=200 or expected[-1].date()!=decision:raise ValueError("Need a completed exchange session")
    rows=[];bad={}
    for sym in names:
        try:row=frame_score(reader(sym),expected)
        except Exception as exc:
            err=str(exc)
            allowed={"FETCH_FAILED","SCHEMA","INVALID_DATES","LATEST_BAR_MISSING","INCOMPLETE_200_SESSIONS","INVALID_PRICES"}
            bad[sym]=err if err in allowed else type(exc).__name__
            continue
        rows.append(dict(symbol=sym,**row))
    ranked=sorted((r for r in rows if r["qualifies"]),key=lambda r:(-r["return_126"],r["symbol"]))
    good=len(rows)*5>=len(names)*4 and len(rows)>0
    status=("READY" if ranked else "READY_NO_QUALIFIERS") if good else "BLOCKED_DATA_COVERAGE"
    top=[dict(r,rank=i+1,target_weight=1/SLOTS) for i,r in enumerate(ranked[:SLOTS])] if good else []
    return dict(version=VERSION,status=status,mode=mode,source=SOURCE,orders_enabled=False,
        decision_session=str(decision),rebalance_session=str(signal_session),generated_at_utc=datetime.now(timezone.utc).isoformat(),
        requested=len(names),valid=len(rows),qualified=len(ranked),watchlist=names,missing=bad,targets=top,
        target_cash_weight=1-len(top)/SLOTS if good else None,
        instructions="Long-only target weights, not immediate orders. Compare with prior targets (not broker positions).")

def atomic(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",delete=False,dir=path.parent) as f:
        json.dump(data,f,indent=2,allow_nan=False)
        tmp=Path(f.name)
    try:os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--cache",type=Path,help="Historical cache only; no Moomoo or market-data requests")
    p.add_argument("--decision",type=date.fromisoformat,help="Completed signal date for cached reports")
    p.add_argument("--preview",action="store_true",help="Label a cached report indicative rather than monthly")
    args=p.parse_args(argv)
    folder=args.root/"runtime/monthly_momentum_research"
    additions=[]
    if args.cache:
        if args.decision is None:p.error("--decision is required with --cache")
        u=json.loads((args.cache/"universe.json").read_text())
        names=check_names(u["symbols"])
        decision=args.decision
        session=previous_build(decision)
        if not args.preview and current_plan(session)!=decision:p.error("Need the prior month-end session or use --preview")
        mode="INDICATIVE_PREVIEW" if args.preview else "HISTORICAL_MONTHLY_TARGETS"
        def reader(sym):return pd.read_csv(args.cache/"daily"/f"{sym}.csv")
    else:
        if args.decision or args.preview:p.error("Overrides are permitted only in cached research")
        day=datetime.now(timezone.utc)
        day=pd.Timestamp(day).tz_convert(ET).date()
        decision=current_plan(day)
        if decision is None:
            print("NO_MONTHLY_REBALANCE_TODAY")
            return 0
        session=day
        mode="MONTHLY_SIGNAL_ONLY"
        dated=folder/f"targets_{session}.json"
        if dated.exists():
            prev=json.loads(dated.read_text())
            if prev.get("status") in {"READY","READY_NO_QUALIFIERS"}:
                print("ALREADY_PUBLISHED")
                return 0
        try:
            names,additions=extend(fresh_watchlist(),morning_five(args.root,folder,session,decision))
            client=Client(read_key(args.root))
        except Exception as exc:
            err=dict(status="BLOCKED_INPUT_UNAVAILABLE",reason=type(exc).__name__,orders_enabled=False,
                     rebalance_session=str(session),generated_at_utc=datetime.now(timezone.utc).isoformat())
            atomic(folder/"latest.json",err)
            print(err["status"])
            return 2
        def reader(sym):return fetch_daily(client,sym,decision-timedelta(days=420),decision,True)
    data=report(names,decision,session,reader,mode)
    data["morning_five_added"]=additions
    base=(f"preview_{decision}" if args.preview else
          f"historical_targets_{session}" if args.cache else f"targets_{session}")
    atomic(folder/f"{base}.json",data)
    if not args.cache:atomic(folder/"latest.json",data)
    print(json.dumps({k:data[k] for k in ("status","mode","decision_session","rebalance_session",
        "requested","valid","qualified","targets","target_cash_weight")}),flush=True)
    return 0 if data["status"].startswith("READY") else 2

if __name__=="__main__":raise SystemExit(main())
