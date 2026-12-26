"""Five-slot daily breakout in the configured US Moomoo simulator only."""
from __future__ import annotations
import argparse,hashlib,json,sqlite3,socket,time
from contextlib import closing
from datetime import timedelta,datetime,timezone
from decimal import Decimal as D,ROUND_CEILING,ROUND_FLOOR
from pathlib import Path
import pandas as pd
import numpy as np
from bot.monthly_momentum_signal_worker import ROOT,ET,CODE,fresh_watchlist,check_names,read_key,atomic
from bot.monthly_momentum_paper_worker import Simulator,state_new,reconcile,fee_cushion,STOP_STATUSES,whole,money,process_lock
from research.massive_data import Client,fetch_daily
from research.session_calendar import schedule
from bot.morning_five_candidates import morning_five, extend

CAP=D("500.00")
TOTAL=D("3000.00")
CENT=D(".01")
STRATEGY="QV3_BREAKOUT_55_20_TOP5"
SLOTS=5
PREFIX="QV3BO-"

def reference(day,sym,side):
 return PREFIX+hashlib.sha256(f"{day}|{sym}|{side}".encode()).hexdigest()[:23]

def read_row(frame,expected):
 cols=["open","high","low","close"]
 idx=pd.DatetimeIndex(pd.to_datetime(frame["date"],errors="raise")).normalize()
 if idx.has_duplicates or idx.tz is not None:raise ValueError("invalid date labels")
 f=frame.set_axis(idx)[cols].reindex(expected).astype(float)
 finite=np.isfinite(f).all(axis=1)
 sane=(f.low>0)&(f.low<=f[["open","close"]].min(axis=1))&(f.high>=f[["open","close"]].max(axis=1))
 ok=finite&sane
 if not ok.iloc[-21:].all():raise ValueError("invalid or missing recent bars")
 c=float(f.close.iloc[-1]); low=float(f.low.iloc[-21:-1].min())
 value=dict(close=c,prior_20_low=low,exit_signal=c<low,entry_signal=False,entry_data=False)
 if not ok.all():return value
 hi=float(f.high.iloc[-56:-1].max())
 mom=c/float(f.close.iloc[-127])-1
 return dict(value,prior_55_high=hi,return_126=mom,entry_signal=bool(c>hi and mom>0),entry_data=True)

def screen(watch,held,decision,reader):
 expected=schedule(decision-timedelta(days=420),decision).index[-200:]
 if len(expected)!=200 or expected[-1].date()!=decision:raise ValueError("invalid decision session")
 rows={};errors={}
 for sym in sorted(set(watch)|set(held)):
  try:rows[sym]=read_row(reader(sym),expected)
  except Exception as exc:errors[sym]=type(exc).__name__
 coverage=sum(bool(rows.get(sym,{}).get("entry_data")) for sym in watch)
 ranked=sorted((sym for sym in watch if rows.get(sym,{}).get("entry_signal")),
               key=lambda sym:(-rows[sym]["return_126"],sym))
 ready=len(watch)>0 and coverage*5>=len(watch)*4
 return dict(status="READY" if ready else "ENTRY_BLOCKED_COVERAGE",watchlist=watch,valid=coverage,missing=errors,
  buy_signals=ranked if ready else [],exit_signals=sorted(sym for sym in held if rows.get(sym,{}).get("exit_signal")),
  rows=rows)

def claim(root,day,sym,px):
 db=root/"runtime/paper_allocations/entry_reservations.sqlite3"
 db.parent.mkdir(exist_ok=True,parents=True)
 with closing(sqlite3.connect(db,timeout=8)) as conn,conn:
  conn.execute("CREATE TABLE IF NOT EXISTS claims (session TEXT NOT NULL, worker TEXT NOT NULL, symbol TEXT NOT NULL, limit_price TEXT NOT NULL, PRIMARY KEY(session,worker), UNIQUE(session,symbol))")
  return conn.execute("INSERT OR IGNORE INTO claims VALUES(?,?,?,?)",(day,"BREAKOUT:"+sym,sym,str(px))).rowcount==1

class BreakoutBroker(Simulator):
 def send(self,side,sym,qty,px,ref,day,start,end):
  if not self.enabled or not start<=pd.Timestamp.now(tz="UTC")<end:
   raise ValueError("Paper action outside arm or execution window")
  if not CODE.fullmatch(sym) or sym=="QQQ" or ref!=reference(day,sym,side) or px<=0 or side not in ("BUY","SELL"):
   raise ValueError("Invalid breakout order")
  qty=whole(qty)
  if side=="BUY" and px*qty>CAP:raise ValueError("Order exceeds paper entry cap")
  data=self.ok(self.ctx.place_order(price=float(px),qty=qty,code="US."+sym,
     trd_side=getattr(self.sdk.TrdSide,side),order_type=self.sdk.OrderType.NORMAL,
     trd_env=self.sdk.TrdEnv.SIMULATE,acc_id=self.account,remark=ref,
     time_in_force=self.sdk.TimeInForce.DAY,fill_outside_rth=False,session=self.sdk.Session.NONE))
  oid=str(data.iloc[0]["order_id"]).strip()
  if not oid or oid.lower() in ("none","nan"):raise ValueError("Paper acceptance uncertain")
  return oid

def cycle(s,b,signals,day,start,end,save,reserve,enabled):
 cash,pos,orders=b.snapshot()
 if s["account"] not in (None,b.account_key):raise ValueError("Paper simulator changed")
 s["account"]=b.account_key
 if s["pending"]:
  active={sym:dict(phase="PENDING",ref=v["ref"],entry_day=v["day"]) for sym,v in s["pending"].items()}
  orders=b.recover_missing(dict(active=active),orders)
 reconcile(s,pos,orders)
 if enabled:save(s)
 if signals is None or s["pending"]:return ("MONITORING" if s["pending"] else "RECONCILED"),[]
 if s["month"]!=day:s.update(month=day,attempted={})
 owned=s["positions"]
 if len(owned)>SLOTS:raise ValueError("Breakout ledger exceeds position limit")
 exits=[x for x in signals["exit_signals"] if x in owned and x not in s["attempted"]]
 entries=[x for x in signals["buy_signals"] if x in signals["watchlist"] and x not in owned and x not in s["attempted"]]
 candidates=exits if exits else entries if len(owned)<SLOTS else []
 if not candidates:return "NO_ACTION",[]
 side="SELL" if exits else "BUY"
 live={o["symbol"] for o in orders if o["status"] not in STOP_STATUSES}
 refs={o["remark"] for o in orders}
 now=pd.Timestamp.now(tz="UTC")
 q=b.quotes(candidates,now)
 available=max(D(0),min(money(cash),money(s["cash"])))
 slot=min(CAP,(max(D(0),min(TOTAL,money(s["cash"])+sum(
     money(signals["rows"].get(sym,{}).get("close",0))*qty for sym,qty in owned.items())))/SLOTS).quantize(CENT,rounding=ROUND_FLOOR))
 actions=[]
 for sym in candidates:
  if sym in live or sym not in q or pos.get(sym,0)!=owned.get(sym,0):continue
  if side=="BUY" and len(owned)+len(actions)>=SLOTS:break
  px=money(q[sym]["bid" if side=="SELL" else "ask"]).quantize(CENT,rounding=ROUND_FLOOR if side=="SELL" else ROUND_CEILING)
  if px<=0:continue
  qty=owned[sym] if side=="SELL" else int(slot//px)
  if side=="BUY":
   while qty and px*qty+fee_cushion(qty)>available:qty-=1
  if not qty:continue
  ref=reference(day,sym,side)
  if ref in refs:raise ValueError("Duplicate paper reference blocked")
  if enabled:
   if side=="BUY" and not reserve(day,sym,px):continue
   s["attempted"][sym]=dict(side=side,status="SUBMISSION_UNCERTAIN")
   item=s["pending"][sym]=dict(side=side,qty=qty,limit=str(px),day=day,ref=ref)
   save(s)
   item["id"]=b.send(side,sym,qty,px,ref,day,start,end)
   s["attempted"][sym]["status"]="SUBMITTED"
   save(s)
  if side=="BUY":available-=px*qty+fee_cushion(qty)
  actions.append(dict(symbol=sym,side=side,quantity=qty,limit=str(px)))
  if len(actions)>=4:break
 return ("SUBMITTED" if enabled else "PLAN_ONLY") if actions else "BLOCKED_QUOTES_CONFLICT_OR_CASH",actions

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--paper-execution",action="store_true")
 p.add_argument("--cache",type=Path,help="Historical preview only, no broker access")
 args=p.parse_args(argv)
 if args.cache:
  if args.paper_execution:p.error("Cached signals cannot submit paper orders")
  syms=check_names(json.loads((args.cache/"universe.json").read_text())["symbols"])
  decision=pd.Timestamp("2026-12-11").date()
  x=screen(syms,[],decision,lambda s:pd.read_csv(args.cache/"daily"/f"{s}.csv"))
  print(json.dumps({k:x[k] for k in ("status","valid","buy_signals","exit_signals")}))
  _telemetry('five_stock_breakout',"RETURN_PATH",source_line=140); return 0
 folder=ROOT/"runtime/five_stock_breakout_paper"
 ledger=folder/"ledger.json"
 now=pd.Timestamp.now(tz="UTC")
 day=now.tz_convert(ET).date()
 d=str(day)
 sessions=schedule(day-timedelta(days=10),day)
 if pd.Timestamp(day) not in sessions.index:_telemetry('five_stock_breakout',"RETURN_PATH",source_line=147); return 0
 row=sessions.loc[d]
 decision=sessions.index[-2].date()
 start=row["open"]+pd.Timedelta(minutes=75)
 end=min(row["close"],start+pd.Timedelta(minutes=30))
 with process_lock(folder/"worker.lock"):
  s=json.loads(ledger.read_text()) if ledger.exists() else state_new()
  if s["version"]!=1:raise ValueError("Unknown breakout ledger")
  if not s["pending"] and not start<=now<end:_telemetry('five_stock_breakout',"RETURN_PATH",source_line=155); return 0
  b=None
  signals=None
  at=lambda:datetime.now(timezone.utc).isoformat()
  try:
   if start<=now<end:
    f=folder/f"signals_{d}.json"
    if f.exists():
     signals=json.loads(f.read_text())
     if signals["strategy"]!=STRATEGY or signals["decision"]!=str(decision) or signals["session"]!=d:
      raise ValueError("Official daily signal date or rule mismatch")
    else:
     additions=[]
     watchlist_error=None
     try:watch,additions=extend(fresh_watchlist(),morning_five(ROOT,folder,day,decision))
     except Exception as exc:
      watch=[]  # Existing owned positions can still be screened for exits.
      watchlist_error=type(exc).__name__
      _telemetry("five_stock_breakout","WATCHLIST_UNAVAILABLE",reason=watchlist_error)
     client=Client(read_key(ROOT))
     signals=screen(watch,s["positions"],decision,
        lambda sym:fetch_daily(client,sym,decision-timedelta(days=420),decision,True))
     signals.update(watchlist_error=watchlist_error,morning_five_added=additions,strategy=STRATEGY,decision=str(decision),session=d,generated_at=at(),order_submission=False)
     if args.paper_execution:atomic(f,signals)
   if signals and not signals["buy_signals"] and not s["positions"] and not s["pending"]:
    if args.paper_execution:
     atomic(folder/"latest.json",dict(status=signals["status"]+"_NO_ENTRIES",at=at(),mode="SIMULATE",
      watchlist=len(signals["watchlist"]),valid=signals["valid"],positions={},pending=0,actions=[]))
     _telemetry('five_stock_breakout',"STATUS",report=dict(status=signals['status'] + '_NO_ENTRIES', at=at(), mode='SIMULATE', watchlist=len(signals['watchlist']), valid=signals['valid'], positions={}, pending=0, actions=[]))
    _telemetry('five_stock_breakout',"RETURN_PATH",source_line=177); return 0
   with socket.create_connection(("127.0.0.1",11111),2):pass
   b=BreakoutBroker(args.paper_execution)
   while True:
    now=pd.Timestamp.now(tz="UTC")
    active=signals if start<=now<end else None
    status,actions=cycle(s,b,active,d,start,end,lambda v:atomic(ledger,v),
                  lambda dd,sym,px:claim(ROOT,dd,sym,px),args.paper_execution)
    data=dict(status=status,at=at(),mode="SIMULATE" if args.paper_execution else "READ_ONLY",
      strategy=STRATEGY,watchlist=len(signals["watchlist"]) if signals else None,
      valid=signals["valid"] if signals else None,buy_signal_count=len(signals["buy_signals"]) if signals else None,
      allocation=str(TOTAL),max_trade=str(CAP),positions=s["positions"],pending=len(s["pending"]),actions=actions)
    if args.paper_execution:atomic(folder/"latest.json",data); _telemetry('five_stock_breakout',"STATUS",report=data)
    print(json.dumps(data),flush=True)
    if not args.paper_execution or active is None or status in ("NO_ACTION","RECONCILED"):break
    time.sleep(35)
   _telemetry('five_stock_breakout',"RETURN_PATH",source_line=193); return 0
  except Exception as exc:
   out=dict(status="BLOCKED_NO_ORDER_RETRY",reason=type(exc).__name__,mode="SIMULATE",at=at(),pending=len(s["pending"]))
   if args.paper_execution:atomic(folder/"latest.json",out); _telemetry('five_stock_breakout',"STATUS",report=out)
   print(json.dumps(out),flush=True)
   _telemetry('five_stock_breakout',"RETURN_PATH",source_line=198); return 2
  finally:
   if b:b.close()

from bot.worker_telemetry import event as _telemetry, run as _logged_run

if __name__=="__main__":raise SystemExit(_logged_run('five_stock_breakout',main))
