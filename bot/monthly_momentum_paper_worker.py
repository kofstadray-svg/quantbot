"""Monthly Momentum paper execution; only the configured Moomoo SIMULATE account."""
from __future__ import annotations
import argparse,hashlib,json,re,socket,sqlite3,time
from contextlib import closing
from datetime import datetime,timedelta,timezone
from decimal import Decimal as D,ROUND_CEILING,ROUND_FLOOR
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
from bot.monthly_momentum_signal_worker import ROOT,ET,VERSION,SOURCE,CODE,current_plan,check_names,atomic
from bot.paper_support import MoomooPaper
from bot.paper_support import Broker,TERMINAL,whole,money,process_lock
from research.session_calendar import schedule

BUDGET=D("3000.00")
CENT=D(".01")
PER_SLOT=(BUDGET/15).quantize(CENT,rounding=ROUND_FLOOR)
PREFIX="QV3MM-"
STOP_STATUSES=TERMINAL|{"CANCELED_PART","CANCELED_ALL"}

def state_new():
 return dict(version=1,account=None,cash=str(BUDGET),positions={},pending={},attempted={},month=None,targets=None)

def ref_for(day,symbol,side):
 return PREFIX+hashlib.sha256(f"{day}|{symbol}|{side}".encode()).hexdigest()[:23]

def fee_cushion(q):
 return D("2.50")+D(".01")*q

def targets_from(report,day,decision):
 if not (decision and report.get("version")==VERSION and report.get("mode")=="MONTHLY_SIGNAL_ONLY"
          and report.get("source")==SOURCE and report.get("status") in ("READY","READY_NO_QUALIFIERS")
          and report.get("rebalance_session")==str(day) and report.get("decision_session")==str(decision)
          and report.get("orders_enabled") is False):raise ValueError("Fresh official monthly signal required")
 names=check_names(report.get("watchlist"))
 rows=report.get("targets")
 if not isinstance(rows,list) or len(rows)>15 or report.get("requested")!=len(names):
  raise ValueError("Invalid monthly rank list")
 valid=whole(report.get("valid"),0)
 qualified=whole(report.get("qualified"),0)
 if not (len(names)>=valid>=qualified>=len(rows) and valid*5>=len(names)*4
         and len(rows)==min(15,qualified)):raise ValueError("Inadequate or inconsistent signal coverage")
 syms=[]
 for i,row in enumerate(rows,1):
  sym=row.get("symbol")
  if (sym not in names or sym in syms or row.get("rank")!=i or
      not abs(money(row.get("target_weight"))-D(1)/15)<D(".00001")
      or not money(row["return_126"])>0 or not money(row["close"])>money(row["sma200"])):
   raise ValueError("Invalid symbol, rank, or monthly weight")
  syms.append(sym)
 return syms

def claim(root,day,sym,px):
 db=root/"runtime/paper_allocations/entry_reservations.sqlite3"
 db.parent.mkdir(exist_ok=True,parents=True)
 with closing(sqlite3.connect(db,timeout=8)) as conn, conn:
  conn.execute("CREATE TABLE IF NOT EXISTS claims (session TEXT NOT NULL, worker TEXT NOT NULL, symbol TEXT NOT NULL, limit_price TEXT NOT NULL, PRIMARY KEY(session,worker), UNIQUE(session,symbol))")
  return conn.execute("INSERT OR IGNORE INTO claims VALUES(?,?,?,?)",(day,"MONTHLY_MOMENTUM:"+sym,sym,str(px))).rowcount==1

def latest_attempted(s,sym):
 return sym in s["attempted"]

def reconcile(s,positions,orders):
 for sym,item in list(s["pending"].items()):
  matches=[o for o in orders if o["remark"]==item["ref"]]
  if len(matches)!=1:raise ValueError("Paper order reference not yet uniquely reconciled")
  r=matches[0]
  if (r["symbol"]!=sym or r["side"]!=item["side"] or not r["id"]
      or r["qty"]!=item["qty"] or (item.get("id") and r["id"]!=item["id"])):
   raise ValueError("Paper order ID, symbol, side or size mismatch")
  q=whole(r["dealt"],0)
  if q>item["qty"]:raise ValueError("Unexpected paper fill size")
  held=whole(positions.get(sym,0),0)
  old=s["positions"].get(sym,0)
  new=old+q if item["side"]=="BUY" else old-q
  if r["status"] not in STOP_STATUSES:
   if not min(old,new)<=held<=max(old,new):raise ValueError("Unexplained position during pending order")
   continue
  if (r["status"]=="FILLED_ALL" and q!=item["qty"]) or new<0:
   raise ValueError("Invalid terminal fill")
  if held!=new:raise ValueError("Waiting for matching paper position after fill")
  if q:
   avg=money(r["avg"])
   px=money(item["limit"])
   if avg<=0 or (item["side"]=="BUY" and avg>px) or (item["side"]=="SELL" and avg<px):
    raise ValueError("Paper fill outside limit")
   change=avg*q*(1 if item["side"]=="SELL" else -1)-fee_cushion(q)
   s["cash"]=str(money(s["cash"])+change)
  if new:s["positions"][sym]=new
  else:s["positions"].pop(sym,None)
  s["attempted"][sym].update(status=r["status"],filled=q)
  del s["pending"][sym]
 for sym,q in s["positions"].items():
  if sym not in s["pending"] and positions.get(sym,0)!=q:
   raise ValueError("Owned paper shares differ from broker; no orders")

def size(s,syms,quotes):
 if any(sym not in quotes for sym in s["positions"]):raise ValueError("Stale quote on existing holding")
 equity=max(D(0),min(BUDGET,money(s["cash"])+sum(money(quotes[sym]["bid"])*qty for sym,qty in s["positions"].items())))
 slot=min(PER_SLOT,(equity/15).quantize(CENT,rounding=ROUND_FLOOR))
 counts={}
 for sym in syms:
  if sym not in quotes:
   if sym in s["positions"]:counts[sym]=s["positions"][sym]
   continue
  px=money(quotes[sym]["ask"]).quantize(CENT,rounding=ROUND_CEILING)
  if px>0:counts[sym]=int(slot//px)
 return counts

class Simulator(Broker):
 def __init__(self,enabled=False):
  binding=ROOT/"runtime/moomoo_paper_sleeves_account.json"
  expected=None
  if binding.exists():
   info=json.loads(binding.read_text(encoding="utf-8"))
   expected=info["key"]
   if info["mode"]!="SIMULATE" or not isinstance(expected,str) or not re.fullmatch(r"[0-9a-f]{64}",expected):
    raise ValueError("Invalid paper account binding")
  super().__init__(armed=False,expected_account_key=expected)
  self.enabled=enabled
  try:self.quote=self.sdk.OpenQuoteContext(host="127.0.0.1",port=11111)
  except BaseException:super().close();raise
  self.RET_OK=self.sdk.RET_OK
 def quotes(self,syms,now):
  return MoomooPaper.quote_symbols(self,syms,now,max_spread=.02) if syms else {}
 def send(self,side,sym,qty,px,ref,day,window_start,window_end):
  if not self.enabled or not window_start<=pd.Timestamp.now(tz="UTC")<window_end:
   raise ValueError("Paper action outside arm or execution window")
  if not CODE.fullmatch(sym) or sym=="QQQ" or ref!=ref_for(day,sym,side) or px<=0 or side not in ("BUY","SELL"):
   raise ValueError("Invalid paper order shape")
  qty=whole(qty)
  if side=="BUY" and px*qty>PER_SLOT:raise ValueError("Order exceeds slot budget")
  data=self.ok(self.ctx.place_order(price=float(px),qty=qty,code="US."+sym,
    trd_side=getattr(self.sdk.TrdSide,side),order_type=self.sdk.OrderType.NORMAL,
    trd_env=self.sdk.TrdEnv.SIMULATE,acc_id=self.account,remark=ref,
    time_in_force=self.sdk.TimeInForce.DAY,fill_outside_rth=False,session=self.sdk.Session.NONE))
  oid=str(data.iloc[0]["order_id"]).strip()
  if not oid or oid.lower() in ("none","nan"):raise ValueError("Paper order acceptance uncertain")
  return oid
 def close(self):
  try:self.quote.close()
  finally:super().close()

def step(s,b,syms,day,wstart,wend,save,reserve,enabled=True):
 cash,positions,orders=b.snapshot()
 if s["account"] not in (None,b.account_key):raise ValueError("Paper account identity changed")
 s["account"]=b.account_key
 if s["pending"]:
  pend={sym:dict(phase="PENDING",ref=v["ref"],entry_day=v["day"]) for sym,v in s["pending"].items()}
  orders=b.recover_missing(dict(active=pend),orders)
 reconcile(s,positions,orders)
 if enabled:save(s)
 if syms is None or s["pending"]:return "MONITORING" if s["pending"] else "RECONCILED",[]
 if s["month"]!=day:
  s.update(month=day,attempted={},targets=None)
 now=pd.Timestamp.now(tz="UTC")
 quotes=b.quotes(sorted(set(syms)|set(s["positions"])),now)
 if s["targets"] is None:s["targets"]=size(s,syms,quotes)
 if enabled:save(s)
 tar=s["targets"]
 orders_live={o["symbol"] for o in orders if o["status"] not in STOP_STATUSES}
 refs={o["remark"] for o in orders}
 sells=[sym for sym,q in sorted(s["positions"].items()) if q>tar.get(sym,0) and not latest_attempted(s,sym)]
 buys=[sym for sym in syms if tar.get(sym,0)>s["positions"].get(sym,0) and not latest_attempted(s,sym)]
 phase, candidates=("SELL",sells) if sells else ("BUY",buys)
 sent=[]; available=min(money(cash),money(s["cash"]))
 for sym in candidates:
  if sym in orders_live or positions.get(sym,0)!=s["positions"].get(sym,0) or sym not in quotes:
   continue
  held=s["positions"].get(sym,0)
  px=money(quotes[sym]["bid" if phase=="SELL" else "ask"]).quantize(CENT,rounding=ROUND_FLOOR if phase=="SELL" else ROUND_CEILING)
  if px<=0:continue
  qty=abs(tar.get(sym,0)-held)
  if phase=="BUY":
   qty=min(qty,max(0,int(PER_SLOT//px)-held))
   while qty and px*qty+fee_cushion(qty)>available:qty-=1
  if not qty:continue
  ref=ref_for(day,sym,phase)
  if ref in refs:raise ValueError("Duplicate broker reference; refusing submission")
  data=dict(symbol=sym,side=phase,qty=qty,limit=str(px),day=day,ref=ref)
  if enabled:
   if phase=="BUY" and not reserve(day,sym,px):continue
   s["attempted"][sym]=dict(side=phase,status="SUBMISSION_UNCERTAIN")
   s["pending"][sym]=data.copy()
   save(s)
   oid=b.send(phase,sym,qty,px,ref,day,wstart,wend)
   s["pending"][sym]["id"]=oid
   s["attempted"][sym]["status"]="SUBMITTED"
   save(s)
  available-=px*qty+fee_cushion(qty) if phase=="BUY" else D(0)
  sent.append({k:data[k] for k in ("symbol","side","qty","limit")})
  if len(sent)>=4:break
 return ("SUBMITTED" if enabled else "PLAN_ONLY") if sent else ("NO_ORDERS" if not candidates else "WAITING_GATES"),sent

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--paper-execution",action="store_true")
 a=p.parse_args(argv)
 root=ROOT
 folder=root/"runtime/monthly_momentum_research"
 ledger=folder/"paper_ledger.json"
 now=pd.Timestamp.now(tz="UTC")
 day=now.tz_convert(ET).date()
 d=str(day)
 cal=schedule(day,day)
 if cal.empty:_telemetry('monthly_momentum',"RETURN_PATH",source_line=206); return 0
 dec=current_plan(day)
 opened,closed=cal.iloc[0][["open","close"]]
 wstart,wend=opened+pd.Timedelta(minutes=30),min(closed,opened+pd.Timedelta(minutes=70))
 with process_lock(folder/"paper_worker.lock"):
  s=json.loads(ledger.read_text()) if ledger.exists() else state_new()
  if s["version"]!=1:raise ValueError("Unknown monthly paper ledger")
  if not s["pending"] and not (dec and wstart<=now<wend):_telemetry('monthly_momentum',"RETURN_PATH",source_line=213); return 0
  b=None
  try:
   with socket.create_connection(("127.0.0.1",11111),2):pass
   b=Simulator(a.paper_execution)
   while True:
    now=pd.Timestamp.now(tz="UTC")
    syms=None
    if dec and wstart<=now<wend:
     path=folder/f"targets_{d}.json"
     data=json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
     try:syms=targets_from(data,day,dec)
     except ValueError:
      if not s["pending"]:raise
    status,actions=step(s,b,syms,d,wstart,wend,lambda v:atomic(ledger,v),
               lambda dd,sym,px:claim(root,dd,sym,px),a.paper_execution)
    log=dict(status=status,at=now.isoformat(),mode="SIMULATE" if a.paper_execution else "READ_ONLY",
             allocation_usd=str(BUDGET),maximum_initial_slot_usd=str(PER_SLOT),positions=s["positions"],
             pending=len(s["pending"]),actions=actions)
    if a.paper_execution:atomic(folder/"paper_latest.json",log); _telemetry('monthly_momentum',"STATUS",report=log)
    print(json.dumps(log),flush=True)
    if not a.paper_execution or syms is None or status=="NO_ORDERS":break
    if pd.Timestamp.now(tz="UTC")>=wend:break
    time.sleep(35)
   _telemetry('monthly_momentum',"RETURN_PATH",source_line=237); return 0
  except Exception as exc:
   out=dict(status="BLOCKED_NO_RETRY_ORDER",reason=type(exc).__name__,at=now.isoformat(),
            mode="SIMULATE" if a.paper_execution else "READ_ONLY",pending=len(s["pending"]))
   if a.paper_execution:atomic(folder/"paper_latest.json",out); _telemetry('monthly_momentum',"STATUS",report=out)
   print(json.dumps(out),flush=True)
   _telemetry('monthly_momentum',"RETURN_PATH",source_line=243); return 2
  finally:
   if b:b.close()

from bot.worker_telemetry import event as _telemetry, run as _logged_run

if __name__=="__main__":raise SystemExit(_logged_run('monthly_momentum',main))
