"""Export allowlisted status fields only. Review the output before publishing."""
import json
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
FILES={'Monthly Momentum':'runtime/monthly_momentum_research/paper_latest.json','Five-Stock Breakout':'runtime/five_stock_breakout_paper/latest.json'}
# Map known statuses rather than publishing arbitrary error or account text.
SAFE={'NO_ACTION','NO_ORDERS','SUBMITTED','MONITORING','RECONCILED','WAITING_GATES','PLAN_ONLY','READY_NO_ENTRIES','BLOCKED_QUOTES_CONFLICT_OR_CASH','BLOCKED_NO_ORDER_RETRY','BLOCKED_NO_RETRY_ORDER','RESET_FROM_VERIFIED_SIMULATE'}
def main():
 rows=[]
 for name,path in FILES.items():
  try:
   x=json.loads((ROOT/path).read_text())
   stamp=datetime.fromisoformat(x['at'])
   if stamp.tzinfo is None:raise ValueError('Timezone required')
   pending=x.get('pending')
   if isinstance(pending,bool) or not isinstance(pending,int) or pending<0:pending=None
   rows.append({'name':name,'mode':'PAPER TEST ONLY','status':x['status'] if x.get('status') in SAFE else 'REVIEW_LOCAL_REPORT','as_of':stamp.isoformat(),'pending':pending,'review':'Sanitized snapshot. Verify private logs and broker separately.'})
  except Exception:
   rows.append({'name':name,'mode':'PAPER TEST ONLY','status':'UNAVAILABLE','as_of':None,'pending':None,'review':'Missing or invalid local report.'})
 out={'published_on':datetime.now(timezone.utc).date().isoformat(),'live_trading':'DISABLED','feed':'SANITIZED_SAVED_SNAPSHOT','workers':rows}
 (ROOT/'dashboard/status.json').write_text(json.dumps(out,indent=2))
 print('Dashboard snapshot exported; review before committing.')
if __name__=='__main__':main()
