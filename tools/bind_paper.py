"""Bind a fresh checkout to one verified simulator; never prints account IDs."""
import hashlib,json
from pathlib import Path

def main():
 import moomoo as sdk
 root=Path(__file__).resolve().parents[1]
 target=root/'runtime/moomoo_paper_sleeves_account.json'
 if target.exists():raise SystemExit('Existing binding retained; inspect locally before changing it.')
 ctx=sdk.OpenSecTradeContext(filter_trdmarket=sdk.TrdMarket.US,host='127.0.0.1',port=11111,security_firm=sdk.SecurityFirm.FUTUINC)
 try:
  rc,rows=ctx.get_acc_list()
  if rc!=sdk.RET_OK:raise SystemExit('Account lookup failed')
  ids=[int(r['acc_id']) for _,r in rows.iterrows() if str(r['trd_env']).upper()=='SIMULATE' and 'US' in str(r['trdmarket_auth']).upper() and 'STOCK_AND_OPTION' in str(r['sim_acc_type']).upper() and str(r.get('acc_status','')).upper()=='ACTIVE']
  if len(ids)!=1:raise SystemExit('Require exactly one active US stock/option simulator')
  target.parent.mkdir(parents=True,exist_ok=True)
  with target.open('x') as f:json.dump({'mode':'SIMULATE','key':hashlib.sha256(str(ids[0]).encode()).hexdigest()},f)
  print('Local simulator binding saved. No orders submitted.')
 finally:ctx.close()
if __name__=='__main__':main()
