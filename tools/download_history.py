"""Download licensed historical bars locally; never submits broker orders."""
import json
from datetime import date
from pathlib import Path
from bot.monthly_momentum_signal_worker import ROOT,read_key
from research.massive_data import Client,fetch_daily

def main():
 evidence=json.loads((ROOT/'reports/backtests.json').read_text())['results.json']
 out=ROOT/'backtest-data';(out/'daily').mkdir(parents=True,exist_ok=True)
 client=Client(read_key(ROOT));fail=[]
 for sym in evidence['universe']:
  try:
   frame=fetch_daily(client,sym,date(2020,10,20),date(2026,12,17),True)
   frame.to_csv(out/'daily'/f'{sym}.csv',index=False)
  except Exception:fail.append(sym)
 (out/'universe.json').write_text(json.dumps({'symbols':evidence['universe']}))
 (out/'coverage.json').write_text(json.dumps({'requested_start':'2020-10-20','end':'2026-12-17','roster':evidence['universe'],'failed':fail}))
 if fail:raise SystemExit('Incomplete download; inspect local coverage.json. Replay will refuse failures.')
 print('Historical inputs saved locally. Vendor revisions may change replay results.')
if __name__=='__main__':main()
