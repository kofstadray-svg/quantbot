import importlib,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from decimal import Decimal as D
import numpy as np
import pandas as pd
from bot.monthly_momentum_signal_worker import frame_score
from bot.five_stock_breakout_paper_worker import read_row
from bot.monthly_momentum_paper_worker import reconcile
from bot.paper_support import Broker,MoomooPaper

class StrategyTests(unittest.TestCase):
 def bars(self):
  dates=pd.bdate_range('2025-01-01',periods=200)
  c=np.arange(100,300,dtype=float)
  return pd.DataFrame(dict(date=dates,open=c,high=c+1,low=c-1,close=c)),dates
 def test_monthly_completed_bar_and_missing_coverage(self):
  f,dates=self.bars();r=frame_score(f,dates)
  self.assertTrue(r['qualifies']);self.assertAlmostEqual(r['return_126'],299/173-1)
  f.loc[199,'close']=np.nan
  with self.assertRaises(ValueError):frame_score(f,dates)
 def test_breakout_excludes_signal_bar_high(self):
  f,dates=self.bars();f.loc[199,['close','open','high','low']]=[400,400,500,399]
  r=read_row(f,dates);self.assertTrue(r['entry_signal']);self.assertEqual(r['prior_55_high'],299)
 def test_breakdown_excludes_signal_bar_low(self):
  f,dates=self.bars();f.loc[199,['close','open','high','low']]=[200,200,201,1]
  r=read_row(f,dates);self.assertTrue(r['exit_signal']);self.assertEqual(r['prior_20_low'],278)
 def test_terminal_order_requires_matching_holding(self):
  s={'pending':{'ABC':{'ref':'test','side':'BUY','qty':1,'id':'id','limit':'10'}},'positions':{},'cash':'100','attempted':{'ABC':{}}}
  orders=[dict(remark='test',symbol='ABC',side='BUY',id='id',qty=1,dealt=1,status='FILLED_ALL',avg=10)]
  with self.assertRaises(ValueError):reconcile(s,{},orders)
  reconcile(s,{'ABC':1},orders)
  self.assertEqual(s['positions'],{'ABC':1});self.assertEqual(s['pending'],{})

class AdapterTests(unittest.TestCase):
 def test_real_account_is_rejected(self):
  closed=[]
  class Context:
   def __init__(self,**kwargs):pass
   def get_acc_list(self):return 0,pd.DataFrame([dict(acc_id=123,trd_env='REAL',trdmarket_auth='US',sim_acc_type='STOCK_AND_OPTION',acc_status='ACTIVE')])
   def close(self):closed.append(True)
  sdk=types.SimpleNamespace(OpenSecTradeContext=Context,TrdMarket=types.SimpleNamespace(US='US'),SecurityFirm=types.SimpleNamespace(FUTUINC='FUTUINC'),RET_OK=0)
  with patch.dict(sys.modules,{'moomoo':sdk}):
   with self.assertRaises(RuntimeError):Broker(expected_account_key='0'*64)
  self.assertTrue(closed)
 def test_missing_binding_rejects_simulator(self):
  class Context:
   def __init__(self,**kwargs):pass
   def get_acc_list(self):return 0,pd.DataFrame([dict(acc_id=123,trd_env='SIMULATE',trdmarket_auth='US',sim_acc_type='STOCK_AND_OPTION',acc_status='ACTIVE')])
   def close(self):pass
  sdk=types.SimpleNamespace(OpenSecTradeContext=Context,TrdMarket=types.SimpleNamespace(US='US'),SecurityFirm=types.SimpleNamespace(FUTUINC='FUTUINC'),RET_OK=0)
  with patch.dict(sys.modules,{'moomoo':sdk}):
   with self.assertRaises(RuntimeError):Broker()
 def test_stale_and_wide_quotes_are_excluded(self):
  now=pd.Timestamp('2026-12-22T16:00:00Z')
  rows=[dict(code='US.ABC',bid_price=10,ask_price=10.01,last_price=10,update_time='2026-12-22 11:00:00'),dict(code='US.DEF',bid_price=10,ask_price=10.01,last_price=10,update_time='2026-12-22 10:00:00'),dict(code='US.GHI',bid_price=10,ask_price=11,last_price=10,update_time='2026-12-22 11:00:00')]
  context=types.SimpleNamespace(RET_OK=0,quote=types.SimpleNamespace(get_market_snapshot=lambda syms:(0,pd.DataFrame(rows))))
  self.assertEqual(set(MoomooPaper.quote_symbols(context,['ABC','DEF','GHI'],now)),{'ABC'})

class PublicationTests(unittest.TestCase):
 def test_dashboard_copies_match(self):
  root=Path(__file__).resolve().parents[1]
  self.assertEqual((root/'reports/backtests.json').read_bytes(),(root/'dashboard/backtests.json').read_bytes())
 def test_export_does_not_copy_private_values(self):
  from tools import export_dashboard as ex
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);(root/'dashboard').mkdir()
   for path in ex.FILES.values():
    p=root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(dict(status='PRIVATE_TOKEN',at='2026-12-22T16:00:00+00:00',pending=0,account='PRIVATE_ACCOUNT',positions={'PRIVATE_HOLDING':100})))
   with patch.object(ex,'ROOT',root):ex.main()
   text=(root/'dashboard/status.json').read_text()
   self.assertNotIn('PRIVATE_',text);self.assertIn('REVIEW_LOCAL_REPORT',text)

if __name__=='__main__':unittest.main()
