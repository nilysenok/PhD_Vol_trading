"""Read-only technical repeat; reuses primary functions and is NOT independent audit."""
from pathlib import Path
import argparse,json,hashlib
import pandas as pd
import profile_core as c
import profile_run as r
HERE=Path(__file__).resolve().parent

def check():
 run=json.loads((HERE/'RUN.json').read_text());admit=json.loads((HERE/'ADMISSION.json').read_text())
 for name,expected in run['code_sha256'].items():assert r.file_sha(HERE/name)==expected,(name,'code version')
 assert r.file_sha(HERE/'P000_PROFILE_CARD.md')==run['card_sha256']==admit['sha256']['P000_PROFILE_CARD.md']
 assert r.file_sha(HERE/'OUTPUT_CONTRACT.md')==run['contract_sha256'];assert r.file_sha(HERE/'FIELD_SPEC.csv')==run['field_spec_sha256']
 for name,item in run['outputs'].items():assert r.file_sha(HERE/(name+'.csv'))==item['sha256'],name
 raw=r.normalize_rv(pd.read_parquet(r.STATE,columns=r.RVCOLS,filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<',pd.Timestamp('2019-01-01'))]));assert raw.date.ge('2014-01-01').all() and raw.date.lt('2019-01-01').all();daily=[];manifest=[]
 for ticker in c.TICKERS:
  p=r.normalize_bars(pd.read_parquet(r.BARDIR/f'{ticker}.parquet',columns=r.BARCOLS[1:],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',pd.Timestamp('2019-01-01'))]),ticker);assert p.timestamp.ge('2014-01-01').all() and p.timestamp.lt('2019-01-01').all();daily.append(c.bar_values(p,ticker))
  for block,start,end in c.BLOCKS:
   q=p.loc[p.timestamp.ge(start)&p.timestamp.lt(pd.Timestamp(end)+pd.Timedelta(days=1))].reset_index(drop=True);manifest.append(r.audit_row('S02',block,ticker,q,'timestamp'))
 for block,start,end in c.BLOCKS:
  for ticker in c.TICKERS:
   p=raw.loc[raw.ticker.eq(ticker)&raw.date.between(start,end)].reset_index(drop=True);manifest.append(r.audit_row('S01',block,ticker,p,'date'))
 result=r.execute(raw,pd.concat(daily,ignore_index=True),pd.read_csv(HERE/'FIELD_SPEC.csv').to_dict('records'));result['INPUT_AUDIT']=pd.DataFrame(manifest)
 for name,frame in result.items():
  actual=frame.to_csv(index=False).encode();expected=(HERE/(name+'.csv')).read_bytes();assert actual==expected,(name,'byte mismatch');print('PASS exact byte replay',name,len(frame),hashlib.sha256(actual).hexdigest(),flush=True)
 print('PASS read-only replay of eight existing files; no output replaced, no new estimates retained',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--real-approved',action='store_true');args=p.parse_args()
 if not args.real_approved:raise SystemExit('Explicit early-source approval required')
 check()
