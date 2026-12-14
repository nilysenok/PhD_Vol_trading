"""P000 bounded early-source runner. No reads on import; explicit flag required."""
from pathlib import Path
import argparse,hashlib,json,sys,platform,subprocess
import numpy as np
import pandas as pd
import profile_core as c
HERE=Path(__file__).resolve().parent
# Resolve from the sibling of the copy, without opening the principal workspace.
COPY=HERE.parents[4];STATE=COPY.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
BARDIR=COPY.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/01_stocks/candles_10m'
RVCOLS=['ticker','date','rv','jump','rsv_neg'];BARCOLS=['ticker','timestamp','open','high','low','close','volume']

def sha(frame):return hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest()
def file_sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def normalize_rv(p):
 p=p[RVCOLS].copy();p.ticker=p.ticker.astype(str);p.date=pd.to_datetime(p.date).astype('datetime64[ns]')
 for col in RVCOLS[2:]:p[col]=p[col].astype('float64')
 return p.sort_values(['ticker','date']).reset_index(drop=True)

def normalize_bars(p,ticker):
 p=p.copy();p['ticker']=ticker;p.timestamp=pd.to_datetime(p.timestamp).astype('datetime64[ns]')
 for col in BARCOLS[2:]:p[col]=p[col].astype('float64')
 return p[BARCOLS].sort_values(['ticker','timestamp']).reset_index(drop=True)

def audit_row(source,block,ticker,p,date_col):
 return dict(source_id=source,block=block,ticker=ticker,rows=len(p),min_date=str(p[date_col].min()) if len(p) else '',max_date=str(p[date_col].max()) if len(p) else '',sha256_normalized=sha(p))

def unavailable(block):
 rows=[]
 for ticker in c.TICKERS:
  for field in ('sector_exposure','fx_exposure','commodity_exposure'):
   rows.append(dict(block=block,ticker=ticker,h=0,field=field,reason='source_not_admitted',reference='DATA_MAP.csv; historical PIT group and factor passport required'))
  for h in (1,5,22):
   for field in ('event_response','dividend_response','component_OOS_disagreement'):
    rows.append(dict(block=block,ticker=ticker,h=h,field=field,reason='source_not_admitted',reference='KNOWN_BLOCKERS.md; exact early coverage and OOS provenance required'))
 return rows

def coverage(raw,bars,block,start,end):
 p=raw.loc[raw.date.between(start,end)];union=p.date.unique();rows=[]
 for ticker in c.TICKERS:
  q=p.loc[p.ticker.eq(ticker)];r=q.rv.to_numpy(float);b=bars.loc[bars.ticker.eq(ticker)&bars.date.between(start,end)]
  row=dict(block=block,ticker=ticker,rv_rows=len(q),rv_dates=q.date.nunique(),rv_positive=int((np.isfinite(r)&(r>0)).sum()),rv_zero=int((np.isfinite(r)&(r==0)).sum()),rv_negative=int((np.isfinite(r)&(r<0)).sum()),rv_nonfinite=int((~np.isfinite(r)).sum()),missing_from_union=len(union)-q.date.nunique(),bar_dates=len(b),selected_bar_rows=int(b.bars.sum()))
  for key in ('valid24','open6','close6','turnover_valid','energy_valid'):row[key+'_days']=int(b[key].sum())
  for key in c.BAR_FIELDS:row[key+'_n']=int(np.isfinite(b[key].to_numpy(float)).sum())
  rows.append(row)
 return rows

def execute(raw,bars_daily,specs):
 assert not raw.duplicated(['ticker','date']).any();assert raw.ticker.isin(c.TICKERS).all();assert raw.date.ge('2014-01-01').all() and raw.date.lt('2019-01-01').all()
 profiles=[];rv_out=[];bar_out=[];market_out=[];tasks=[];cov=[];missing=[];rng=np.random.Generator(np.random.PCG64(600000))
 for block,start,end in c.BLOCKS:
  market=c.market_values(raw,start,end);dates=pd.DatetimeIndex(sorted(market.date.unique()));ix=c.block_indices(len(dates),rng)
  for ticker in c.TICKERS:
   p=market.loc[market.ticker.eq(ticker)].sort_values('date').reset_index(drop=True);profiles.extend(c.summarize(p,[s for s in specs if s['support']=='MARKET'],ix,block,ticker,'MARKET'))
  market_out.append(market.assign(block=block))
  for ticker in c.TICKERS:
   p=c.rv_values(raw.loc[raw.ticker.eq(ticker)],start,end);ix=c.block_indices(len(p),rng);profiles.extend(c.summarize(p,[s for s in specs if s['support']=='RV'],ix,block,ticker,'RV'));rv_out.append(p.assign(block=block))
   p=bars_daily.loc[bars_daily.ticker.eq(ticker)&bars_daily.date.between(start,end)].sort_values('date').reset_index(drop=True);ix=c.block_indices(len(p),rng);profiles.extend(c.summarize(p,[s for s in specs if s['support']=='BARS'],ix,block,ticker,'BARS'));bar_out.append(p.assign(block=block))
  tasks.extend(c.task_support(raw,block,start,end));cov.extend(coverage(raw,bars_daily,block,start,end));missing.extend(unavailable(block));print('P000 completed block',block,flush=True)
 return dict(PROFILE=pd.DataFrame(profiles),TASK_SUPPORT=pd.DataFrame(tasks),COVERAGE=pd.DataFrame(cov),VALUES_RV=pd.concat(rv_out,ignore_index=True),VALUES_BARS=pd.concat(bar_out,ignore_index=True),MARKET_VALUES=pd.concat(market_out,ignore_index=True),UNAVAILABLE=pd.DataFrame(missing))

def run():
 card=HERE/'P000_PROFILE_CARD.md';rel=str(card.relative_to(COPY));expected=subprocess.check_output(['git','show','b3d7573b2:'+rel],cwd=COPY);assert card.read_bytes()==expected
 raw=normalize_rv(pd.read_parquet(STATE,columns=RVCOLS,filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<',pd.Timestamp('2019-01-01'))]));assert raw.date.ge('2014-01-01').all() and raw.date.lt('2019-01-01').all()
 manifest=[];daily=[]
 for ticker in c.TICKERS:
  p=normalize_bars(pd.read_parquet(BARDIR/f'{ticker}.parquet',columns=BARCOLS[1:],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',pd.Timestamp('2019-01-01'))]),ticker)
  assert p.timestamp.ge('2014-01-01').all() and p.timestamp.lt('2019-01-01').all();daily.append(c.bar_values(p,ticker))
  for block,start,end in c.BLOCKS:
   q=p.loc[p.timestamp.ge(start)&p.timestamp.lt(pd.Timestamp(end)+pd.Timedelta(days=1))].reset_index(drop=True);manifest.append(audit_row('S02',block,ticker,q,'timestamp'))
 for block,start,end in c.BLOCKS:
  for ticker in c.TICKERS:
   q=raw.loc[raw.ticker.eq(ticker)&raw.date.between(start,end)].reset_index(drop=True);manifest.append(audit_row('S01',block,ticker,q,'date'))
 specs=pd.read_csv(HERE/'FIELD_SPEC.csv').to_dict('records');result=execute(raw,pd.concat(daily,ignore_index=True),specs)
 for name,frame in result.items():
  path=HERE/(name+'.csv');assert not path.exists(),'Refuse silent overwrite: '+str(path);frame.to_csv(path,index=False)
 pd.DataFrame(manifest).to_csv(HERE/'INPUT_AUDIT.csv',index=False)
 info=dict(card_commit='b3d7573b2',card_sha256=file_sha(card),contract_sha256=file_sha(HERE/'OUTPUT_CONTRACT.md'),field_spec_sha256=file_sha(HERE/'FIELD_SPEC.csv'),code_sha256={p.name:file_sha(p) for p in (HERE/'profile_core.py',HERE/'profile_run.py')},python=sys.version,numpy=np.__version__,pandas=pd.__version__,platform=platform.platform(),seed=600000,bootstrap=499,block_length=22,source_upper_bound='2018-12-31',root_approved=True,independent_contract='sources agreement before source reads',outputs={name:dict(rows=len(frame),sha256=file_sha(HERE/(name+'.csv'))) for name,frame in result.items()})
 (HERE/'RUN.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n');print('P000 early profile complete; no predictions or evaluation-year openings',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--real-approved',action='store_true');args=p.parse_args()
 if not args.real_approved:raise SystemExit('Explicit real-source approval required; import pure core for synthetics')
 run()
