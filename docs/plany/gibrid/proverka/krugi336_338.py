"""Independent K339–341 PIT offer chain message windows and delayed control."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
q=importlib.util.spec_from_file_location('checked66labels',Path(__file__).with_name('krugi66_71.py'))
labels=importlib.util.module_from_spec(q);q.loader.exec_module(labels);LABEL_PATH=labels.prev.PRICE
RULES={n:('P5','P22','P63') for n in (336,337,338)}
metrics.old.RULES.update(RULES)

def label_source(end):
 return pd.read_parquet(LABEL_PATH,columns=['ticker','date','rv','jump'],filters=[('date','<=',pd.Timestamp(end))])


APPROVED=False
SOURCE_SHA='5ffec950f3d953b71250fb91829137a4b9a2ac2a5cbfbc9275c2f1c761378b91'


def require_gate():
 import json,hashlib
 assert APPROVED, 'Parent forecast admission and --offers-approved required'
 path=Path(__file__).with_name('OFFERS_INFORMATION_INDEPENDENT.csv')
 assert hashlib.sha256(path.read_bytes()).hexdigest()==SOURCE_SHA
 check=json.loads(path.with_name('OFFERS_CHECK.json').read_text())
 assert check['status']=='PASS_INVENTORY_AND_MESSAGE_PARSE_NOT_FULL_VINTAGE_PROOF'
 assert check['information_unique_ids']==75 and check['detail_html']==77
 folder=ROOT/'offers'
 for item in check['provenance']:
  assert hashlib.sha256((folder/item['path']).read_bytes()).hexdigest()==item['sha256']
 return path


def message_events(records,n):
 p=records.copy();p['timestamp']=pd.to_datetime(p.timestamp)
 assert p.timestamp.lt('2026-01-01').all() and p.timestamp.ge('2014-01-01').all()
 p['known']=p.timestamp.dt.normalize()+pd.Timedelta(days=1)
 p['numeric_id']=pd.to_numeric(p.id)
 p=p.sort_values(['timestamp','numeric_id'],kind='stable').drop_duplicates(['isin','ref','known'],keep='last')
 first=p.sort_values(['known','timestamp','numeric_id'],kind='stable').groupby(['isin','ref'],sort=False).head(1).index
 if n in (336,338):p=p.loc[p.index.isin(first)].copy()
 else:assert n==337;p=p.loc[~p.index.isin(first)].copy()
 if n==338:p['known']+=pd.Timedelta(days=252)
 return p


def event_features(query,events):
 out=np.zeros((len(query),3))
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  dates=np.sort(events.loc[events.ticker.eq(ticker),'known'].to_numpy(dtype='datetime64[ns]'))
  days=query.iloc[ix].date.to_numpy()
  for j,(lo,hi) in enumerate(((0,2),(3,7),(8,21))):
   count=np.searchsorted(dates,days-np.timedelta64(lo,'D'),side='right')-np.searchsorted(dates,days-np.timedelta64(hi,'D'),side='left')
   out[ix,j]=np.log1p(count)
 return out


from functools import lru_cache
@lru_cache(None)
def events(n):
 p=pd.read_csv(require_gate(),dtype={'isin':str,'ref':str,'code':str,'ticker':str,'timestamp':str})
 assert p.code.isin(['BIDS','TEND']).all() and p['isin'].notna().all() and p.ref.notna().all()
 return message_events(p,n)


spec=importlib.util.spec_from_file_location('checked165slopes',Path(__file__).with_name('krugi165_167.py'))
slopes=importlib.util.module_from_spec(spec);spec.loader.exec_module(slopes)


def forecast(p,W):
 W=np.asarray(W,float)
 return p.C*(p.M*(W*p.f_harj+(1-W)*p.L)+p.D)

def forecasts(period,h,n):
 base=old.frozen(period,h).copy();out={}
 frozen=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],frozen[['ticker','date','tp','rv']],check_exact=True)
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(base[col],frozen[col],rtol=1e-12,atol=1e-14);base[col]=frozen[col].to_numpy()
 x=event_features(base,events(n));fit=base.copy();fit['F']=base[BASE]
 for rule in RULES[n]:
  p=base.copy();p[['x1','x2','x3']]=x
  p['B'],beta=slopes.regression(fit,x,int(rule[1:]));p[['b1','b2','b3']]=beta
  p[f'H{n}_{rule}']=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  empty=np.all(x==0,axis=1);p.loc[empty,f'H{n}_{rule}']=p.loc[empty,BASE]
  out[rule]=p
 return out


def channels(n):
 stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv');assert len(stored)==9
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  row=stored.loc[stored.h.eq(h)]
  assert row.channel.tolist()==['x1','x2','x3']
  x=p[['x1','x2','x3']].to_numpy();b=p[['b1','b2','b3']].to_numpy()
  np.testing.assert_allclose(row.mean_x.to_numpy(),x.mean(axis=0),rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(row.mean_abs.to_numpy(),np.abs(x*b).mean(axis=0),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS',n,'all3 h P22 T2019 mean_x and abs(x*b) mean before clipping',flush=True)


def signal_coverage(p,name):
 mask=p[['x1','x2','x3']].ne(0).any(axis=1).to_numpy()
 ratio=(p.rv/p[BASE]).to_numpy();loss=ratio-np.log(ratio)-1
 part=loss[mask].sum();total=loss.sum()
 return int(mask.sum()),int(p[name].ne(p[BASE]).sum()),float(part/total),float(part/len(p))


def coverage(n):
 stored=pd.read_csv(ROOT/f'deep_{n}/COVERAGE.csv').set_index(['period','h'])
 assert len(stored)==6
 for period in ('full','T2019'):
  for h in (1,5,22):
   p=pd.read_parquet(DATA/f'krug_{n}/H{n}_P22_{period}_h{h}.parquet')
   actual=signal_coverage(p,f'H{n}_P22');row=stored.loc[(period,h)]
   np.testing.assert_array_equal(actual[:2],row[['signal','changed']].to_numpy(dtype=int))
   np.testing.assert_allclose(actual[2:],row[['share','limit']],rtol=1e-12,atol=1e-14)
 print('PASS COVERAGE',n,'six rows; exact signal/changed, raw sum share and sum/N',flush=True)


def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--diagnostics-only',action='store_true');p.add_argument('--no-benchmarks',action='store_true');p.add_argument('--offers-approved',action='store_true');args=p.parse_args();APPROVED=args.offers_approved;require_gate()
 for n in args.n or RULES:
  if not args.diagnostics_only:audit(n,not args.no_benchmarks)
  channels(n);coverage(n)
