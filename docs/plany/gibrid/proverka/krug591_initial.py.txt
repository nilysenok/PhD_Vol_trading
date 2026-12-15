"""Independent K594 early-only execution and deterministic regeneration."""
from pathlib import Path
from math import fsum
import argparse,hashlib,subprocess,json
import numpy as np,pandas as pd,pyarrow.dataset as ds
import core591 as c
R=Path(__file__).resolve().parents[1];REPO=R.parents[2];OUT=R/'early_591'  # primary path never written
OWN=R/'proverka/early_591';PRICE=REPO.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
ENDS=('2016-12-31','2018-12-31');RULES=('B',)+tuple(method+sig+kind for method in ('P','M','E') for sig in ('O','A','C','J') for kind in ('F','V'))
CARD_SHA=hashlib.sha256(subprocess.check_output(['git','show','931934f95:docs/plany/gibrid/kartochki/K594_krug591.md'],cwd=REPO)).hexdigest()
CACHE={};INPUT=[];FROZEN=[];PARAM=[];SUPPORT=[];LEDGER=[];GROUPS=[]

def sha(a):return hashlib.sha256(np.asarray(a,dtype='<f8',order='C').tobytes(order='C')).hexdigest()
def input_sha(frame):return hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest()
def read(end):
 assert end in ENDS
 if end in CACHE:return CACHE[end]
 fields=['ticker','date','rv','jump','bv'];begin=pd.Timestamp('2014-01-01');stop=pd.Timestamp(end)+pd.Timedelta(days=1);f=ds.field('date')
 x=ds.dataset(PRICE,format='parquet').to_table(columns=fields,filter=(f>=begin)&(f<stop)&ds.field('ticker').isin(list(c.NAMES)),use_threads=False).to_pandas().sort_values(['ticker','date']).reset_index(drop=True)
 two=pd.read_parquet(PRICE,columns=fields,filters=[('date','>=',begin),('date','<',stop),('ticker','in',list(c.NAMES))]).sort_values(['ticker','date']).reset_index(drop=True)
 pd.testing.assert_frame_equal(x,two,check_exact=True);assert x.date.ge(begin).all() and x.date.lt(stop).all() and not x.duplicated(['ticker','date']).any()
 refs=pd.read_csv(R/'g006/parts/a558/sources.csv').query('end==@end').set_index('ticker')
 for name,g in x.groupby('ticker',sort=True):
  digest=input_sha(g);assert digest==refs.loc[name,'source_sha']
  INPUT.append(dict(end=end,ticker=name,n=len(g),source_sha=digest,sha4=input_sha(g[['ticker','date','rv','jump']])))
 del x['bv'];assert tuple(x.columns)==('ticker','date','rv','jump')
 CACHE[end]=x;return x

def blocks(year):
 last=year-1
 return [(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{last}Q4',freq='Q')]+[(str(year),pd.Timestamp(year,1,1),pd.Timestamp(year,12,31))]

def dataset(raw,dates,h,cut=None,end=None,train=True):
 s=c.states(raw,dates);y,tp=c.labels(raw,dates,h,cut=cut,block_end=end,train=train);return s,y,tp

def training(raw,cut,h):
 dates=pd.DatetimeIndex(sorted(raw.loc[raw.date.ge(c.START)&raw.date.lt(cut),'date'].unique()))
 s,y,tp=dataset(raw,dates,h,cut=cut);return s,y,tp

def fit_block(branch,block,raw,start,h):
 s,y,tp=training(raw,start,h);B=s['B'];O=s['active']&np.isfinite(y)&(y>=0);r=np.divide(y,B,out=np.zeros_like(y),where=O);q=O.sum(1);mask=O[:,c.PAIR_I]&O[:,c.PAIR_J]
 shift=mask&(tp[:,c.PAIR_I]!=tp[:,c.PAIR_J]);pair_counts=np.zeros(17,int);shift_counts=np.zeros(17,int)
 for edge,(i,j) in enumerate(zip(c.PAIR_I,c.PAIR_J)):
  pair_counts[i]+=int(mask[:,edge].sum());pair_counts[j]+=int(mask[:,edge].sum());shift_counts[i]+=int(shift[:,edge].sum());shift_counts[j]+=int(shift[:,edge].sum())
 for i,name in enumerate(c.NAMES):
  valid=O[:,i];w=(q-1)*valid;den=int(w.sum());n=int(valid.sum())
  SUPPORT.append(dict(branch=branch,block=block,h=h,ticker=name,n=n,partners=int((valid&(q>=2)).sum()),pairs=int(pair_counts[i]),shift=int(shift_counts[i]),avg=fsum(r[valid,i])/n if n else np.nan,weighted=fsum(r[:,i]*w)/den if den else np.nan))
 result={}
 for method in ('P','M','E'):
  for sig in ('O','A','C','J'):
   u=None if sig=='O' else s['U'][:,:,('A','C','J').index(sig)]
   p=c.Problem(B,u,s['active'],y,method);beta,grad,it=p.solve();result[method,sig]=beta
   a=beta[:17];b=0. if sig=='O' else beta[17];d=np.zeros(17) if sig=='O' else beta[18:]
   rec=dict(branch=branch,block=block,h=h,method=method,signal=sig,grad=grad,pairs=p.pairs,labels=p.count,b=b,iterations=it)
   rec.update({f'a{i}':a[i] for i in range(17)});rec.update({f'd{i}':d[i] for i in range(17)});PARAM.append(rec)
 return result

def predictions(state,models):
 out={'B':state['B'].copy()}
 for method in ('P','M','E'):
  for sig in ('O','A','C','J'):
   F,V=c.issue(state,models[method,sig],sig);out[method+sig+'F']=F;out[method+sig+'V']=V
 return out

def evaluate(branch,block,h,state,y,tp,output,annual):
 pos=np.isfinite(y)&(y>0);zero=np.isfinite(y)&(y==0);counts=pos.sum(axis=0)
 assert (counts>0).all(),('missing positive name',branch,block,h,counts)
 weights=np.divide(pos,17*counts[None,:]);base=output['B'];base_loss=np.zeros_like(y);base_loss[pos]=y[pos]/base[pos]-np.log(y[pos]/base[pos])-1
 for rule,F in output.items():
  loss=np.zeros_like(y);ratio=y[pos]/F[pos];loss[pos]=ratio-np.log(ratio)-1
  score=fsum((weights*loss).ravel());err=np.where(pos,F-y,0.)
  rmse=fsum(np.sqrt((err**2).sum(axis=0)/counts))/17;mae=fsum(abs(err).sum(axis=0)/counts)/17
  LEDGER.append(dict(branch=branch,block=block,h=h,rule=rule,loss=score,rmse=rmse,mae=mae,n=int(pos.sum()),zeros=int(zero.sum()),days=len(state['dates']),sha256=sha(F)))
  if annual:
   delta=weights*(loss-base_loss)
   for i,name in enumerate(c.NAMES):GROUPS.append(dict(branch=branch,block=block,h=h,rule=rule,axis='ticker',key=name,n=int(pos[:,i].sum()),dq=fsum(delta[:,i])))
   month=state['dates'].strftime('%Y-%m')
   for key in sorted(set(month)):
    rows=month==key;GROUPS.append(dict(branch=branch,block=block,h=h,rule=rule,axis='month',key=key,n=int(pos[rows].sum()),dq=fsum(delta[rows].ravel())))
   for key in (-1,0,1):
    use=state['t']==key;GROUPS.append(dict(branch=branch,block=block,h=h,rule=rule,axis='t',key=str(key),n=int((pos&use).sum()),dq=fsum(delta[use])))
  # The registered normalization identity is checked for all scored rows, no new cut.
  if rule.endswith('V'):
   raw=output[rule[:-1]+'F'];a=state['active'];valid=a.sum(1)>=2
   for row in np.flatnonzero(valid):
    z=fsum(raw[row,a[row]])/fsum(base[row,a[row]]);use=pos[row]&a[row]
    left=loss[row,use]-(y[row,use]/raw[row,use]-np.log(y[row,use]/raw[row,use])-1)
    right=(z-1)*y[row,use]/raw[row,use]-np.log(z)
    assert (abs(left-right)<=1e-11+1e-10*abs(right)).all()

def run():
 assert REPO.name=='PhD_Vol_trading_gl3v_gibrid' and subprocess.check_output(['git','branch','--show-current'],cwd=REPO).strip()==b'gl3-v-gibrid'
 assert hashlib.sha256((R/'kartochki/K594_krug591.md').read_bytes()).hexdigest()==CARD_SHA
 OWN.mkdir(exist_ok=False)
 for branch,year in [('full',2016),('T2019',2018)]:
  raw=read(f'{year}-12-31')
  for block,start,end in blocks(year):
   dates=pd.DatetimeIndex(sorted(raw.loc[raw.date.between(start,end),'date'].unique()));state=c.states(raw,dates)
   # No labels of this block enter fitting or issuing; freeze all25 before labels.
   for h in c.H:
    models=fit_block(branch,block,raw,start,h);output=predictions(state,models)
    for rule in RULES:FROZEN.append(dict(branch=branch,block=block,h=h,rule=rule,days=len(dates),sha256=sha(output[rule])))
    pd.DataFrame(FROZEN).to_csv(OWN/'frozen.csv',index=False)
    y,tp=c.labels(raw,dates,h,block_end=end,train=False)
    evaluate(branch,block,h,state,y,tp,output,block==str(year))
    print('independent591',branch,block,h,'25 frozen and scored',flush=True)
 for name,rows in [('ledger',LEDGER),('params',PARAM),('support',SUPPORT),('groups',GROUPS),('input',INPUT)]:pd.DataFrame(rows).to_csv(OWN/(name+'.csv'),index=False,mode='x')
 assert len(LEDGER)==1350 and len(PARAM)==648
 print('PASS591 own freeze1350 outputs/648 fits; no primary results read',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--early-only',action='store_true');args=p.parse_args();assert args.early_only;run()
