"""K595 independent audit. Permission only for two development prefixes."""
from core592 import *
from pathlib import Path
import pandas as pd,hashlib,subprocess,sys
D=Path(__file__).resolve().parent
P=D.parent;repo=P.parents[2]
assert repo.name=='PhD_Vol_trading_gl3v_gibrid'
assert subprocess.check_output(['git','branch','--show-current'],cwd=D).strip()==b'gl3-v-gibrid'
card='docs/plany/gibrid/kartochki/K595_krug592.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','6db345d6f:'+card],cwd=D)
assert 'Ran 10 tests' in (D/'TEST592_0.txt').read_text() and '\nOK\n' in (D/'TEST592_0.txt').read_text()
INPUT=[]
def read(y):
 assert y in (2016,2018)
 path=repo.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
 cond=[('date','>=',pd.Timestamp(2014,1,1)),('date','<',pd.Timestamp(y+1,1,1)),('ticker','in',list(NAMES))]
 X=pd.read_parquet(path,columns=['ticker','date','rv','jump','bv'],filters=cond).sort_values(['ticker','date']).reset_index(drop=True)
 ref=pd.read_csv(P/'g006/parts/a558/sources.csv');ref=ref[ref.end==f'{y}-12-31'].set_index('ticker')
 assert set(X.ticker)==set(NAMES) and X.date.dt.year.between(2014,y).all() and not X.duplicated(['ticker','date']).any()
 for name in NAMES:
  frame=X[X.ticker==name]
  value=hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest()
  assert value==ref.loc[name,'source_sha']
  INPUT.append(dict(year=y,ticker=name,n=len(frame),sha=value))
 return X[['ticker','date','rv']].copy()
def stream():
 first=None
 for branch,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  if first is None:first=raw
  else:pd.testing.assert_frame_equal(first,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  for period in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
   begin,end=period.start_time,period.end_time.normalize()
   sub=raw[(raw.date>=begin)&(raw.date<=end)]
   dates=np.unique(sub.date.to_numpy(dtype='datetime64[D]'))
   c=np.datetime64(begin,'D')
   yield branch,str(period),raw,sub,dates,c
def sha(x):
 return hashlib.sha256(np.asarray(x,dtype='<f8',order='C').tobytes()).hexdigest()
def write(tag,items):
 pd.DataFrame(items).to_csv(D/(tag+'592.csv'),index=False,mode='x')
def freeze():
 blocks=[];params=[];states=[];repeat={}
 for br,block,raw,sub,dates,c in stream():
  print('freeze',br,block,flush=True)
  meta=dict(branch=br,block=block)
  axes=axis(raw[raw.date<sub.date.max()])
  out,t,fits,poolp,lam,boundary,cold=simulate(axes,c,dates)
  for j in (0,-1):
   cut=axis(raw[raw.date<pd.Timestamp(dates[j])].copy())
   F,T,V,Q,W,st,cc=simulate(cut,c,dates[[j]])
   for h in H:np.testing.assert_array_equal(F[h][0],out[h][j])
   np.testing.assert_array_equal(T[0],t[j]);np.testing.assert_array_equal(Q,poolp)
   np.testing.assert_array_equal(st[:,0],boundary[:,j]);np.testing.assert_array_equal(W,lam)
   for a,b in zip(V,fits):np.testing.assert_array_equal(a[1],b[1])
  for i,name in enumerate(NAMES):
   d,y=axes[i];idx=np.flatnonzero((d<c)&(y>0))
   rec=dict(**meta,ticker=name,start=int(idx[21]+1) if len(idx)>=22 else 0,rate=lam[i])
   assert bool(rec['start'])!=cold[i]
   for k,(n,m,x) in zip(K,fits[i][1]):rec.update({f'n{k}':int(n),f'm{k}':int(m),f'd{k}':x})
   for mode,pars in zip('GIP',poolp[i]):
    for k,val in zip('qve',pars):rec[k+mode]=val
   params.append(rec)
   for a,rule in enumerate(RULES):
    for j in [0,-1]:
     states.append(dict(**meta,ticker=name,rule=rule,day=str(dates[j]),**dict(zip(('l','z','ll','lz','zz'),boundary[:,j,i,a]))))
  for h in H:
   for j,rule in enumerate(('B',)+RULES):
    digest=sha(out[h][:,:,j]);key=block,h,rule
    assert repeat.setdefault(key,digest)==digest
    blocks.append(dict(**meta,h=h,rule=rule,days=len(dates),sha256=digest))
 assert len(blocks)==594 and len(repeat)==14*33
 for k,data in [('freeze',blocks),('params',params),('states',states),('input',INPUT)]:write(k,data)
 print('SHA frozen',len(blocks),len(params),len(states),len(INPUT),'prefixes',36)
if __name__=='__main__':freeze()
