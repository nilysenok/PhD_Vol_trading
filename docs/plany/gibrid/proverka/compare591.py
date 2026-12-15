"""Independent K594: sequential gzip exchange; only sums/hashes retained."""
from pathlib import Path
from math import fsum
import gzip,hashlib,json
import numpy as np,pandas as pd
import krug591 as a
c=a.c;R=a.R;OWN=a.OWN
KEY=['branch','block','h','rule'];PK=['branch','block','h','method','signal']
read=lambda p:pd.read_csv(p,float_precision='round_trip')

def models(params,branch,block,h):
 part=params[(params.branch==branch)&(params.block==block)&params.h.eq(h)];assert len(part)==12;out={}
 for row in part.itertuples():
  theta=np.array([getattr(row,'a'+str(i)) for i in range(17)]+([] if row.signal=='O' else [row.b]+[getattr(row,'d'+str(i)) for i in range(17)]))
  out[row.method,row.signal]=theta
 return out

def state(branch,block):
 year=2016 if branch=='full' else 2018;assert branch in ('full','T2019');raw=a.read(f'{year}-12-31');items={name:(start,end) for name,start,end in a.blocks(year)};assert block in items;start,end=items[block]
 dates=pd.DatetimeIndex(sorted(raw.loc[raw.date.between(start,end),'date'].unique()));return raw,c.states(raw,dates),start,end

def compare():
 params=read(OWN/'params.csv');ledger=read(OWN/'ledger.csv');frozen=read(OWN/'frozen.csv');primary=read(R/'early_591/ledger.csv');otherp=read(R/'early_591/params.csv')
 assert len(ledger)==len(primary)==len(frozen)==1350 and len(params)==len(otherp)==648
 for t in (ledger,primary,frozen):assert not t.duplicated(KEY).any()
 own=ledger.set_index(KEY).sort_index();other=primary.set_index(KEY).sort_index();pd.testing.assert_index_equal(own.index,other.index)
 for col in ('loss','rmse','mae'):np.testing.assert_allclose(own[col],other[col],atol=1e-11,rtol=1e-10)
 for col in ('n','zeros','days'):np.testing.assert_array_equal(own[col],other[col])
 # Parameter checks use independent objective and the prescribed strong-convexity certificate.
 pp=otherp.set_index(PK).sort_index();op=params.set_index(PK).sort_index();pd.testing.assert_index_equal(op.index,pp.index);rec=[]
 for (branch,block,h),chunk in params.groupby(['branch','block','h'],sort=False):
  raw,s,start,end=state(branch,block);train,Y,tp=a.training(raw,start,h)
  for row in chunk.itertuples():
   key=branch,block,h,row.method,row.signal;pr=pp.loc[key]
   u=None if row.signal=='O' else train['U'][:,:,('A','C','J').index(row.signal)]
   problem=c.Problem(train['B'],u,train['active'],Y,row.method)
   left=models(params,branch,block,h)[row.method,row.signal]
   right=np.array([pr['a'+str(i)] for i in range(17)]+([] if row.signal=='O' else [pr.b]+[pr['d'+str(i)] for i in range(17)]))
   if row.signal=='O':assert pr.b==0 and np.array_equal(pr[[f'd{i}' for i in range(17)]].to_numpy(float),np.zeros(17))
   g1=problem.value_grad_hess(left,False)[1];g2=problem.value_grad_hess(right,False)[1];n1=float(np.linalg.norm(g1));n2=float(np.linalg.norm(g2))
   assert n1<=1e-9 and n2<=1e-9 and row.grad<=1e-9 and pr['grad']<=1e-9
   limit=(n1+n2)*17/22+1e-11*(1+abs(right));assert (abs(left-right)<=limit).all(),('coefficients',key,float(abs(left-right).max()))
   assert row.pairs==pr['pairs']==problem.pairs and row.labels==pr['labels']==problem.count
   rec.append(dict(branch=branch,block=block,h=h,method=row.method,signal=row.signal,own_grad=n1,primary_grad=n2,maxdiff=float(abs(left-right).max()),limit_min=float(limit.min())))
  print('PARAM591',branch,block,h,flush=True)
 pd.DataFrame(rec).to_csv(R/'proverka/PARAM_COMPARE_591.csv',index=False,mode='x')
 # Check every matrix in primary ledger order. No tensor persists in this auditor.
 records=[];cached=None;output=None
 with gzip.open(R/'early_591/predictions.gz','rb') as stream:
  for row in primary.itertuples():
   key=row.branch,row.block,row.h,row.rule;group=key[:3]
   if group!=cached:
    raw,s,start,end=state(row.branch,row.block);output=a.predictions(s,models(params,*group));cached=group
   assert row.rule in a.RULES and row.days==len(s['dates'])
   size=row.days*17*8;blob=stream.read(size);assert len(blob)==size
   assert hashlib.sha256(blob).hexdigest()==row.sha256,('primary SHA',key)
   remote=np.frombuffer(blob,dtype='<f8').reshape(row.days,17);local=output[row.rule]
   assert np.isfinite(remote).all() and (remote>0).all()
   assert a.sha(local)==own.loc[key,'sha256']==frozen.set_index(KEY).loc[key,'sha256'],('own regeneration SHA',key)
   delta=abs(local-remote);limit=1e-14+1e-10*abs(remote);bad=delta>limit
   if bad.any():
    first=np.argwhere(bad)[:100];pd.DataFrame([dict(branch=row.branch,block=row.block,h=row.h,rule=row.rule,date=s['dates'][i],ticker=c.NAMES[j],own=local[i,j],primary=remote[i,j],delta=delta[i,j],limit=limit[i,j]) for i,j in first]).to_csv(R/'proverka/FORECAST_EXCEED_591.csv',index=False,mode='x');raise AssertionError(('forecast excess',key,int(bad.sum()),delta.max()))
   records.append(dict(branch=row.branch,block=row.block,h=row.h,rule=row.rule,n=local.size,maxdiff=float(delta.max()),own_sha=a.sha(local),primary_sha=row.sha256))
  assert stream.read(1)==b''
 pd.DataFrame(records).to_csv(R/'proverka/FORECAST_COMPARE_591.csv',index=False,mode='x')
 print('PASS all1350 SHA of each side and',sum(r['n'] for r in records),'forecast comparisons; max',max(r['maxdiff'] for r in records),flush=True)
 # Support and registered groups, preserving primary empty-group convention.
 for name,keys in [('support',['branch','block','h','ticker']),('groups',KEY+['axis','key'])]:
  x=read(OWN/(name+'.csv'));y=read(R/'early_591'/(name+'.csv'))
  if name=='groups':x['key']=x['key'].astype(str);y['key']=y['key'].astype(str)
  x=x.set_index(keys).sort_index();y=y.set_index(keys).sort_index();extra=x.index.difference(y.index)
  if len(extra):assert name=='groups' and x.loc[extra,'n'].eq(0).all() and x.loc[extra,'dq'].eq(0).all();x=x.loc[y.index]
  pd.testing.assert_index_equal(x.index,y.index)
  for col in y:
   if col in ('n','partners','pairs','shift'):np.testing.assert_array_equal(x[col],y[col])
   else:np.testing.assert_allclose(x[col],y[col],rtol=1e-10,atol=1e-11,equal_nan=True)
  print('PASS591',name,len(y),'empty zero groups additionally',len(extra),flush=True)
 print('PASS591 independent metrics, coefficients, sequential gzip, all dates/names and groups; no tensor file written',flush=True)
if __name__=='__main__':compare()
