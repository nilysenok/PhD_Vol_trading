"""K668 stream comparison. All author exports read only after independent freeze."""
from run665 import *
import gzip,hashlib
A=P/'early_665'
fail=[]
def table(label,left,right,keys):
 assert sorted(left.columns)==sorted(right.columns),(label,left.columns,right.columns)
 for frame in left,right:assert not frame.duplicated(keys).any()
 x=left.set_index(keys).sort_index();y=right.set_index(keys).sort_index()
 if label=='groups':
  gap=x.loc[x.index.difference(y.index)]
  print('own additional empty groups',len(gap))
  assert (gap.n==0).all() and (gap.dq==0).all()
  x=x.loc[x.index.intersection(y.index)]
 assert x.index.equals(y.index),(label,x.index.difference(y.index),y.index.difference(x.index))
 for col in x.columns:
  a=x[col].values;b=y[col].values
  if label=='params' and col=='grad':
   assert x.grad.max()<=1e-9 and y.grad.max()<=1e-9
   assert np.array_equal(np.isnan(a),np.isnan(b))
   print('norm limits',x.grad.max(),y.grad.max())
   continue
  elif a.dtype.kind=='f':
   err=~np.isclose(a,b,rtol=1e-10,atol=1e-11,equal_nan=True)
   print(label,col,len(a),'max',np.nanmax(abs(a-b)),'fail',err.sum())
  else:err=a!=b
  for i in np.flatnonzero(err):
   data=(label,col,x.index[i],a[i],b[i]);print('DIFF',data);fail.append(data)
 print(label,'rows',len(x),'fields',x.size,'cumulative errors',len(fail))

def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
s=load(D/'support618.csv').drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible'})
s=s.merge(load(D/'support665.csv').rename(columns={'current':'personal',**{'diff'+r:'different'+r for r in 'LEGUC'}}),on=k)
pool={}
for r in (D/'SUPPORT665_0.txt').read_text().splitlines():
 if not r.startswith('minimum '):continue
 _,br,blk,n=r.split(maxsplit=3)
 pool[br,blk]=min(int(t) for t in n.strip('[]').split())
s['row_min']=[pool[b,t] for b,t in zip(s.branch,s.block)]
table('support',s,load(A/'support.csv'),k+['signal'])
assert not fail
