"""K597 stream comparison. All author exports read only after independent freeze."""
from score594 import *
import gzip
A=P/'early_594'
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
  if a.dtype.kind=='f':
   err=~np.isclose(a,b,rtol=1e-10,atol=1e-11,equal_nan=True)
   print(label,col,len(a),'max',np.nanmax(abs(a-b)),'fail',err.sum())
  else:err=a!=b
  for i in np.flatnonzero(err):
   data=(label,col,x.index[i],a[i],b[i]);print('DIFF',data);fail.append(data)
 print(label,'rows',len(x),'fields',x.size,'cumulative errors',len(fail))

def align(label,left,key):
 # Compare only the representation of undefined cells, never refit.
 if label=='moments':
  empty=left.n==0
  assert empty.sum()==23
  assert (left.loc[empty,'grid']==1).all()
  assert left.loc[empty,['Q','Z','E']].isna().all().all()
  left.loc[empty,['Q','Z','E']]=0.
  print('empty-lag representation',empty.sum()*3)
 if label=='params':
  rows=load(D/'moments594.csv')
  count=0
  for stamp,group in rows[(rows.grid==1)].groupby(key):
   if group.n.min()>=2:continue
   use=(left[key]==list(stamp)).all(axis=1)
   assert use.sum()==1 and left.loc[use,['rankC','rankCM']].eq(0).all().all()
   assert left.loc[use,['usedC','usedCM','usedCU','usedCN']].eq(0).all().all()
   # Discard n=0 before SVD, mathematically identical nonzero singular values.
   m=group.loc[group.n>0,['Q','Z','E']].to_numpy()
   for code,size in [('rankC',2),('rankCM',3)]:
    A=m[:,:size]
    left.loc[use,code]=np.linalg.matrix_rank(A,tol=np.linalg.norm(A,ord=2)*1e-10)
    count+=1
  assert count==26
  print('unavailable ranks via supported rows only',count)
 return left

def compare():
 local=load(D/'freeze594.csv')
 author=load(A/'ledger.csv')
 assert local[rows+['days']].equals(author[rows+['days']])
 check=load(P/'early_592/ledger.csv')
 xp=author[author.rule.isin(('B','XP'))].reset_index(drop=True)
 xp0=check[check.rule.isin(('B','XP'))].reset_index(drop=True)
 assert xp[rows+['days','n','zeros']].equals(xp0[rows+['days','n','zeros']])
 print('prior primary SHA same',int((xp.sha256==xp0.sha256).sum()),'of',len(xp))
 pd.testing.assert_frame_equal(xp.drop(columns='sha256'),xp0.drop(columns='sha256'),atol=1e-11,rtol=1e-10)
 k=n=0;worst=0.;peak=0.;max_rule={r:0. for r in ('B',)+RULES}
 with gzip.open(A/'predictions.gz','rb') as gz:
  for meta,dates,sub,F,t,bd,cold,cal,dig in generate(False):
   for h in H:
    for j,r in enumerate(('B',)+RULES):
     p=F[h][:,:,j]
     assert sha(p)==local.sha256[k]
     g=np.frombuffer(gz.read(p.size*8),dtype='<f8').reshape(p.shape)
     assert sha(g)==author.sha256[k]
     diff=abs(p-g);tol=1e-14+1e-10*abs(g)
     worst=max(worst,diff.max());peak=max(peak,(diff/tol).max())
     max_rule[r]=max(max_rule[r],diff.max())
     for i,b in zip(*np.where(~(diff<=tol))):
      bad=(*meta.values(),h,r,dates[i],NAMES[b],p[i,b],g[i,b])
      fail.append(bad);print('DIFF forecast',bad)
     k+=1;n+=p.size
  assert not gz.read(1)
 print('prediction',k,n,worst,peak,'errors',len(fail),max_rule)
 key=['branch','block','ticker']
 table('ledger',load(D/'ledger594.csv'),author.drop(columns='sha256'),rows)
 for label,keys in [('states',key+['rule','day']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('moments',key+['grid','k']),('params',key)]:
  tag='wide' if label=='params' else label
  left,right=load(D/(tag+'594.csv')),load(A/(label+'.csv'))
  table(label,align(label,left,key),right,keys)
  if label=='params':
   for frame in (left,right):
    for suffix in ('G','GG'):
     res=abs(polygamma(1,frame['alpha'+suffix].values)-frame['e'+suffix].values)
     print('trigamma',suffix,'worst',max(res))
     assert (res<=1e-11*(1+frame['e'+suffix].values)).all()
 assert not fail,len(fail)
 print('PASS')
if __name__=='__main__':compare()
