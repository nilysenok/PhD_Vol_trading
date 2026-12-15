"""K681 stream comparison. All author exports read only after independent freeze."""
from score678 import *
import gzip,hashlib
A=P/'early_678'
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

def compare():
 local=load(D/'freeze678.csv')
 author=load(A/'ledger.csv')
 assert local[rows+['days']].equals(author[rows+['days']])
 aa=load(A/'params.csv').set_index(rows+['ticker']).sort_index()
 bb=load(D/'params678.csv').set_index(rows+['ticker']).sort_index()
 counts=load(D/'counts678.csv').set_index(rows+['ticker']).sort_index()
 assert aa.index.equals(bb.index)
 mismatch=neq=total=0
 k=n=0;worst=0.;peak=0.;max_rule={r:0. for r in RULES}
 import io,sys,os
 assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','FREEZE678.txt'],cwd=D).decode().splitlines())
 s=(A/'storage.txt').read_text()
 with (D/(sys.argv[1]+'.txt')).open('xb') as log:
  check=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen678','--check','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=log)
 print('exit',check.returncode,'length',len(check.stdout),'digest',hashlib.sha256(check.stdout).hexdigest(),flush=True)
 assert not check.returncode
 length=decode(check.stdout,list(author.itertuples()))
 assert length>0 and str(length) in s and hashlib.sha256(check.stdout).hexdigest() in s
 print('all SHA before comparison PASS',length,flush=True)
 with io.BytesIO(check.stdout) as gz:
  for meta,dates,sub,axes,pack,F in generate(False):
   for h in H:
    for j,r in enumerate(RULES):
     p=F[h][:,:,j]
     assert sha(p)==local.sha256[k]
     g=np.frombuffer(gz.read(p.size*8),dtype='<f8').reshape(p.shape)
     assert sha(g)==author.sha256[k]
     if r=='XP':x,y=p,g
     if j>=5:
      key=(*meta.values(),h,r)
      a=aa.loc[key].loc[list(NAMES)];b=bb.loc[key].loc[list(NAMES)]
      e=(g!=y);f=(p!=x);u=e!=f
      assert np.array_equal(e.sum(0),a.changed) and np.array_equal(f.sum(0),b.changed)
      assert np.array_equal((abs(g-y)>1.e-14+1.e-10*y).sum(0),counts.loc[key].loc[list(NAMES)].different)
      for i in np.flatnonzero(u.any(0)):
       v=u[:,i];x0=x[v,i];y0=y[v,i]
       da=abs(g[v,i]-y0)/np.spacing(y0);db=abs(p[v,i]-x0)/np.spacing(x0)
       print('labels',key,NAMES[i],int(v.sum()),'ulps',da.max(),db.max(),'author,own centers',a.center.iloc[i],b.center.iloc[i],flush=True)
       assert max(da.max(),db.max())<=32
       mismatch+=1;neq+=v.sum()
      total+=len(a)
     diff=abs(p-g);tol=1e-14+1e-10*abs(g)
     worst=max(worst,diff.max());peak=max(peak,(diff/tol).max())
     max_rule[r]=max(max_rule[r],diff.max())
     for i,b in zip(*np.where(~(diff<=tol))):
      bad=(*meta.values(),h,r,dates[i],NAMES[b],p[i,b],g[i,b])
      fail.append(bad);print('DIFF forecast',bad)
     k+=1;n+=p.size
  assert not gz.read(1)
 print('totals',total,mismatch,neq)
 print('prediction',k,n,worst,peak,'errors',len(fail),max_rule)
 key=['branch','block','ticker']
 table('ledger',load(D/'ledger678.csv'),author.drop(columns='sha256'),rows)

compare()
assert not fail
