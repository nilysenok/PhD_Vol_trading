"""K730 stream comparison. All author exports read only after independent freeze."""
from release730 import generate
from score730 import *
from core650 import decode
import gzip,hashlib
A=P/'early_730'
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
   err=~np.isclose(a,b,rtol=1e-9,atol=1e-9,equal_nan=True)
   print(label,col,len(a),'max',np.nanmax(abs(a-b)),'fail',err.sum())
  else:err=(a!=b)&~(pd.isna(a)&pd.isna(b))
  for i in np.flatnonzero(err):
   data=(label,col,x.index[i],a[i],b[i]);print('DIFF',data);fail.append(data)
 print(label,'rows',len(x),'fields',x.size,'cumulative errors',len(fail))

def compare():
 local=load(D/'freeze730.csv')
 author=load(A/'ledger.csv')
 assert local[rows+['days']].equals(author[rows+['days']])
 logerr=0.;k=n=0;worst=0.;peak=0.;max_rule={r:0. for r in RULES}
 import io,sys,os
 assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','FREEZE730.txt'],cwd=D).decode().splitlines())
 s=(A/'storage.txt').read_text()
 with (D/(sys.argv[1]+'.txt')).open('xb') as log:
  check=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen730','--check','--release','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=log)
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
     diff=abs(p-g);tol=1.e-9*(1+abs(g))
     np.testing.assert_allclose(np.log(p),np.log(g),atol=1.e-9,rtol=1.e-9)
     logerr=max(logerr,abs(np.log(p)-np.log(g)).max())
     worst=max(worst,diff.max());peak=max(peak,(diff/tol).max())
     max_rule[r]=max(max_rule[r],diff.max())
     for i,b in zip(*np.where(~(diff<=tol))):
      bad=(*meta.values(),h,r,dates[i],NAMES[b],p[i,b],g[i,b])
      fail.append(bad);print('DIFF forecast',bad)
     k+=1;n+=p.size
  assert not gz.read(1)
 print('logerr',logerr)
 print('prediction',k,n,worst,peak,'errors',len(fail),max_rule)
 key=['branch','block','ticker']
 table('ledger',load(D/'ledger730.csv'),author.drop(columns='sha256'),rows)

if __name__=='__main__':
 compare()
 for tag,keys in [('dates',rows),('params',rows),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',['branch','block','h','signal','parent']),('decomposition',['branch','block','h','signal']),('counts',rows+['ticker'])]:
  own=load(D/(tag+'730.csv'));other=load(A/(tag+'.csv'))
  if tag=='decomposition':
   own=own.drop(columns=['mean_b','within_date','between_date'])
   print('primary mismatch',own.signal.value_counts().to_dict(),other.signal.value_counts().to_dict())
   assert set(other.signal)=={'U','AR','AL'}
   table('original_AR',own.loc[own.signal=='AR'],other.loc[other.signal=='AR'],keys)
   other=load(A/'decomposition_main.csv')
  if tag=='dates':own=own.drop(columns=['withoutbest']).rename(columns=dict(bestgain='maximum',contribution='minimum'))
  table(tag,own,other,keys)
 assert not fail,len(fail)
 print('PASS')
