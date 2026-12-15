"""Prior K608 checks. Compare every A with its own archived SHA and K608."""
from base606 import *
import hashlib
def raw(path):
 h=hashlib.sha256()
 with gzip.open(path,'rb') as f:
  for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
 return h.hexdigest()
def compare605():
 for root,names in ((D,['inputs','dates']),(P,['inputs','past','middle'])):
  for label in names:
   paths=[D/(label+str(i)+'.csv.gz') if root==D else P/f'early_{i}'/(label+'.csv.gz') for i in [605,606]]
   a,b=map(raw,paths)
   print(paths[0],paths[1],a,b)
   assert a==b
 old=P/'early_605'
 peak=0.;n=0;number=0
 with gzip.open(old/'predictions.gz','rb') as earlier,gzip.open(A/'predictions.gz','rb') as current:
  prior=load(old/'ledger.csv');now=load(A/'ledger.csv')
  for j in range(54):
   saved={}
   for which,ledger,f,width in ((0,prior,earlier,17),(1,now,current,23)):
    for row in ledger.iloc[j*width:(j+1)*width].itertuples():
     v=np.frombuffer(f.read(row.days*17*8),dtype='<f8')
     assert sha(v)==row.sha256
     if row.rule not in ('FA','RA','LA'):continue
     key=(row.branch,row.block,row.h,row.rule)
     if which:
      oldv=saved.pop(key)
      np.testing.assert_allclose(v,oldv,atol=1.e-14,rtol=1.e-10)
      n+=len(v);peak=max(peak,abs(v-oldv).max());number+=1
     else:saved[key]=v
   assert not saved
  assert not earlier.read(1) and not current.read(1)
 print('PASS archive and K608 A',number,n,peak)
if __name__=='__main__':compare605()
