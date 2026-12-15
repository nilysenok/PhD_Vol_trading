from bridge720 import *
from run721 import write,guard
def common():
 guard("common");ledger=verify()
 own,stamps=pre()
 pd.testing.assert_frame_equal(stamps,load(D/'archive720.csv'),check_exact=True)
 common={};worst=0;worstlog=0
 for br,y,target in [('full',2016,'be3a9684fd916d7ee6dfc7a619d4ea5d0434dfebc97533fce521147df088c30f'),('T2019',2018,'424191585096022da89f6eb58d72c9955e2bb65b2835832e455647e7f41d1ce9')]:
  path=P/f'g006/cache/K621_S01_{y}_29989b4404d294aeac5952d90bf528e9a2a3a05c6963538fec526ed7500f6fd7.gz'
  with gzip.open(path,'rb') as f:raw=f.read()
  assert hashlib.sha256(raw).hexdigest()==target
  j=0;bank={}
  for r in ledger[(ledger.branch==br)&ledger.rule.isin(['B','XP','T','P','OR'])].itertuples():
   end=j+8*17*r.days
   assert hashlib.sha256(raw[j:end]).hexdigest()==r.sha256
   if r.rule=='XP':bank[r.block,r.h]=np.frombuffer(raw[j:end],dtype='<f8').reshape(r.days,17)
   j=end
  assert j==len(raw)
  ax,blocks=own[br];runs=[]
  for b,s,F in blocks:
   f=np.stack([bank[b,h] for h in H],axis=2)
   np.testing.assert_allclose(f,F,atol=1.e-10,rtol=0.)
   worst=max(worst,np.max(abs(f-F)));worstlog=max(worstlog,np.max(abs(np.log(f/F))))
   runs.append((b,s,f))
  common[br]=ax,runs
 print('XP max',worst,worstlog)
 write(common,'common')
 print('PASS')
if __name__=='__main__':common()
