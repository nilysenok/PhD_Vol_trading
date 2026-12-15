from replay670 import *
from score669 import targets
from core670 import terms,aggregate
rules=['SR','VR','AR']
K=['branch','block','h']
def frozen():
 proof=load('proof670').set_index(K+['rule'])
 with gzip.open(D/'fixed670.gz','rb') as src:
  for row in load('freeze670').itertuples():
   x=np.frombuffer(src.read(row.days*17*9*8),dtype='<f8').reshape(row.days,17,9)
   assert sha(x)==row.all
   key=row.branch,row.block,row.h
   for i,r in enumerate(rules):assert sha(x[:,:,6+i])==proof.loc[key+(r,),'sha256']
   yield key,x
  assert src.read()==b''
def near(a,b):
 assert abs(a-b)<=1.e-11+1.e-10*abs(b),(a,b)
def calculate():
 subprocess.run(['shasum','-a','256','-c','PREFREEZE670.txt'],cwd=D,check=True)
 assert len(list(frozen()))==54
 dates=load('opened669')
 ledger=load('ledger669').set_index(K+['rule'])
 dec=load('decomposition669').set_index(K+['signal'])
 results=[];last=None;res=[]
 for key,x in frozen():
  br,block,h=key
  if last!=br:
   raw=read(2016 if br=='full' else 2018);last=br
  s=dates[(dates.branch==br)&(dates.block==block)].s.to_numpy('datetime64[D]')
  sub=raw[(raw.date>=pd.Timestamp(s[0]))&(raw.date<=pd.Timestamp(s[-1]))]
  y=targets(sub,s,h);ok=y>0
  f,t,repl=x[:,:,0],x[:,:,1],x[:,:,2].astype(bool)
  for j,rule in enumerate(rules):
   g=x[:,:,6+j]
   T=x[:,:,3:6]
   data=terms(f,g,T,y)
   changed=(f/g!=1)&ok
   meta=dict(branch=br,block=block,h=h,rule=rule)
   def group(axis,label,idx):
    record=dict(**meta,axis=axis,key=str(label),n=int(idx.sum()),positive=int(ok[idx].sum()),changed=int(changed[idx].sum()),replace=int(repl[idx].sum()),**aggregate(data,idx))
    results.append(record)
    return record
   rec=group('ALL','ALL',np.ones_like(ok))
   prev=dec.loc[key+(rule,)]
   gain=ledger.loc[key+('XP',),'loss']-ledger.loc[key+(rule,),'loss']
   near(rec['D'],gain);near(rec['c'],prev.cost)
   assert rec['positive']==ledger.loc[key+(rule,),'n']
   for t0 in 'SVA':near(rec['K'+t0]+rec['U'+t0],prev.level+prev.sorting)
   res.append([rec['D']-gain,rec['c']-prev.cost,*[rec['K'+z]+rec['U'+z]-prev.level-prev.sorting for z in 'SVA']])
   if 'Q' in block:continue
   for axis,keys in [('month',np.broadcast_to(s.astype('datetime64[M]').astype(str)[:,None],ok.shape)),('ticker',np.broadcast_to(NAMES,ok.shape)),('t',t.astype(int))]:
    subtotal=[group(axis,label,keys==label) for label in np.unique(keys)]
    for col in 'n positive changed replace KS KV KA US UV UA c D'.split():near(fsum(q[col] for q in subtotal),rec[col])
 print('max D,c,K+U',np.max(np.abs(res),axis=0))
 df=pd.DataFrame(results)
 assert len(res)==162 and len(df)==720
 print(df.groupby('axis').size())
 df.to_csv(D/'attribution670.csv',mode='x',index=False)
 print('PASS')
if __name__=='__main__':calculate()
