from base658 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
def warm(name):
 t=load(A/(name+'.csv'))
 for c in t.columns:
  if c.startswith('check'):
   assert ((t[c]=='')==(t.N==0)).all()
   t[c]=t[c].where(t.N>0,'0').astype(float)
 return t
k=['branch','block','h']
for tag,ids in [('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows),('decomposition',k+['signal'])]:
 a=load(D/(tag+'658.csv'))
 b=load(A/(tag+'.csv'))
 if tag in ('ledger','probability'):b=b.drop(columns='sha256')
 table(tag,a,b,ids)
counts=load(D/'counts658.csv')
table('counts',counts,load(A/'counts.csv'),rows+['ticker'])
u=k+['ticker']
table('moments',load(D/'moments658.csv'),load(A/'moments.csv'),u)
table('target',load(D/'target658.csv'),load(A/'target.csv'),k[:2]+['v'])
cont=load(D/'contribution658.csv')
cont.signal+='R'
table('transfer',cont,load(A/'transfer.csv'),u+['signal'])
fit=load(D/'params658.csv')
p=load(D/'support658.csv')
for col in p.columns:
 if col.startswith('cos'):fit['check'+col[3:]]=p[col]
table('fit',fit,warm('fit'),k[:2])
s=load(D/'support618.csv').groupby(k[:2])[['active','second']].min().rename(columns={'active':'available','second':'eligible'}).astype(int)
r=fit.copy()
for col in r.columns:
 if col.startswith(('norm2','price','gain','linear')):r[col]=0.
r['minimum']=p[['cur1','cur5','cur22']].min(1)
r['passed']=p.active
r=r.join(s,on=k[:2]).fillna(-1)
table('support',r,warm('support'),k[:2])
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
assert not fail,len(fail)
print('support/source PASS')
