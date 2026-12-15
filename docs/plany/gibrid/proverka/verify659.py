from base659 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
def warm(name):
 t=load(A/(name+'.csv'))
 for c in t.columns:
  if c.startswith(("check","rms")):
   assert ((t[c]=='')==(t.N==0)).all()
   t[c]=t[c].where(t.N>0,'0').astype(float)
 return t
k=['branch','block','h']
for tag,ids in [('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows),('decomposition',k+['signal'])]:
 a=load(D/(tag+'659.csv'))
 b=load(A/(tag+'.csv'))
 if tag in ('ledger','probability'):b=b.drop(columns='sha256')
 table(tag,a,b,ids)
counts=load(D/'counts659.csv')
table('counts',counts,load(A/'counts.csv'),rows+['ticker'])
u=k+['ticker']
u=u+['signal']
table('transfer',load(D/'contribution659.csv'),load(A/'transfer.csv'),u)
p=load(D/'support659.csv')
fit=p[['branch','block','N','base_t','history']+['rms'+r for r in M]].copy().rename(columns={'history':'active'})
for c in p.columns:
 if c.startswith('cos'):fit['check'+c[3:]]=p[c]
table('fit',fit,warm('fit'),k[:2])
s=load(D/'support618.csv').groupby(k[:2])[['active','second']].min().rename(columns={'active':'available','second':'eligible'}).astype(int)
r=fit.copy()
r['minimum']=p[['cur1','cur5','cur22']].min(1)
r['passed']=p.active
r=r.join(s,on=k[:2]).fillna(-1)
table('support',r,warm('support'),k[:2])
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
a=load(D/'moments659.csv');b=load(A/'moments.csv')
a['reason']=np.where(a.active,'ready','cold')
for c in 'abuw':a['mass'+c]=a.active.astype(float)
for c in 'REK':
 a['gap'+c]*=-1
 a['tied'+c]=a['tied'+c].replace({'True':'1','False':'0'}).astype(float)
 a=a.rename(columns={t+c:g+c for t,g in [('lam','alpha'),('minimum','margin'),('square','sq')]})
a=a.rename(columns=dict(rowsa='oldRows',rowsw='newRows',total0='oldTotal',n0='oldN',first0='oldFirst',last0='oldLast',total1='newTotal',n1='newN',first1='newFirst',last1='newLast',bound='lower'))
table('cold',a[u+['N','reason','t']],b[u+['N','reason','t']],u)
for col in b.columns:
 if col in u+['N','reason','t']:continue
 assert (b.loc[b.reason=='cold',col]=='').all()
a=a[a.reason=='ready'].copy();b=b[b.reason=='ready'].copy()
for col in b.columns:
 if col not in u+['reason','oldFirst','oldLast','newFirst','newLast']:
  a[col]=a[col].astype(float);b[col]=b[col].astype(float)
table('moments',a[b.columns],b,u)
assert not fail,len(fail)
print('PASS')
