from base644 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows),('decomposition',k+['signal'])]:
 a=load(D/(tag+'644.csv'))
 b=load(A/(tag+'.csv'))
 if tag in ('ledger','probability'):b=b.drop(columns='sha256')
 table(tag,a,b,ids)
counts=load(D/'counts644.csv').drop(columns='different').rename(columns={'xp':'different'})
table('counts',counts,load(A/'counts.csv'),rows+['ticker'])
effect=load(D/'effect644.csv')
np.testing.assert_allclose(effect.linear-effect.cost,effect.hit+effect.rest,atol=1.e-11)
loss=load(D/'ledger644.csv').set_index(rows).loss
for key,r in effect.set_index(rows).iterrows():
 assert abs(loss.loc[key[:-1]+(key[-1][0]+'C',)]-loss.loc[key]-r.hit-r.rest)<1e-11
table('effect',effect,load(A/'effects.csv'),rows)
s=load(D/'support642.csv').rename(columns={'lowest':'pairs','n0':'v0','n1':'v1','n2':'vu'})
s=s.merge(load(D/'support644.csv').rename(columns={'active':'active_size','current':'minimum_now'}),on=k+['signal'])
table('support',s,load(A/'support.csv'),k+['signal'])
cal=load(D/'opened644.csv')
names=['pairs','seen']+['count'+str(i) for i in range(6)]+['age'+str(i) for i in range(6)]
cal=cal.rename(columns={'x'+str(i):col for i,col in enumerate(names)})
assert (cal.u<cal.s).all()
table('dates',cal,load(A/'dates.csv'),['branch','block','s','ticker'])
p=load(D/'params644.csv')
a=load(A/'params.csv')
assert max(a.kkt.max(),p.kkt.max())<=1.e-9
table('params',p,a,rows+['ticker'])
pi=load(P/'early_642/probability.csv').set_index(rows)
cur=load(A/'probability.csv').set_index(rows)
assert len(cur)==162 and (pi.loc[cur.index].sha256==cur.sha256).all()
old=load(P/'early_642/ledger.csv').set_index(rows)
out=load(A/'ledger.csv').set_index(rows)
for key,r in out.iterrows():
 if key[-1].endswith('C'):assert old.loc[key[:-1]+(key[-1][0]+'R',)].sha256==r.sha256
print('162 primary parent SHA fixtures PASS')
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
assert not fail,len(fail)
print('PASS')
