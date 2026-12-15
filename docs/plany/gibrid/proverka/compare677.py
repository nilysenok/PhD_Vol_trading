from base677 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows),('decomposition',k+['signal'])]:
 a=load(D/(tag+'677.csv'))
 b=load(A/(tag+'.csv'))
 if tag in ('ledger','probability'):b=b.drop(columns='sha256')
 table(tag,a,b,ids)
counts=load(D/'counts677.csv')
table('counts',counts,load(A/'counts.csv'),rows+['ticker'])
cal=load(D/'opened677.csv')
assert (cal.d<cal.s).all()
table('dates',cal,load(A/'dates.csv'),['branch','block','s'])
p=load(D/'params677.csv').drop(columns='alllast').rename(columns={'ready':'observed'})
a=load(A/'params.csv')
assert max(a.kkt.max(),p.kkt.max())<=1.e-9
table('params',p,a,rows+['ticker'])
g=load(D/'graph677.csv')
assert np.array_equal(g['mask'].astype(int).map(lambda j:bin(j).count('1')),g.n)
for i,nm in enumerate(sorted(g.ticker.unique())):assert not (g[g.ticker==nm]['mask'].astype(int)&(1<<i)).any()
table('graph',g,load(A/'graph.csv'),['branch','block','s','ticker'])
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
assert not fail,len(fail)
print('PASS')
