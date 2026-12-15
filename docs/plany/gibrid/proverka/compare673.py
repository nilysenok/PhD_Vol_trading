from base673 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows),('decomposition',k+['signal'])]:
 a=load(D/(tag+'673.csv'))
 b=load(A/(tag+'.csv'))
 if tag in ('ledger','probability'):b=b.drop(columns='sha256')
 table(tag,a,b,ids)
counts=load(D/'counts673.csv')
table('counts',counts,load(A/'counts.csv'),rows+['ticker'])
cal=load(D/'opened673.csv')
assert (cal.d<cal.s).all()
table('dates',cal,load(A/'dates.csv'),['branch','block','s'])
p=load(D/'params673.csv').drop(columns='alllast').rename(columns={'ready':'observed'})
a=load(A/'params.csv')
assert max(a.kkt.max(),p.kkt.max())<=1.e-9
table('params',p,a,rows+['ticker'])
g=load(D/'graph673.csv')
table('graph',g,load(A/'graph.csv'),['branch','block','s','ticker'])
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
assert not fail,len(fail)
print('PASS')
