from baseB694 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows),('decomposition',k+['signal'])]:
 a=load(D/(tag+'694.csv'))
 b=load(A/(tag+'.csv'))
 if tag in ('ledger','probability'):b=b.drop(columns='sha256')
 table(tag,a,b,ids)
counts=load(D/'counts694.csv')
table("counts",counts.drop(columns="changed"),load(A/'counts.csv'),rows+['ticker'])
assert not fail,len(fail)
print('PASS')
