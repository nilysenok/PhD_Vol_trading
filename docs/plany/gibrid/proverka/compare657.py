from base657 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows),('decomposition',k+['signal'])]:
 a=load(D/(tag+'657.csv'))
 b=load(A/(tag+'.csv'))
 if tag in ('ledger','probability'):b=b.drop(columns='sha256')
 table(tag,a,b,ids)
counts=load(D/'counts657.csv')
table('counts',counts,load(A/'counts.csv'),rows+['ticker'])
u=k+['ticker']
mom=load(D/'moments657.csv').rename(columns={'n':'count'})
mom.loc[mom['count']==0,'last']='NaT'
table('moments',mom,load(A/'moments.csv'),u)
table('transfer',load(D/'contribution657.csv'),load(A/'transfer.csv'),u)
fit=load(D/'params657.csv').rename(columns=dict(mag='abs_e',norm='norm2',cost='price',rmsa='step0',rmsb='step1',rmsc='step2'))
fit['active']=fit.N>=22
table('fit',fit,load(A/'fit.csv'),k[:2])
assert not fail,len(fail)
print('PASS')
