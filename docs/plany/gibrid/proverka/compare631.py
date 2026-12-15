from base631 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows)]:
 a=load(D/(tag+'631.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
old=load(D/'support631.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','prior':'training_days','opened':'personal','feedback':'active'}),load(A/'support.csv'),k)
p=load(D/'params631.csv').rename(columns={'N':'active_days','res':'gradient','l0':'d0','l1':'d1','l2':'d2'})
b=load(A/'params.csv')
from bound631 import verify
for fit in p,b:verify(fit)
table('params',p,b,rows)
cal=load(D/'opened631.csv').rename(columns={'O':'pending','P':'closed','oj':'jo','ov':'vo','pj':'jp','pv':'vp'})
table('dates',cal,load(A/'dates.csv'),['branch','block','s','ticker'])
cov=load(D/'summary631.csv').rename(columns={'pairs':'origins','targets':'first','two':'previous','same':'matched'})
table('coverage',cov,load(A/'coverage.csv'),['branch','block'])
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
assert not fail,len(fail)
print('PASS')
