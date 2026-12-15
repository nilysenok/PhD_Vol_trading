from base636 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows)]:
 a=load(D/(tag+'636.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
old=load(D/'support636.csv')
assert len(old)==48
cells=load(D/'cells636.csv')
old=old.merge(cells.assign(trained=cells['count']>0).groupby(k,as_index=False).trained.sum(),on=k,how='left')
assert ((old.trained==17)==(old.lowest>0)).all()
table('support',old.drop(columns=['rows','transitions','history','names','local','lowest']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','train':'training_days','current':'personal','feedback':'active'}),load(A/'support.csv'),k)
p=load(D/'params636.csv').rename(columns={'N':'active_days','res':'gradient','l0':'d0','l1':'d1','l2':'d2'})
b=load(A/'params.csv')
from bound636 import verify
for fit in p,b:verify(fit)
table('params',p,b,rows)
cal=load(D/'opened636.csv').rename(columns={'pairs':'adj','ready':'active'})
table('dates',cal,load(A/'dates.csv'),['branch','block','s','ticker'])
cov=cal.groupby(['branch','block'],as_index=False).active.sum().merge(pd.DataFrame({'h':H}),how='cross')
table('coverage',cov,load(A/'coverage.csv'),k)
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
cells=cells.rename(columns={'x'+str(i):'x'+str((i-1)%10) for i in range(10)})
table('cells',cells,load(A/'cells.csv'),k+['ticker'])
assert not fail,len(fail)
print('PASS')
