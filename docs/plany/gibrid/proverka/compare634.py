from base634 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows)]:
 a=load(D/(tag+'634.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
old=load(D/'support634.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','prior':'training_days','opened':'personal','feedback':'active'}),load(A/'support.csv'),k)
fields=dict(channel='signal',model='kind',z='state',N='active_days',freq='rate',group='cohort',err='gap',mg='wG',mh='wH',mu='wU',gc='cG',gd='dG',hc='cH',hd='dH',uc='cU',ud='dU')
p=load(D/'params634.csv').rename(columns=fields)
b=load(A/'params.csv')
assert max(p.gap.max(),b.gap.max())<=1.e-11
table('params',p,b,k+['signal','kind','state','ticker'])
cal=load(D/'opened634.csv').rename(columns={'O':'pending','P':'closed','oj':'jo','ov':'vo','pj':'jp','pv':'vp'})
table('dates',cal,load(A/'dates.csv'),['branch','block','s','ticker'])
cov=load(D/'summary634.csv').rename(columns={'pairs':'origins','targets':'first','two':'previous','same':'matched'})
table('coverage',cov,load(A/'coverage.csv'),k)
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()

assert not fail,len(fail)
print('PASS')
