from base632 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows)]:
 a=load(D/(tag+'632.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
old=load(D/'support632.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','prior':'training_days','opened':'personal','feedback':'active'}),load(A/'support.csv'),k)
p=load(D/'params632.csv').rename(columns={'N':'active_days','res':'gradient','l0':'d0','l1':'d1','l2':'d2'})
b=load(A/'params.csv')
from bound632 import verify
for fit in p,b:verify(fit)
table('params',p,b,rows)
cal=load(D/'opened632.csv').rename(columns={'O':'pending','P':'closed','oj':'jo','ov':'vo','pj':'jp','pv':'vp'})
table('dates',cal,load(A/'dates.csv'),['branch','block','s','ticker'])
cov=load(D/'summary632.csv').rename(columns={'pairs':'origins','targets':'first','two':'previous','same':'matched'})
table('coverage',cov,load(A/'coverage.csv'),['branch','block'])
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
assert not fail,len(fail)
print('PASS')
for root in (A,A.parent/'early_631'):
 path=root/'ledger.csv'
 assert path.read_bytes()==subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(repo))],cwd=D) if root!=A else path.is_file()
for now,prior in zip(('MZ','IZ','BZ'),('MR','IE','BR')):
 a,b=[df[df.rule==tag].drop(columns='rule').set_index(k).sort_index() for df,tag in [(load(A/'ledger.csv'),now),(load(A.parent/'early_631/ledger.csv'),prior)]]
 print('primary exact SHA',now,prior,(a.sha256==b.sha256).sum(),'of',len(a))
 pd.testing.assert_frame_equal(a.drop(columns='sha256'),b.drop(columns='sha256'),rtol=1.e-10,atol=1.e-11)
assert (cov.error<=1.e-14).all() and (load(A/'coverage.csv').error<=1.e-14).all()
assert (cov.records==cov.origins*17).all()
print('PASS primary controls')
