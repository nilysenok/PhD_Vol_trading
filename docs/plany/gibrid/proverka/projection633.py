from score633 import *
f=load(D/'params633.csv')
c=load(D/'cells633.csv');s=load(D/'support633.csv')
e=load(D/'opened633.csv')
t=load(D/'summary633.csv')
k=['branch','block','h']
assert len(f)==972 and len(c)==16320
assert f.groupby(k).N.nunique().eq(1).all()
assert c.o.between(2,21).all() and (c.weight>0).all() and (c.weight<=c['count']).all()
mass=c.groupby(k).weight.sum()
np.testing.assert_allclose(mass,f.groupby(k).N.max().loc[mass.index],atol=1.e-10,rtol=0.)
assert (c.filter(regex='^x').abs()<=1.).all().all()
assert not c.duplicated([*k,'ticker','o']).any()
print('max weighted mass error',abs(mass-f.groupby(k).N.max().loc[mass.index]).max())
print('singletons',(c['count']==1).sum())
for r in t.itertuples():
 q=e[(e.block==r.block)&(e.branch==r.branch)]
 sub=c[(c.branch==r.branch)&(c.block==r.block)&(c.h==r.h)]
 z=q.merge(sub,left_on=['ticker','O'],right_on=['ticker','o'],how='left')
 assert r.known==z['count'].notna().sum() and r.active==(q.O>=2).sum()
 assert r.first==r.origins and r.origins==(q.O+q.P).max()
print('known and active counts verified',len(t))
print('zero steps',f[f.N>0].groupby('rule').step.min().to_dict())
print('PASS')
