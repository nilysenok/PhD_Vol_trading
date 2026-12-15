from score654 import *
def get(tag):return load(D/(tag+'654.csv'))
p=get('params');g=get('graph');cal=get('opened')
g=g.merge(cal,on=['branch','block','s'],validate='many_to_one')
valid=g.ready==1
assert ((g.n<=22)&(g.n>=0)).all()
assert (g.complete[valid]==1).all() and (g.n[valid]==22).all()
assert g.loc[~valid,['upper','lower']].isna().all().all()
assert (g.loc[~valid,['w','distL','distU']]==0).all().all()
t=g[valid]
assert (t.upper<t.d).all() and (t.lower<t.d).all() and (t.d<t.s).all()
assert (t.distL>1.e-12).all() and (t.distU>1.e-12).all()
np.testing.assert_allclose(t.w,t.distL/(t.distL+t.distU),rtol=0.,atol=1.e-13)
print('totals',len(g),len(t),g.n.min(),g.complete.sum())
for key,v in g.groupby(['branch','block']):
 r=v.groupby('s').ready.sum()
 print(key,len(v),v.ready.sum(),v.complete.sum(),v.n.min(),1.-v.ready.mean(),(r<17).sum(),(r==0).sum())
print(p.kkt.max(),p.capped.sum())
q=get('freeze').pivot(index=['branch','block','h'],columns='rule',values='sha256')
assert (q[['SC','VC','AC']].nunique(axis=1)==1).all()
print('PASS')
