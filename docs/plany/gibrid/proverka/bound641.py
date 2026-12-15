from score641 import *
def verify(p):
 assert len(p)==972
 np.testing.assert_allclose(p.mass,p.active_days,rtol=0,atol=1.e-10)
 ok=p.identified==1
 assert (abs(p.theta)<=p.bound).all()
 assert (p.loc[~ok,['theta','bound','scale','kkt','clipped']].to_numpy()==0.).all()
 assert (p.loc[ok,['rms','scale','bound']].to_numpy()>0.).all()
 assert not np.any(ok&(p.active_days<22))
 assert ((p.kkt>=0)&(p.kkt<1.e-9)).all()
 print('kktmax',p.kkt.max(),'bound',sum((abs(p.theta)==p.bound)&ok),'identified',sum(ok),'clip',p.clipped.sum())
if __name__=='__main__':
 verify(load(D/'params641.csv').rename(columns={'N':'active_days'}))
 for q in (D/'decomposition641.csv',P/'early_641/decomposition.csv'):
  f=load(q)
  assert len(f)==162 and (f.cost>=-1.e-15).all()
  a=max(abs(f.gain-f.level-f.sorting+f.cost));b=max(abs(f.sorting-f.between-f.within))
  assert max(a,b)<=1.e-11
  print('gain and sorting',a,b)
 for tag in ('dates','coverage','features','support'):
  assert (P/'early_641'/(tag+'.csv')).read_bytes()==(P/'early_636'/(tag+'.csv')).read_bytes()
  print('prior',tag,'PASS')
 for tag in ('opened','features','support','bars','input'):
  assert (D/(tag+'641.csv')).read_bytes()==(D/(tag+'636.csv')).read_bytes()
  print('own',tag,'PASS')
if __name__=='__main__':
 cal=load(D/'opened641.csv')
 assert (cal.d<cal.s).all()
 np.testing.assert_array_equal(cal.ready,(cal.slots>=24)&(cal.pairs>=1)&(cal.E>0)&(cal.V>0))
 assert ((cal.slots<=51)&(cal.pairs<=50)).all() and not cal[cal.d=='2015-01-20'].slots.any()
 keys=['branch','block','h']
 mass=load(D/'cells641.csv').groupby(keys).weight.sum()
 h=load(D/'params641.csv').groupby(keys).N.max()
 np.testing.assert_allclose(mass,h,rtol=0.,atol=1.e-10)
 print('calendar and mass PASS',len(cal),abs(mass-h).max())
 params=load(D/'params641.csv')
 assert (params.loc[~params.rule.str.endswith('G'),'imbalance']<=1.e-10).all()
 assert (params.clipped>=params.reduced).all()
 print('max_sum',params.loc[~params.rule.str.endswith('G'),'imbalance'].max())
 m=load(D/'members641.csv')
 c=load(D/'cells641.csv')
 geom=cal.merge(c,on=['branch','block','ticker'],how='inner')
 by=keys+['s']
 truth=geom.assign(expected=(geom.ready==1)&(geom['count']>0)).groupby(by).expected.sum()
 assert m.set_index(by).sort_index().n.equals(truth)
 small=(m.n<2).groupby([m.branch,m.block,m.h]).sum()
 np.testing.assert_array_equal(params.small,small.reindex(params.set_index(keys).index))
 print('members',len(m),'small',m[m.n<2].shape[0])
 for q in (D/'decomposition641.csv',P/'early_641/decomposition.csv'):
  f=load(q)
  err=abs(f.within_date+f.between_date-f.sorting).max()
  assert err<1.e-11
  print('date split PASS',err)
 assert (params.imbalance<=1.e-10).all()
 cnt=m.groupby(keys).n.sum().reindex(params.set_index(keys).index).values
 assert (params.positive<=cnt).all()
 assert (params.weight<=params.positive+1.e-10).all()
 assert (params.final2<=params.parent2+1.e-10).all()
 eq=params.rule.str.endswith('G')
 np.testing.assert_array_equal(params[eq].positive,cnt[eq]*params[eq].identified)
 np.testing.assert_array_equal(params[eq].parent2,params[eq].final2)
 prior=params.assign(t=params.rule.str[0],k=params.rule.str[1]).pivot(index=keys+['t'],columns='k',values='weight')
 np.testing.assert_allclose(prior.R,prior.L,atol=1.e-10)
 np.testing.assert_allclose(prior.R,prior.C,atol=1.e-10)
 np.testing.assert_allclose(prior.R+prior.U,prior.G,atol=1.e-10)
 print('all weights, contraction PASS',params.imbalance.max())
 print(params.groupby('rule')[['clipped','reduced']].sum())
