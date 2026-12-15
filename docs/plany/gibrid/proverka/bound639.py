from score639 import *
def verify(p):
 assert len(p)==972
 np.testing.assert_allclose(p.mass,p.active_days,rtol=0,atol=1.e-10)
 ok=p.identified==1
 assert (abs(p.theta)<=p.bound).all()
 assert (p.loc[~ok,['theta','bound','scale','kkt','clipped']].to_numpy()==0.).all()
 assert (p.loc[ok,['rms','scale','bound']].to_numpy()>0.).all()
 unit=p.rule.str.endswith('U')
 assert (p.loc[ok&unit,'scale']==1).all()
 np.testing.assert_allclose(p.loc[ok&~unit,'scale'],p.loc[ok&~unit,'rms'])
 assert not np.any(p.loc[p.rule.str[-1].isin(['C','E']),'gamma'])
 assert not np.any(ok&(p.active_days<22))
 assert ((p.kkt>=0)&(p.kkt<1.e-9)).all()
 print('kktmax',p.kkt.max(),'bound',sum((abs(p.theta)==p.bound)&ok),'identified',sum(ok),'clip',p.clipped.sum())
if __name__=='__main__':
 verify(load(D/'params639.csv').rename(columns={'N':'active_days'}))
 for q in (D/'decomposition639.csv',P/'early_639/decomposition.csv'):
  f=load(q)
  assert len(f)==162 and (f.cost>=-1.e-15).all()
  a=max(abs(f.gain-f.level-f.sorting+f.cost));b=max(abs(f.sorting-f.between-f.within))
  assert max(a,b)<=1.e-11
  print('gain and sorting',a,b)
 for tag in ('dates','coverage','features','support'):
  assert (P/'early_639'/(tag+'.csv')).read_bytes()==(P/'early_636'/(tag+'.csv')).read_bytes()
  print('prior',tag,'PASS')
 for tag in ('opened','features','support','bars','input'):
  assert (D/(tag+'639.csv')).read_bytes()==(D/(tag+'636.csv')).read_bytes()
  print('own',tag,'PASS')
if __name__=='__main__':
 cal=load(D/'opened639.csv')
 assert (cal.d<cal.s).all()
 np.testing.assert_array_equal(cal.ready,(cal.slots>=24)&(cal.pairs>=1)&(cal.E>0)&(cal.V>0))
 assert ((cal.slots<=51)&(cal.pairs<=50)).all() and not cal[cal.d=='2015-01-20'].slots.any()
 keys=['branch','block','h']
 mass=load(D/'cells639.csv').groupby(keys).weight.sum()
 h=load(D/'params639.csv').groupby(keys).N.max()
 np.testing.assert_allclose(mass,h,rtol=0.,atol=1.e-10)
 print('calendar and mass PASS',len(cal),abs(mass-h).max())
