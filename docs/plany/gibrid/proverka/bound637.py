from score637 import *
def verify(p):
 assert len(p)==864
 b=p[['b'+str(k) for k in range(18)]].values
 np.testing.assert_allclose(np.linalg.norm(b,axis=1),p.step,rtol=1e-10,atol=1e-11)
 assert (p.norm>=0).all() and (p.energy>=0).all() and (p.step<=.5).all()
 np.testing.assert_allclose(p.step,np.minimum(.5,p.norm/(22+4*p.energy)),rtol=1e-10,atol=1e-11)
 assert (p.delta+ p.step*p.norm-2*p.step**2*p.energy<=1.e-9).all()
 assert not np.any(b[p.rule.str.endswith('G'),1:])
 assert not np.any(b[p.block=='2015Q1'])
 assert np.isfinite(b).all()
 print('bounds',len(p),'zero',sum(p.step==0),'cap',sum(p.step==.5),'max',p.step.max())
if __name__=='__main__':
 verify(load(D/'params637.csv'))
 g=load(D/'gains637.csv')
 np.testing.assert_allclose(g.gain,g.linear+g.logpart,atol=1e-11)
 np.testing.assert_allclose(g.gain,g.pos+g.neg,atol=1e-11)
 assert (g.up>=g.false_up).all()
 assert len(g)==54*3*6
 dates=load(D/'opened637.csv')
 assert (dates.d<dates.s).all()
 assert ((dates.candidates<=49)&(dates.candidates>=0)).all()
 assert not dates.loc[dates.peak==-1,['n','s0','active']].to_numpy().any()
 valid=dates[dates.peak!=-1]
 assert ((valid.n>=8)&(valid.n<=16)&(valid.s0!=0)&(abs(valid.s0)<=valid.n)&(valid.peak>=1)&(valid.peak<=49)).all()
 cov=load(D/'summary637.csv')
 assert (cov.active==cov.opposite+cov.flat+cov.same).all()
 print('active',dates.active.sum(),'calendar PASS',len(dates))
 v=load(D/'cells637.csv')
 mass=v.groupby(['branch','block','h']).weight.sum()
 h=load(D/'params637.csv').groupby(['branch','block','h']).N.max()
 np.testing.assert_allclose(mass,h,rtol=0.,atol=1.e-10)
 print('mass PASS',abs(mass-h).max())
