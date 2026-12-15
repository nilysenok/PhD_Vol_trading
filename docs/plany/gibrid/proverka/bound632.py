from score632 import *
def verify(p):
 assert len(p)==1188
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
 verify(load(D/'params632.csv'))
 g=load(D/'gains632.csv')
 np.testing.assert_allclose(g.gain,g.linear+g.logpart,atol=1e-11)
 np.testing.assert_allclose(g.gain,g.pos+g.neg,atol=1e-11)
 assert (g.up>=g.false_up).all()
 assert len(g)==54*3*8
 for br,sub in load(D/'opened632.csv').groupby('branch'):
  assert (sub.O<=21).all()
  for jj,vv,v in [('oj','ov','O'),('pj','pv','P')]:
   f=sub[sub[v]>0]
   assert ((f[jj]<f[vv])&(f[vv]<f.s)).all()
   assert (sub.loc[sub[v]==0,[jj,vv]]=='NaT').all().all()
  for _,q in sub.groupby('ticker'):
   n=(q.O+q.P).diff().dropna()
   assert n.between(0,1).all()
  print(br,len(sub),'daily observations checked')
