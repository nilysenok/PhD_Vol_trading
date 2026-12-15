from actions784 import *
from core783 import issue
gen=np.random.default_rng(59)
x=gen.integers(-U,U,(9,17,5));x[:,:,0]=1;x[1]=0
xp=gen.uniform(.1,.4,(9,17))
old=[(np.arange(30),gen.integers(-U,U,(30,17,4)))]
r=[gen.integers(1,U*4,(30,17))]
for a,b in [(old,r),([],[])]:
 f,u,*_=actions(x,xp,a,b,5)
 y,_,_=issue(x,xp,a,b,5)
 np.testing.assert_equal(f[:,:,[0,2,9,16,23]],y[:,:,[0,1,5,9,13]])
 assert not u[1].any()
 assert np.all(f>0) and np.isfinite(f).all()
 if not a:assert not u.any()
print('PASS')
