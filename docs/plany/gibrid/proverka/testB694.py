from coreA694 import *
b,g,q=shapes()
x=np.random.default_rng(42).normal(size=(7,17,3,4))
x[:,:,:,0]=1.
b[:]=np.random.default_rng(12).normal(size=b.shape)*.1
for offset in (0,6,12):
 b[offset+1]=b[offset+2]=b[offset]
q[:]=.5
g.fill(0.)
for a in actions(x,(b,g,q))[:2]:
 for j in (0,6,12):
  np.testing.assert_equal(a[:,:,:,j],a[:,:,:,j+2])
  np.testing.assert_equal(a[:,:,:,j],a[:,:,:,j+1])
for j in (0,6,12):b[j+2,:,:,:,2:]=0
for a in actions(x,(b,g,q))[:2]:
 for j in (0,6,12):
  assert abs(a[:,:,:,j]-a[:,:,:,j+2]).max()>.01
print('PASS R=E=L full inputs, different E after omission')
