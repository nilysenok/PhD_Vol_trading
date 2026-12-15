"""Supplemental synthetic identities only, no input files."""
from core610 import *
assert list(perm+1)==[k for i in range(1,12) for k in (i,i+11)]
E=np.cos(np.arange(22*17).reshape(22,17))
X=build(E);permX=build(E[perm])
for j in [5,8,11]:np.testing.assert_allclose(X[:,j+1],permX[:,j],atol=1.e-14)
for k in 'PDH':
 base=regressors(X,k+'R',np.roll(X,-1,axis=0))
 u=regressors(X,k+'U',np.roll(X,-1,axis=0))
 a=regressors(X,k+'C',np.roll(X,-1,axis=0))
 np.testing.assert_array_equal(u[:,:4],base[:,:4])
 np.testing.assert_array_equal(a[:,:4],base[:,:4])
 np.testing.assert_array_equal(a[:,4],np.roll(base[:,4],-1))
 np.testing.assert_array_equal(a[:,5],a[:,3]*a[:,4])
print('Synthetic permutation and cyclic controls PASS')
