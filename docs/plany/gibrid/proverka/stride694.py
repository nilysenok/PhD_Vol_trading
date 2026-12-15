from audit694 import *
old=load(D/'coeff693.csv')
c=old[(old.branch=='full')&(old.block=='2015Q2')]
b=c[['b0','bx','bz','bu']].to_numpy().reshape(21,17,3,4)
print('archived strides',b.strides)
p=shapes()
for code,oldcode in OLD.items():
 p[0][CODES.index(code),0]=b[CODES.index(oldcode)]
adjust=np.asfortranarray(p[0][:,0].reshape(-1,4)).reshape(21,17,3,4)
print('new and restored',p[0][:,0].strides,adjust.strides)
assert adjust.strides==b.strides
rng=np.random.default_rng(831)
x=rng.lognormal(size=(61,17,3));t=rng.lognormal(size=x.shape)
y=prior.issue(x,t,b)[0]
z=issue(x,t,p)[0]
fixed=prior.issue(x,t,adjust)[0]
for code,oldcode in OLD.items():
 a=y[:,:,:,CODES.index(oldcode)]
 u=z[:,:,:,CODES.index(code)]
 v=fixed[:,:,:,CODES.index(code)]
 print(code,oldcode,'initial',np.count_nonzero(a!=u),abs(a-u).max(),'restored',np.count_nonzero(a!=v))
 np.testing.assert_equal(a,v)
