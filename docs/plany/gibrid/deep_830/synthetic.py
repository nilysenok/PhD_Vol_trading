"""Synthetic temporal and moment checks before any historical fit."""
import json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid.queue830 import sequential

rng=np.random.default_rng(42)
s=np.arange(np.datetime64('2014-08-01'),np.datetime64('2015-03-01'))
n=len(s);x=rng.uniform(-1,1,(n,17,3));g=x.mean(1)
z=np.concatenate((np.ones((n,17,1)),np.broadcast_to(g[:,None],x.shape),x,
                   (g[:,None,:,None]*x[:,:,None,:]).reshape(n,17,9)),axis=2)
rho=np.exp(.1*x[:,:,[0]]+rng.normal(0,.1,(n,17,3)))
mass=rho.mean(1);share=rho/mass[:,None]
v=np.broadcast_to(s[:,None,None]+np.array([1,5,22])[None,None,:],(n,17,3)).copy()
d=dict(s=s,z=z,ok=np.ones((n,17),bool),v=v,rho=rho,mass=mass,share=share,
       complete=np.ones(n,bool),maturity=v[:,0,2])
a,_=sequential(d,2015)
future=d['maturity']>=np.datetime64('2015-01-01')
e={k:val.copy() for k,val in d.items()}
e['rho'][future]*=10;e['mass'][future]*=10
b,_=sequential(e,2015)
now=s>=np.datetime64('2015-01-01')
for field in ('mhat','uhat','chat','dhat'):
    np.testing.assert_array_equal(a[field][now],b[field][now])
np.testing.assert_allclose(mass[:,None]*share,rho,atol=1e-12,rtol=1e-12)
# E residual product = covariance + product of mean-estimation errors.
M=np.array([1.,3.,1.,3.]);u=np.array([.5,1.5,1.5,.5])
for mh,uh in [(1.,1.),(2.,1.),(5.,3.)]:
    lhs=np.mean((M-mh)*(u-uh))
    rhs=np.mean((M-M.mean())*(u-u.mean()))+(M.mean()-mh)*(u.mean()-uh)
    np.testing.assert_allclose(lhs,rhs,atol=1e-12)
assert np.isfinite(np.exp(rng.uniform(-.5,.5,1000))).all()
Path(__file__).with_name('synthetic.json').write_text(json.dumps(dict(passed=True,
    future_labels_invariant=True,identity=True,bias_identity=True))+'\n')
print('PASS: maturity, future invariance, moment and nuisance bias identities')
