"""Primary/independent R1 formulas/design/solvers/query; artificial arrays only."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import core838 as main
from ordinary import objective,solve,design
from issue import issue
rng=np.random.default_rng(108381)
counts=np.r_[np.arange(24,33),[0,6,21,0,6,21,0,6]];idx=np.repeat(np.arange(17),counts)
s=np.concatenate([np.arange(n)+3*j for j,n in enumerate(counts)])
z=rng.uniform(-1,1,(len(idx),3));c=rng.uniform(0,1,(len(idx),3));q=rng.uniform(-1,1,(len(idx),2));rho=np.exp(rng.normal(0,.3,len(idx)))
active=np.arange(17)<9;ids=np.flatnonzero(active);pp=[];ss=[];ownparams={}
for head in ('N','A','V'):
    selected,x,w,pen,D=design(z,c,q,idx,s,ids,head)
    a=main.design(idx,s,z,c,q,active,head)
    for key,value in [('take',selected),('x',x),('weights',w),('pen',pen)]:np.testing.assert_array_equal(a[key],value)
    assert a['D']==D
    beta,cert=main.solve(x,rho[selected],w,pen);ind,ic=solve(x,rho[selected],w,pen)
    np.testing.assert_allclose(beta,ind,atol=1.e-11,rtol=0)
    b=rng.normal(0,.01,len(beta));delta,g,H=objective(x,rho[selected],w,pen,b);primary=main.moments(x,rho[selected],w,pen,b)
    np.testing.assert_allclose(delta,primary['delta'],atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(g,primary['gradient'],atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(H,primary['hessian'],atol=1.e-12,rtol=1.e-12)
    p,shared=main.unpack(beta,ids,head);pp.append(p);ss.append(shared)
    personal=np.zeros((17,3));personal[ids]=ind[:3*len(ids)].reshape(-1,3)
    ownparams[head]=(personal,ind[3*len(ids):])
zq=rng.uniform(-1,1,(4,17,3));zq[:,9:]=np.nan;zq[0,0]=np.nan
cq=rng.uniform(0,1,(4,3));qq=rng.uniform(-1,1,(4,2));cq[2]=np.nan;qq[2]=np.nan
parent=np.ones((4,17));known=np.array([1,1,0,1],bool);path=np.ones_like(parent,bool);legacy=path.copy();legacy[:,9:]=False;q0=np.array([.1,.2])
f,meta=main.predict(np.array(pp),np.array(ss),active,parent,zq,cq,qq,q0,known,path,legacy)
g,raw,m=issue(zq,cq,qq,q0,parent,active,legacy,path,known,ownparams)
np.testing.assert_allclose(f,g,atol=1.e-11,rtol=1.e-11)
np.testing.assert_allclose(meta['uncapped'],raw,atol=1.e-11,rtol=1.e-11,equal_nan=True)
for left,right in [('common_ready','common_ready'),('private_ready','private_ready'),('common_only','common_only'),('eligible','ready')]:np.testing.assert_array_equal(meta[left],m[right])
print('PASS independent primarycore design/objective/gradient/Hessian/solver/unpack/query/mixed masks')
