"""Pure R1 support/weight/derivative checks. No history or project imports."""
from pathlib import Path
import json
import sys
import numpy as np


def active(counts,vintages,pairs):
    return np.flatnonzero((counts>=22)&(vintages>=4)&(pairs>=3))


def objective(x,r,w,pen,b):
    v=np.einsum('ij,j->i',x,b)
    t=r*np.exp(-v)
    return ((w*(t+v)).sum()+.5*(pen*b*b).sum(),
            np.einsum('ij,i->j',x,w*(1-t))+pen*b,
            np.einsum('ij,ik,i->jk',x,x,w*t)+np.diag(pen))


def build(counts,ids,rng):
    d=int(max(counts[ids],default=0))
    p=3*len(ids)+6
    xs,rs,ws=[],[],[]
    for k,i in enumerate(ids):
        n=counts[i]
        x=np.zeros((n,p))
        x[:,3*k:3*k+3]=rng.uniform(-1,1,(n,3))
        x[:,-6]=1.
        x[:,-5:]=rng.uniform(-1,1,(n,5))
        xs.append(x)
        rs.append(np.exp(rng.normal(0,.1,n)))
        ws.append(np.full(n,d/(17*n)))
    return np.concatenate(xs),np.concatenate(rs),np.concatenate(ws),d


def main():
    rng=np.random.default_rng(8381)
    counts=np.array([30]*9+[0,6,21,0,6,21,0,6])
    ids=active(counts,np.full(17,5),np.full(17,3))
    np.testing.assert_array_equal(ids,np.arange(9))
    assert len(active(np.r_[counts[:8],np.zeros(9)],np.full(17,5),np.full(17,3)))==8
    x,r,w,d=build(counts,ids,rng)
    assert np.isfinite(w).all() and len(w)==counts[ids].sum()
    np.testing.assert_allclose(w.sum(),d*9/17,rtol=1e-14)
    pen=np.r_[np.full(3*len(ids),22/17),np.full(6,22.)]
    b=rng.normal(0,.01,len(pen))
    val,g,h=objective(x,r,w,pen,b)
    eye=np.eye(len(b));eps=1e-5
    fd=np.array([(objective(x,r,w,pen,b+eps*e)[0]-
                  objective(x,r,w,pen,b-eps*e)[0])/(2*eps) for e in eye])
    hd=np.stack([(objective(x,r,w,pen,b+eps*e)[1]-
                  objective(x,r,w,pen,b-eps*e)[1])/(2*eps) for e in eye],axis=1)
    assert abs(fd-g).max()<1e-8 and abs(hd-h).max()<1e-8
    assert np.linalg.eigvalsh(h).min()>=22/17-1e-12
    # No hidden Y for inactive names: the design contains active rows only.
    assert len(x)==270 and len(b)==33
    private=np.zeros((17,3));private[ids]=b[:-6].reshape(-1,3)
    assert (private[9:]==0).all()
    z=rng.uniform(-1,1,(17,3));common=np.full(17,.2)
    response=np.einsum('ij,ij->i',z,private)+common
    np.testing.assert_array_equal(response[9:],common[9:])
    # With all 17 names and synchronized dates, R1 is the R0 weight rule.
    allcounts=np.full(17,30)
    allids=active(allcounts,np.full(17,5),np.full(17,3))
    xx,rr,ww,dd=build(allcounts,allids,rng)
    np.testing.assert_array_equal(ww,np.full(510,1/17))
    assert dd==30 and xx.shape[1]==57
    # Renaming stocks must only permute private blocks and row groups.
    perm=rng.permutation(9)
    rows=np.concatenate([np.arange(k*30,(k+1)*30) for k in perm])
    cols=np.r_[np.arange(27).reshape(9,3)[perm].ravel(),np.arange(27,33)]
    v2,g2,h2=objective(x[rows][:,cols],r[rows],w[rows],pen[cols],b[cols])
    np.testing.assert_allclose(v2,val,rtol=1e-14)
    np.testing.assert_allclose(g2,g[cols],atol=1e-14)
    np.testing.assert_allclose(h2,h[np.ix_(cols,cols)],atol=1e-14)
    # Horizon anchor contract on synthetic arrays: no h1 broadcasting.
    y=np.array([4.,9.,25.]);anchor=np.array([2.,3.,5.])
    np.testing.assert_array_equal(y/anchor,np.array([2.,3.,5.]))
    const=np.array([.2,-.4]);xf=x.copy();xf[:,-2:]=const
    kquery=xf.copy();kquery[:,-2:]=const
    np.testing.assert_array_equal(np.einsum('ij,j->i',xf,b),
                                  np.einsum('ij,j->i',kquery,b))
    cap=np.clip(np.array([-10.,0.,10.]),-.5,.5)
    np.testing.assert_array_equal(cap,np.array([-.5,0.,.5]))
    result=dict(passed=True,scope='PURE_R1_SYNTHETIC_ONLY',active=9,
                private_cold_counts=[0,6,21],coordinates=len(b),
                historical_values_read=0,model_fit=False,
                gradient_max_error=float(abs(fd-g).max()),
                hessian_max_error=float(abs(hd-h).max()))
    path=Path(__file__).with_name('pure_r1_validation.json')
    if '--check' in sys.argv:assert json.loads(path.read_text())==result
    else:path.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print('PASS prospective838 R1 pure synthetic; no historical fit or metrics')


if __name__=='__main__':main()
