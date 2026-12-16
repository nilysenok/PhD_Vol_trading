"""Pure synthetic checks of prospective838; no project imports or data."""
from pathlib import Path
import json
import sys
import numpy as np


def objective(x,r,w,pen,b):
    v=np.einsum('ij,j->i',x,b)
    a=r*np.exp(-v)
    return ((w*(a+v)).sum()+.5*(pen*b*b).sum(),
            np.einsum('ij,i->j',x,w*(1-a))+pen*b,
            np.einsum('ij,ik,i->jk',x,x,w*a)+np.diag(pen))


def main():
    rng=np.random.default_rng(838)
    n=17
    days=24
    z=rng.uniform(-1,1,(days,n,3))
    c=rng.uniform(-1,1,(days,3))
    q=rng.uniform(-1,1,(days,2))
    x=np.zeros((days*n,57))
    for i in range(n):x[i::n,3*i:3*i+3]=z[:,i]
    x[:,51]=1
    x[:,52:55]=np.repeat(c,n,axis=0)
    x[:,55:]=np.repeat(q,n,axis=0)
    w=np.full(len(x),1/n)
    r=np.exp(rng.normal(0,.1,len(x)))
    pen=np.r_[np.full(51,22/n),np.full(6,22.)]
    b=rng.normal(0,.02,57)
    value,g,h=objective(x,r,w,pen,b)
    eps=1e-5
    eye=np.eye(57)
    fd=np.array([(objective(x,r,w,pen,b+eps*e)[0]-
                  objective(x,r,w,pen,b-eps*e)[0])/(2*eps) for e in eye])
    assert np.max(abs(fd-g))<1e-8
    hd=np.stack([(objective(x,r,w,pen,b+eps*e)[1]-
                  objective(x,r,w,pen,b-eps*e)[1])/(2*eps) for e in eye],axis=1)
    assert np.max(abs(hd-h))<1e-8
    assert np.linalg.eigvalsh(h).min()>=22/n-1e-12
    np.testing.assert_array_equal(w.reshape(days,n).sum(1),np.ones(days))
    # Common response and repeated common outcomes are one date's loss.
    raw=rng.normal(0,.1,days)
    rho=np.exp(rng.normal(0,.1,days))
    lhs=np.sum(np.repeat((rho*np.exp(-raw)+raw)[:,None],n,axis=1)/n)
    np.testing.assert_allclose(lhs,np.sum(rho*np.exp(-raw)+raw),rtol=1e-14)
    perm=rng.permutation(n)
    row=np.arange(days*n).reshape(days,n)[:,perm].ravel()
    cols=np.r_[np.arange(51).reshape(n,3)[perm].ravel(),np.arange(51,57)]
    vp,gp,hp=objective(x[row][:,cols],r[row],w[row],pen[cols],b[cols])
    np.testing.assert_allclose(vp,value,rtol=1e-14)
    np.testing.assert_allclose(gp,g[cols],atol=1e-14)
    np.testing.assert_allclose(hp,h[np.ix_(cols,cols)],atol=1e-14)
    const=np.array([.2,-.4])
    x0=x.copy();x0[:,55:]=const
    query=x0.copy();query[:,55:]=const
    np.testing.assert_array_equal(np.einsum('ij,j->i',x0,b),np.einsum('ij,j->i',query,b))
    f=np.exp(np.clip(np.array([-10.,0.,10.]),-.5,.5))
    np.testing.assert_array_equal(f,np.exp(np.array([-.5,0.,.5])))
    result=dict(passed=True,scope='PURE_SYNTHETIC_ONLY',coordinates=57,
                historical_values_read=0,model_fit=False,
                gradient_max_error=float(np.max(abs(fd-g))),
                hessian_max_error=float(np.max(abs(hd-h))))
    out=Path(__file__).with_name('pure_validation.json')
    data=json.dumps(result,indent=2,sort_keys=True)+'\n'
    if '--check' in sys.argv:assert json.loads(out.read_text())==result
    else:out.write_text(data)
    print('PASS prospective838 pure synthetic; no historical fit or metrics')


if __name__=='__main__':main()
