"""Independent expanding-bank nuisance evaluator, before native ordinary fits."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import brentq

HEADS=('N','A','V','M','K')


def ess(w):
    return float(np.sum(w)**2/np.sum(w*w)) if np.any(w) else 0.


def matched(distance,reference):
    if not len(distance):return None,0.
    target=ess(reference);total=float(np.sum(reference));x=distance-np.min(distance)
    tied=int(np.sum(x<=1e-12));n=len(x)
    if target<tied-1e-8 or target>n+1e-8:return None,0.
    if abs(target-n)<=1e-8:return np.full(n,total/n),0.
    hi=1.
    while ess(np.exp(-hi*x))>target and hi<2**40:hi*=2
    error=ess(np.exp(-hi*x))-target
    if error>1e-8:return None,float(hi)
    t=float(hi) if error>0 else brentq(lambda t:ess(np.exp(-t*x))-target,0,hi,xtol=1e-13)
    w=np.exp(-t*x);w*=total/np.sum(w)
    assert abs(ess(w)-target)<=1e-8
    np.testing.assert_allclose(np.sum(w),total,atol=1e-12,rtol=1e-12)
    return w,t


def evaluate(a,c,q,donor_a,donor_c,donor_q,r_b,b,q0):
    """One issuer/query, all three h together; response axis is explicit."""
    assert donor_a.shape[0]==donor_c.shape[0]==donor_q.shape[0]==r_b.shape[0]
    assert r_b.shape[1]==3 and np.isfinite(r_b).all() and (r_b>0).all()
    dn=np.sum((donor_a-a)**2,axis=1)
    da=dn+np.sum((donor_c-c)**2,axis=1)/4
    dv=da+(donor_q-q)**2;dk=da+(donor_q-q0)**2
    weights={name:np.exp(-d/2) for name,d in [('N',dn),('A',da),('V',dv),('K',dk)]}
    weights['M'],temperature=matched(da,weights['V'])
    exists=weights['M'] is not None
    scores={name:ess(w) if w is not None else 0. for name,w in weights.items()}
    known=bool(len(donor_a)>=22 and exists and min(scores.values())>=22)
    heads={}
    for name in HEADS:
        w=weights[name]
        if w is not None:
            heads[name]=b*(22+np.sum(w[:,None]*r_b,axis=0))/(22+np.sum(w))
        else:heads[name]=np.full(3,np.nan)
    return heads,weights,scores,temperature,known


def synthetic():
    rng=np.random.default_rng(836)
    raw=rng.uniform(.1,2,(83,22));a=np.sqrt(22)*raw/raw.sum(axis=1,keepdims=True)
    c=rng.uniform(-1,1,(83,4));q=np.repeat([-.3,-.2,0.],[14,41,28]);q0=float(np.median(q))
    h,w,s,t,known=evaluate(a[0],c[0],.1,a,c,q,np.ones((83,3)),2.,q0)
    assert known
    for value in h.values():np.testing.assert_allclose(value,2.,atol=1e-14)
    constant=np.full(83,-.2)
    h,w,s,t,known=evaluate(a[0],c[0],-.2,a,c,constant,np.ones((83,3)),2.,-.2)
    np.testing.assert_allclose(w['V'],w['A'],atol=1e-14)
    np.testing.assert_allclose(w['K'],w['A'],atol=1e-14)
    response=rng.uniform(.2,2,(83,3))
    h,w,*_=evaluate(a[0],c[0],.3,a,c,constant,response,2.,-.2)
    np.testing.assert_allclose(w['V'],w['M'],atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(h['V'],h['M'],atol=1e-12,rtol=1e-12)
    # Isolating one response column cannot change another horizon.
    response=np.ones((83,3));response[:,0]=2
    h,*_=evaluate(a[0],c[0],.1,a,c,q,response,2.,q0)
    for value in h.values():np.testing.assert_allclose(value[1:],2.,atol=1e-14)
    Path(__file__).with_name('kernel_synthetic.json').write_text(json.dumps(dict(passed=True,synthetic_only=True,neutral_response=True,constant_source=True,horizon_isolation=True))+'\n')
    print('independent836 nuisance synthetic PASS')


if __name__=='__main__':synthetic()
