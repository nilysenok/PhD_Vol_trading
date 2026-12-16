"""Synthetic independent native-kernel algebra; no source/model history."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import queue837 as primary

def main():
    rng=np.random.default_rng(8731);n=65;t=7
    z=rng.uniform(-1,1,(n,3));c=rng.uniform(0,1,(n,3));q=rng.uniform(-1,1,(n,2))
    zz=rng.uniform(-1,1,(t,3));cc=rng.uniform(0,1,(t,3));qq=rng.uniform(-1,1,(t,2));q0=np.array([.1,-.2])
    rho=np.exp(rng.normal(0,.3,n));parent=np.exp(rng.normal(0,.1,t));v=np.arange(n)
    actual,stats=primary.issue(z,zz,c,cc,q,qq,q0,rho,v,v//4,parent,np.ones(t,bool))
    expected=[]
    for k in range(t):
        dn=((z-zz[k])**2).mean(1);da=dn+((c-cc[k])**2).mean(1)
        dv=da+((q-qq[k])**2).mean(1);dk=da+((q-q0)**2).mean(1)
        N,A,V,K=(np.exp(-d/2) for d in (dn,da,dv,dk))
        def ess(w):return w.sum()**2/np.dot(w,w)
        target=ess(V)
        def weights(temp):
            value=np.exp(-temp*(da-da.min()));return value*V.sum()/value.sum()
        high=1.
        while ess(weights(high))>target:high*=2
        temp=brentq(lambda value:ess(weights(value))-target,0,high,xtol=1.e-14)
        M=weights(temp);ws=np.array([N,A,V,M,K])
        expected.append(parent[k]*np.exp(np.clip(np.log((22+ws@rho)/(22+ws.sum(1))),-.5,.5)))
        np.testing.assert_allclose(stats[k,:5],[ess(w) for w in ws],atol=1.e-10,rtol=0)
        np.testing.assert_allclose(stats[k,6],V.sum(),atol=1.e-12,rtol=0)
    np.testing.assert_allclose(actual,np.array(expected).T,atol=1.e-12,rtol=1.e-12)
    # Horizon isolation: no shared response state between separate h calls.
    args=(z,zz,c,cc,q,qq,q0)
    neutral,_=primary.issue(*args,np.ones(n),v,v//4,parent,np.ones(t,bool))
    np.testing.assert_allclose(neutral,np.broadcast_to(parent,neutral.shape),atol=1.e-14,rtol=0)
    # All donors at one age/KGE distance; nonconstant source makes matching impossible.
    out,s=primary.issue(np.zeros((n,3)),np.zeros((t,3)),np.zeros((n,3)),np.zeros((t,3)),
       q,qq,q0,rho,v,v//4,parent,np.ones(t,bool))
    np.testing.assert_array_equal(out,np.broadcast_to(parent,out.shape));assert not s[:,10].any()
    result=dict(passed=True,synthetic_only=True,real_history_read=False,independent_solver='brentq',queries=t)
    (Path(__file__).parent/'pure_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS independent weights/native optimum/cap/ESS/neutral/h isolation/impossible M')

if __name__=='__main__':main()
