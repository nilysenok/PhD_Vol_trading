"""Independent original-coordinate841 native/civil issuance; supplied arrays."""
from math import fsum
import numpy as np


def issue(beta,active,z,C,level,u,common_ready,legacy_valid,anchor,rule,neutral=False):
    p=3*len(active);width={'A':p+5,'L':p+20,'S':p+21}[rule]
    beta=np.asarray(beta,float);assert beta.shape==(width,) and np.isfinite(beta).all()
    assert z.shape==anchor.shape+(3,) and common_ready.shape==legacy_valid.shape==anchor.shape
    assert C.shape==(len(anchor),4) and level.shape==(len(anchor),3) and u.shape==(len(anchor),)
    assert np.isfinite(anchor).all() and (anchor>0).all()
    lookup={int(name):j for j,name in enumerate(active)}
    forecast=anchor.copy();raw=np.zeros_like(anchor);ready=common_ready.copy()
    for t,i in zip(*np.nonzero(common_ready)):
        private=0.
        if i in lookup:
            if not legacy_valid[t,i] or not np.isfinite(z[t,i]).all():ready[t,i]=False;continue
            j=lookup[i];private=fsum(beta[3*j:3*j+3]*z[t,i])
        x=list(C[t]);assert np.isfinite(x).all()
        value=private+beta[p]+fsum(beta[p+1:p+5]*C[t])
        if rule!='A':
            q=list(level[t])+[c*b for c in C[t] for b in level[t]]
            assert np.isfinite(q).all();value+=fsum(beta[p+5:p+20]*q)
        if rule=='S':
            assert np.isfinite(u[t]);value+=0. if neutral else beta[-1]*u[t]
        raw[t,i]=value;forecast[t,i]*=np.exp(min(.5,max(-.5,value)))
    return forecast,raw,ready
