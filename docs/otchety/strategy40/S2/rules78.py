"""Price and cash surplus above two-sided stressed fees."""
from dataclasses import replace
import numpy as np
from book import Rule,shock
from k12dev import cap,M
PAIRS=[('A','D',0.),('B','T',0.),('C','D',0.)]
GROUPS=[tuple('ABCDT')]


def surplus(q,z,turn):
    j=q*(1-.0012)*(1-.0005)
    k=z*(1+.0012)*(1+.0005)
    amount=np.minimum(10_000_000/M,.1*turn)
    return j>k,j>z*(1+.0005),(j/k-1)*amount>2000


def rules(p):
    ref,c,z=p.open[:,:,1],p.close[:,:,2],p.close[:,:,3]
    x,s,e=shock(ref,np.where(p.present[:,:,1:3].all(2),c,np.nan))
    q=np.sqrt(ref*c)
    e &= z<q
    a,b,r=surplus(q,z,cap(p,4))
    d=Rule(ref,x,s,e,e,np.full_like(x,np.inf),z,4,10)
    t=replace(d,exit='once')
    return dict(A=replace(d,accept=e&a),B=replace(t,accept=e&b),
                C=replace(d,accept=e&r),D=d,T=t)
