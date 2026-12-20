"""Limited-validity orders and cancellations."""
from dataclasses import replace
import numpy as np
from book import Rule,shock

PAIRS=[('A','D',0.),('B','D',0.),('C','H',0.)]
GROUPS=[tuple('ABCDTH')]


def rules(p):
    ref,c,z=p.open[:,:,1],p.close[:,:,2],p.close[:,:,3]
    x,s,e=shock(ref,np.where(p.present[:,:,1:3].all(2),c,np.nan))
    e &= z<np.sqrt(ref*c)
    d=Rule(ref,x,s,e,e,np.full_like(x,np.inf),z*.999,4,10)
    return dict(D=d,T=replace(d,exit='once'),A=replace(d,exit='retry'),
                B=replace(d,exit='once',anchor=c,accept=e&(z>c)),
                H=replace(d,exit='rest'),C=replace(d,exit='withdraw'),
                N=replace(d,exit='null_retry'))
