"""Only earlier price paths. Rescale the comparator by realized entry debit."""
from dataclasses import replace
import numpy as np
from k12dev import past
from .longbook import GROUPS,PAIRS
from .rules181 import week,lag
from .rules182 import detail,power,checks,path
from .rules186 import delayed,FILES as PRIOR

MATCH=False
FILES=(*PRIOR,'rules186.py')


def filters(p,z,s,u,masks):
    d=delayed(p,z,s,u)
    p.deep=lag(z<past(z,60,120)-3*s)==1
    return {k:replace(d,accept=d.signal&(lag(m)==1)) for k,m in zip('ABCD',(*masks,u))}


def before(y,i):
    v=np.stack([lag(y,t) for t in range(5,25)])
    w=np.stack([lag(i,t) for t in range(5,25)])
    r=np.log(v/w)
    x=np.log(y/v[0])
    a=r[0]==r.max(0)
    b=(-x>0)&(-x<np.log(v[0]/v[5]))
    c=(i>w[0])&(2*abs(np.log(v[0]/v[-1]))<=np.log(v.max(0))-np.log(v.min(0)))
    return a,b,c,np.isfinite(r).all(0)&np.isfinite(i)


def rules(p):
    z,s,u=week(p)[0]
    y=p.close[:,:,45]
    a,b,c,v=before(y,p.market[:,45,3,None])
    return filters(p,z,s,u&path(y)[3]&v,(a,b,c))
