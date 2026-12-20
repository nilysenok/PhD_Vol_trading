"""Split the same five-session return into gaps and regular trading."""
import numpy as np
from .longbook import GROUPS,PAIRS
from .rules181 import week,lag
from .rules182 import path,detail as summary,checks,power
from .rules190 import filters,FILES as PRIOR

FILES=(*PRIOR,'rules190.py')
MATCH=False


def split(y,o):
    def total(v):
        return v+sum(lag(v,h) for h in range(1,5))
    return total(np.log(o/lag(y))),total(np.log(y/o))


def rules(p):
    z,s,u=week(p)[0]
    y=p.close[:,:,45]
    g,h=split(y,p.open[:,:,1])
    e=u&path(y)[3]&np.isfinite(g+h)
    assert np.allclose(z[e],(g+h)[e],atol=1.e-12,rtol=0)
    return filters(p,z,s,e,(g<z/2,h<z/2,g*h<0))


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    d=b['D']
    assert all(np.array_equal(x['day'],d['day']) and np.array_equal(x['j'],d['j']) for x in b.values())
    a,h,c=[b[k]['q']>0 for k in 'ABC']
    assert not (a&h).any()
    extra['C'].update(groups=[(c&a).sum(),(c&h).sum()],absent=((d['q']>0)&~(a|h)).sum(),
                      totals=[d['net'][c&a].sum()/100,d['net'][c&h].sum()/100])
    return extra
