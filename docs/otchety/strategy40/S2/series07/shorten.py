"""Duration only after the actual late opening has been paid."""
import numpy as np
from .filters import (filter_orders,detail_common,overlap,origin,decomposition,fall,PAIRS,
                      GROUPS,VARIABLE,coverage,FILES as PRIOR)
from .rules311 import pairs
FILES=(*PRIOR,'filters.py','rules311.py','shorten.py')


def detail(p,b,arr,cfg):
    extra=detail_common(p,b,PAIRS)
    for k in 'ABC':
        x,y,u=b[k],b['X'],b['U']
        yes=x['q']>0
        extra[k].update(**overlap(p,x,y),**origin(p,x,y),matched=decomposition(p,x,y,cfg),
                        **pairs(p,x[yes],u[yes]),omitted=u['net'][~yes].sum()/100,
                        later=(x['sell']>x['due']).sum())
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra']
    def after(a):
        return t['arms'][a]['net']-z[a]['interest']
    return dict(pressure=min(z[k]['clean'])>0,saved=after(k)>after('U'))


def power(k,s):
    return coverage(s,'U') and min(s['extra'][k]['changes'])>=10
