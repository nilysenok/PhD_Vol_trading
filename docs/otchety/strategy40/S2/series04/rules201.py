"""One purchased quantity, two potential sales. Cash stays reserved."""
import numpy as np
from .longbook import block,order,PAIRS,GROUPS
from .rules179 import signal,FILES as PRIOR
from .trim import fill,FIELDS

FILES=(*PRIOR,'rules179.py','trim.py','verify_trim.py')


def rules(p):
    z,s,u=signal(p)
    e=block(p,u,5)
    p.extra_fields=FIELDS
    p.special_fill=fill
    return {k:order(p,z,s,e,278) for k in 'ABCD'}


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        for field in ('day','j','q','debit','o','buy'):
            assert np.array_equal(x[field],b['D'][field])
        q=x['trim_q']>0
        extra[k]=dict(reduced=[(q&h).sum() for h in (x['day']<p.split,x['day']>=p.split)],
                      ready=(x['trim_due']>0).sum(),miss=x['trim_miss'].sum(),
                      fees=[x[v].sum()/100 for v in ('fee_buy','trim_fee','fee_final')])
    return extra


def power(k,s):
    return k!='A' or min(s['extra'][k]['reduced'])>=10
