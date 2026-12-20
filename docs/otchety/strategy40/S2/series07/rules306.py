"""Only after a completed N decision can the waiting position be abandoned."""
import numpy as np
from series04.rules179 import signal,block,FILES as OLD
from .orders import source,install,parts,compare,coverage,VARIABLE,FILES as PRIOR
from .rules301 import GROUPS,PAIRS

MATCH=False
FILES=(*PRIOR,*OLD,'rules301.py','../series04/rules179.py')


def plan(p,h,n):
    times=dict(A=46,B=np.where(n,51,46),C=46,D=h,T=h,U=46)
    allowed=dict(A=~n,B=~n|(p.close[:,:,50]>=p.close[:,:,45]),C=n)
    return times,allowed


def rules(p):
    src,h=source(p)
    p.raw=signal(p)[2]
    p.prior=block(p,p.raw,5)
    return install(p,src,*plan(p,h,p.raw))


def detail(p,b,arr,cfg):
    extra=parts(p,b,arr,cfg,PAIRS)
    for field in ('q','debit','credit','net','fee','next_net','future_net'):
        assert np.array_equal(b['A'][field]+b['C'][field],b['U'][field])
    for k,x in b.items():
        i,j=x['day']+p.first,x['j']
        raw=p.raw[i,j]
        prior=p.prior[i,j]
        live=x['q']>0
        extra[k].update(raw=(raw&live).sum(),raw_net=x['net'][raw].sum()/100,
                        prior=(prior&live).sum(),prior_net=x['net'][prior].sum()/100)
        if k in 'ABC':
            extra[k].update(original=compare(p,x,b['T'],cfg),comparison=extra[k]['scaled'],
                            on_n=compare(p,x[raw],b['T'][raw],cfg))
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra'][k]
    return dict(immediate=min(np.subtract(t['arms'][k]['halves'],t['arms']['T']['halves']))>0,
                initial=min(z['original']['scaled'])>0,scaled=min(z['comparison'])>0,
                price=k!='B' or min(z['quote'])>0)


def power(k,s):
    z=s['extra'][k]
    return coverage(s,'DTU') and min(z['paired'])>=20 and (k!='B' or min(z['shifted'])>=10)
