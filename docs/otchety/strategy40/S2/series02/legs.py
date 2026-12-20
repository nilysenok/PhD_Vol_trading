"""One aggregate cash ledger plus the order-by-order records used for exposure."""
import numpy as np
from k12dev import M
from book import matrices

FIELDS=('limit','q','debit','credit','gross','fee','net','next_net')


def combine(p,cfg,legs):
    first=legs[0]
    b=first.copy()
    for leg in legs:
        for field in ('day','j'):
            assert np.array_equal(leg[field],b[field])
    keys=('buy','sell')
    for v in legs[1:]:
        b[(b['q']==0)&(v['q']>0)]=v[(b['q']==0)&(v['q']>0)]
    for field in FIELDS:
        b[field]=sum(v[field] for v in legs)
    for k,out in zip(keys,['over_in','over_out']):
        bad=np.zeros(len(b),bool)
        for v in legs:
            used=v['q']>0
            d,j,t=v['day'][used],v['j'][used],v[k][used]
            total=sum(x['q'][used]*(x[k][used]==t) for x in legs)
            bad[used]|=total*100>p.volume[d+p.first+t//54,j,t%54]*cfg.participation
        b[out]=bad
    b['sell']=np.maximum.reduce([v['sell'] for v in legs])
    for v in legs:
        last=(v['sell']==b['sell'])&(v['q']>0)
        b['x'][last]=v['x'][last]
    hits=sum((v['q']>0).astype(int) for v in legs)
    b['status'][hits>1]='multiple'
    return b


def fund(p,cfg,assemble):
    initial=np.full((len(p.days),M),cfg.reserve)
    funds=initial.copy()
    for _ in range(len(initial)+1):
        legs=assemble(funds)
        books={k:combine(p,cfg,v) for k,v in legs.items()}
        new=initial.copy()
        for b in books.values():
            new[1:]=np.minimum(new[1:],cfg.reserve+matrices(p,b,cfg)['net'].cumsum(0)[:-1])
        if np.array_equal(new,funds):
            p.legs=legs
            return books,legs
        funds=new
    raise RuntimeError('no causal convergence')


def audit_sum(p,b,cfg,legs,verified):
    for field in FIELDS:
        assert np.array_equal(b[field],np.stack([v[field] for v in legs]).sum(0))
    for k,j in enumerate(b):
        for slot,flag in [('buy','over_in'),('sell','over_out')]:
            qty={}
            for leg in legs:
                t=leg[k]
                if t['q']:
                    qty[t[slot]]=qty.get(t[slot],0)+int(t['q'])
            volume=p.volume[j['day']+p.first:j['day']+p.first+2,j['j']].ravel()
            assert j[flag]==any(n*100>volume[s]*cfg.participation for s,n in qty.items())
    nets,exp,active=zip(*verified)
    return sum(nets),sum(exp),np.logical_or.reduce(active)
