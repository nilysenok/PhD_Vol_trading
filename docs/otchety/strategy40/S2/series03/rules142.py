"""Prior breadth excluding the traded name and realised index move."""
import numpy as np
from .night import events,starts,books,filtered,normal
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def others(mask):
    return mask.sum(axis=1,keepdims=True)-mask


def rules(p):
    z,s,e=events(p)[0]
    n,down,up=[others(q) for q in (np.isfinite(z),z<0,z>0)]
    accepted=starts(p,e)&(n>=12)
    return books(p,z,s,accepted,[3*down>=2*n,(3*down>n)&(3*down<2*n),(3*down<=n)&(2*up>n)])


def detail2(p,b,arr,cfg):
    extra=filtered(p,b,arr,cfg)
    for k in 'ABC':
        x=b[k][b[k]['q']>0]
        d=x['day']+p.first
        gain=p.market[d+1,x['sell']-54,0]/p.market[d,x['buy'],0]-1.
        residual=x['net']-gain*x['debit']
        ok=np.isfinite(residual)
        masks=[ok&(x['day']<p.split),ok&(x['day']>=p.split)]
        extra[k].update(obs=[t.sum() for t in masks],missing=(~ok).sum(),
                        residual=[residual[t].sum()/100 for t in masks])
    return extra


def checks(k,s):
    return dict(**normal(k,s),residual=min(s['base']['extra'][k]['residual'])>0)


def power(k,s):
    v=s['extra'][k]
    return min(v['obs'])>=20 and v['missing']*20<=v['count']
