"""Morning entry after N. Test a new extension apart from earlier S episodes."""
import numpy as np
from series06.rules260 import broad,high,source,FILES as PRIOR
from .rules354 import (sequence,fall,VARIABLE,coverage,pairs,PAIRS,checks as required,power as enough,
                       detail as ordinary,missed_at_order,FILES as OLD)

FILES=(*OLD,'rules354.py','../series06/rules260.py','../series06/verify_pause.py',
       *('../series06/'+s if '/' not in s else s for s in PRIOR))
GROUPS=[tuple('ABCTUV'),('X',)]


def execute(p,k,i,j,o,q,cost,cfg,limit):
    if k=='U':
        return limit
    if k=='V':
        return limit if p.s_group[i,j] else 224
    if k=='A':
        return limit if p.close[i+4,j,1]<p.close[i+4,j,0] else 224
    if k=='B':
        return limit if p.clear[i:i+4,j].all() else 224
    if k=='C':
        return next((d*54+46 for d in range(4,8) if p.close[i+d,j,45]>=p.close[i-2,j,45]),limit)
    return 224


def rules(p):
    morning=source(p)[0]
    p.s_group=broad(p)['A'].accept|high(p)['B'].accept
    assert not (p.s_group&~morning.signal).any()
    hit=np.logical_or.reduce([fall(p,t,t+3) for t in range(7,41,3)])
    p.clear=p.present[:,:,7:43].all(2)&~hit
    out=sequence(p,morning,2,4,8,None,'ABCTUVX')
    p.execute=execute
    return out


def detail(p,b,arr,cfg):
    extra=ordinary(p,b,arr,cfg)
    v=b['V']
    mask=p.s_group[v['day']+p.first,v['j']]
    extra['V']=dict(**pairs(p,v,b['T']),omitted_at_order=missed_at_order(p,v,b['X'],2,8))
    for k in 'ABC':
        extra[k].update(previous=pairs(p,b[k][mask],b['T'][mask]),
                        outside=pairs(p,b[k][~mask],b['T'][~mask]),alternative=pairs(p,b[k],v))
    return extra


def checks(k,s):
    return dict(**required(k,s),distinct=min(s['base']['extra'][k]['outside']['profit'])>0)


def power(k,s):
    return enough(k,s) and coverage(s,'V') and min(s['extra'][k]['outside']['changes'])>=10
