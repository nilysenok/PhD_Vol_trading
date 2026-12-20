"""Relative performance of an already purchased position. All peers must be available."""
import numpy as np
from . import horizon
from .horizon import VARIABLE,GROUPS,trade,conditional,condition_power as power,CONDITIONAL as PAIRS


from fractions import Fraction
from series07.rules305 import OTHERS
FILES=(*horizon.FILES,'../rules81.py','../series07/rules305.py','../series04/verify_path.py')


def relative(p,i,j,h,buy):
    peers=OTHERS.get(j,[])
    if not peers:
        return None
    ids=[j,*peers]
    early=p.open[i,ids,buy]
    late=p.close[i+h,ids,1]
    if not np.isfinite(early+late).all():
        return None
    first,*rest=[Fraction(str(y))/Fraction(str(x)) for x,y in zip(early,late)]
    return first,sum(rest)/len(rest)


@conditional
def choose(p,k,i,j,o,q,cost,cfg):
    buy=p.entries[k][i,j]+cfg.delay
    current=relative(p,i,j,4,buy)
    if current is None:
        return 224
    name,group=current
    if k=='B':
        return 440 if name<1<=group else 224
    if name>=group:
        return 224
    if k=='C':
        for h in (5,6,7):
            v=relative(p,i,j,h,buy)
            if v is not None and v[0]>=v[1]:
                return h*54+8
    return 440


def rules(p):
    return horizon.run(p,choose)


def detail(p,b,arr,cfg):
    z=horizon.detail(p,b,arr,cfg)
    for k in 'ABC':
        total=np.zeros(2)
        count=np.zeros(2,int)
        for x,t in zip(b[k],b['T']):
            if x['sell']==t['sell']:
                continue
            d,j=int(x['day']),x['j']
            i=d+p.first
            group=OTHERS[j]
            def end(r):
                return p.open[i+r['sell']//54,group,r['sell']%54]
            movement=np.mean((end(x)-end(t))/p.open[i,group,x['buy']])
            if np.isfinite(movement):
                part=int(d>=p.split)
                total[part]+=(x['net']-t['net']-x['debit']*movement)/100
                count[part]+=1
        z[k].update(sector=total,tracked=count)
    return z


def checks(k,s):
    return dict(**horizon.condition_checks(k,s),sector=min(s['base']['extra'][k]['sector'])>0)


def power(k,s):
    z=s['extra'][k]
    return horizon.condition_power(k,s) and min(z['tracked'])>=20 and sum(z['tracked'])>=.95*sum(z['changes'])
