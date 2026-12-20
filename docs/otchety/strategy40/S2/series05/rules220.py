"""One first-shock calendar, with separate evening and next-day holdings."""
from dataclasses import replace
import numpy as np
from series04.rules179 import rules as prior
from series04.rules180 import scale,normalized
from series04.rules211 import common
from series04.longbook import GROUPS
from .rules218 import morning,FILES as HISTORY
from book import charge,price

FILES=(*HISTORY,'rules218.py','../series04/rules180.py','../series04/rules211.py',
       '../series04/rules184.py','../series04/rules182.py')
PAIRS=[('A','D',0.),('B','D',0.),('C','B',0.)]


def rules(p):
    old=prior(p)
    n=morning(p)
    a=replace(n,accept=n.signal&(p.close[:,:,1]<p.close[:,:,0]))
    return dict(A=a,B=old['B'],D=old['D'],C=replace(old['B'],anchor=np.full_like(n.anchor,278)))


def payment(x,y,cfg):
    assert np.array_equal(x['day'],y['day']+1) and np.array_equal(x['j'],y['j'])
    both=(x['q']>0)&(y['q']>0)
    assert np.array_equal(x['sell'][both]+54,y['sell'][both])
    assert np.array_equal(x['x'][both],y['x'][both])
    cost=0
    for v,w in zip(x[both],y[both]):
        q=int(min(v['q'],w['q']))
        cost+=sum(charge(q,price(w['o'],cfg.bp)))-sum(charge(q,price(v['o'],cfg.bp)))
    net=x['net']-y['net']
    return dict(cost=cost/100,amount=(net[both].sum()-cost)/100)


def detail(p,b,arr,cfg):
    x,y=b['A'],b['B']
    extra={'A':dict(**common(p,x,y),**payment(x,y,cfg),
                    comparison=normalized(scale(p,x),scale(p,b['D'])))}
    for k,h,_ in PAIRS[1:]:
        assert np.array_equal(b[k]['q'],b[h]['q'])
        change=b[k]['sell']!=b[h]['sell']
        extra[k]=dict(different=[(change&a).sum() for a in (y['day']<p.split,y['day']>=p.split)])
    return extra


def checks(k,s):
    return dict(scaled=k!='A' or min(s['base']['extra'][k]['comparison'])>0)


def power(k,s):
    return k=='A' or min(s['extra'][k]['different'])>=10
