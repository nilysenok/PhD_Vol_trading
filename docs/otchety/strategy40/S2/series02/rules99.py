"""Different entry times against a common 10:20 fixed list."""
from dataclasses import replace
from .rules98 import rules as prior
from .daily import gap
import rules60

FILES=('rules98.py','../rules60.py')
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def rules(p):
    a=prior(p)['C']
    return dict(A=a,B=replace(a,entry=2),C=replace(a,budget='split'),D=replace(a,entry=3))


def trade(p,r,cfg):
    b,p.parts=rules60.trade(p,r,cfg)
    return b,p.parts


def detail2(p,b,arr,cfg):
    v=gap(p,b,arr,cfg)
    legs=gap(p,dict(enumerate(p.parts)),arr,cfg)
    value=sum(k['gap'] for k in legs.values())
    rows=b['C']
    prior_cash=(p.close[rows['day']+p.first-1,rows['j'],51]*rows['q']).sum()
    v['C']=dict(gap=value,weighted_bp=value*1e4/max(prior_cash,1))
    return v
